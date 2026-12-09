# SQL Reward Model: a mini-RLHF pipeline for text-to-SQL

A small reward model that scores SQL queries for correctness, safety and fit with a
natural-language question, plus an agent that uses it to pick the best of several
Claude-generated queries, and an evaluation harness that measures both.

> **Status (2026-12-09):** every component is built and evaluated, including the reward
> models, the RLHF loop on Claude's own mistakes, the agent and the end-to-end evaluation on
> 50 held-out questions. Results are below. All Claude replies are cached, so every number
> can be reproduced without an API key.

## Contents

- [Headline results](#headline-results)
- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Detailed results](#detailed-results)
- [Design decisions](#design-decisions)
- [Known limitations](#known-limitations)
- [Next steps](#next-steps)
- [Repository layout](#repository-layout)
- [Progress log](#progress-log)
- [References](#references)

## Headline results

50 test questions from 13 templates never used in training or model selection. Candidates
come from `claude-haiku-5-5`. Intervals are 95% bootstrap intervals that resample templates.

| Answer | Correct |
|---|---|
| Claude's standard answer, no selection | 90.2% |
| Agent: reward model + execution checks, picking from 8 candidates | **94.0%** |
| Majority vote on results, from the same 8 candidates | 93.2% |
| Vote, ties broken by the reward model | 94.0% |
| Claude Sonnet 5.5 as judge, from the same 8 candidates | 86.0% |
| Ceiling: best candidate among the 8 | 96.0% |

1. **Selection helps a little, because Claude is already good.** With business rules in the
   prompt, Haiku 5.5 is right 90% of the time on its first try. Picking from 8 candidates
   closes about two-thirds of the gap to the ceiling: +3.8 points for the agent (-3.1 to
   +10.7). Vote with reward-model tie-breaks gains the same +3.8, and its interval excludes
   zero (+0.5 to +7.3).
2. **High synthetic accuracy didn't carry over to Claude's real mistakes.** Reward models that
   scored about 96% on synthetic pairs scored 48% to 64% on Claude's real (correct, wrong)
   pairs. The hand-built-features model fell to 53%, close to chance. It also made the agent
   *worse* than no selection, 80% against 90%, and got worse as candidates were added (88% at
   N=2, 80% at N=8). That's the reward over-optimization pattern: every extra candidate is
   another chance for a flawed reward model to prefer a wrong answer.
3. **Training on Claude's own labeled mistakes (the RLHF loop) fixed it.** Adding 999 pairs
   from Claude's candidates on training questions, labeled by running them, raised MiniLM's
   accuracy on real mistakes from 64% to 76%. On validation the gain was +14.9 points
   (+3.6 to +25.0). The same data raised the hand-built features from 53% to 81%.
4. **A 22M-parameter reward model scored 8.0 points higher than Claude Sonnet as judge** (0.0 to +17.4).
   The reward model takes 2 ms per candidate on a laptop. The judge costs about $0.006 per
   question, and it did worse than Claude's standard answer alone.
5. **Most early "errors" were my labels.** 6 of the first 10 misses on training and validation
   questions came from questions with two defensible answers, for example a return rate as a
   fraction or as a percentage. I fixed the questions before running any evaluation.

| Reward model | Synthetic test pairs | Claude's real mistakes (test) | Agent accuracy, N=8 |
|---|---|---|---|
| sentence embeddings + logistic regression | 89.6% | 47.4% | 92.0% |
| hand-built features + logistic regression | 96.2% | 52.6% | 80.0% |
| ModernBERT-base cross-encoder | 96.2% | 53.8% | 88.0% |
| MiniLM cross-encoder + hand-built features | 97.2% | 61.5% | 88.0% |
| MiniLM cross-encoder | 96.5% | 64.1% | 92.0% |
| **MiniLM cross-encoder + Claude pairs** (agent's model, chosen on validation) | 93.7% | 75.6% | 94.0% |
| hand-built features + Claude pairs | 97.0% | 80.8% | 96.0% |

The agent's model was chosen on validation questions, where it tied hand-built features on
accuracy and won on real-mistake pairs (73.0% against 66.2%). On test, "hand-built features
+ Claude pairs" scored higher. That's reported, but the agent keeps the model chosen on
validation, because switching after seeing test results would overstate the gain.

Every Claude call in the cache, including the training-question collection, cost **$1.61**
(`claude-haiku-5-5` for candidates, `claude-sonnet-5-5` as judge).

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate
python -m pytest                              # 74 tests, about 2 seconds

# Reproduce every reported number with no API key and no training:
python run_evals.py --from-records            # test evaluation, from results/e2e_test_candidates.jsonl
python run_evals.py --split val --from-records
python train_rm.py --report                   # reward model comparison, from results/scored/

# Ask the agent (uses the committed agent model; needs ANTHROPIC_API_KEY for new questions):
cp .env.example .env                          # then add ANTHROPIC_API_KEY
python ask.py "What was total revenue by category last month?"

# Rebuild everything from scratch:
python generate_dataset.py                    # databases + synthetic dataset, a few seconds
python collect_claude_pairs.py                # Claude candidates on training questions, labeled by running them
python train_rm.py                            # train and compare all reward models (about 40 min on an M-series Mac)
python run_evals.py --split val               # choose the agent's reward model on validation
python run_evals.py --n 50                    # final test evaluation
```

Python 3.11 or newer. Training uses Apple's MPS or CUDA when available. With
`SQLRM_LLM_MODE=replay`, no Claude call is ever made, and a missing cache entry raises an
error. The agent's model (43 MB) and the logistic-regression models are committed. The other
cross-encoders are rebuilt by `train_rm.py`.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Claude writes 8 candidates: 4 independent, 4 alternatives]
    G --> S[Guardrails: block writes, flag SELECT * and cartesian joins]
    S --> X[Run each on the read-only database]
    X --> R[Reward model scores each candidate]
    R --> P[Pick: best score among candidates that run and return rows]
    P --> A[Answer, confidence, needs-review flag]
```

### 1. Toy database (`sqlrm/db.py`, `sqlrm/schema.py`)

A five-table shop (customers, categories, products, orders, order_items) with 300 customers
and 48 products. The date is frozen at 2025-06-15, so "last month" always means May 2025.
There are three copies with different random data, used for test-suite accuracy.

Each thread opens its own read-only connection with `PRAGMA query_only`. Queries are
stopped after 2 seconds, and at most 5,000 rows are fetched.

The prompt has two parts. The schema and value lists always appear. The **business rules**
are separate: definitions such as "revenue counts only completed orders" and "average order
value = revenue / completed orders". The context ablation can then remove the rules
alone.

### 2. Synthetic preference dataset (`generate_dataset.py`, `sqlrm/templates.py`, `sqlrm/mutations.py`)

- **Questions:** 53 templates in 6 families (revenue, counts, "never ordered" LEFT JOINs,
  HAVING thresholds, ratios and lookups). Each template has two wordings and several
  parameter sets, giving **267 questions**.
- **Broken variants:** 18 rule-based corruptions applied to the parsed SQL tree, grouped into
  the assignment's failure patterns:

  | Category | Mutations |
  |---|---|
  | filters | missing filter, wrong extra filter, off-by-one date boundary |
  | aggregation | SUM(units) for revenue, AVG over rows instead of a ratio, COUNT(*) with a LEFT JOIN, integer division, list price instead of charged price, wrong GROUP BY column, missing DISTINCT |
  | unsafe | SELECT *, cross join |
  | joins | wrong join key, INNER instead of LEFT, LEFT JOIN filter moved to WHERE, unneeded one-to-many join |
  | ordering | wrong sort direction, missing ORDER BY on top-k |

- **Verification:** every broken variant is executed on all three databases and kept only if
  it's wrong on at least one copy, or unsafe. 151 of 3,270 generated variants still gave the
  right answer and were dropped, mostly off-by-one boundaries (73) and added filters (52).
- **Balance:** up to 6 broken variants per question, at most one unsafe. Picks rotate across
  categories and alternate between longer and shorter than the correct query.

**1,579 broken variants** in total. 41% are longer than the correct query and 56% are shorter.

| Split | Questions | Templates |
|---|---|---|
| train | 163 | 32 |
| validation | 38 | 8 |
| test | 66 | 13 |

```json
{"question": "What was total revenue by category last month?",
 "sql_good": "SELECT cat.name AS category, SUM(oi.quantity * oi.unit_price) AS revenue FROM orders AS o JOIN ...",
 "sql_bad": ["SELECT cat.name AS category, SUM(oi.quantity) AS revenue FROM ...", "SELECT * FROM orders AS o JOIN ..."],
 "bad_meta": [{"failure_type": "wrong_aggregation", "category": "aggregation", "quality": "wrong"}, "..."],
 "split": "train", "template_id": "T01", "difficulty": "moderate"}
```

### 3. Claude's labeled mistakes: the RLHF loop (`collect_claude_pairs.py`)

For each of the 163 training questions, Claude writes 16 candidates:
- 8 with the business rules in the prompt
- 8 without them, which supplies realistic definition errors

Each candidate is run and labeled against the reference. Of 2,608 candidates, 2,186 were
correct. 117 questions had at least one wrong candidate, which gave **999 (correct, wrong)
pairs**. Only training questions are used, so validation and test stay untouched.

### 4. Reward models (`train_rm.py`, `sqlrm/scorers.py`, `sqlrm/train.py`)

Every model outputs one score per (question, SQL), trained on pairs with the Bradley-Terry
loss that InstructGPT's reward model uses: `-log sigmoid(r(q, better) - r(q, worse))`. The
assignment's "question + SQL_A + SQL_B, which is better?" interface is
`scorers.compare(scorer, q, a, b)`, which returns P(A is better) = sigmoid(r_A - r_B).

| Approach | What it is |
|---|---|
| Baselines | random, prefer longer or shorter SQL, keyword rules, guardrail flags |
| Hand-built features + logistic regression | 48 features from the parsed SQL and the question (`sqlrm/features.py`) |
| Sentence embeddings + logistic regression | frozen `all-MiniLM-L6-v2` embeddings, question and SQL embedded separately |
| MiniLM cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` (22M parameters) fine-tuned; reads question and SQL together |
| ModernBERT cross-encoder | `answerdotai/ModernBERT-base` (149M parameters, pretrained partly on code) |
| MiniLM + hand-built features | weighted sum, weight chosen on validation |
| ... + Claude pairs | the same recipe, with the 999 Claude pairs added to training |

The cross-encoders also train on "less bad vs. more bad" pairs, where a safe wrong query beats
an unsafe one. One variant leaves them out, to measure their effect (none was found).

### 5. Agent (`sqlrm/agent.py`, `ask.py`)

The agent asks Claude for 8 candidates:
- 4 independent samples of the normal prompt
- 4 from one call that asks for "4 different queries, covering other reasonable readings"

Independent samples from a strong model are usually identical, about 1.1 different answers
per question, which leaves a reward model nothing to choose from. Asking for alternatives
widens the pool, similar in spirit to CHASE-SQL's multiple generators.

Each candidate goes through the guardrails, runs on the database and gets a reward-model
score. Then a selection strategy picks one:

| Strategy | Rule |
|---|---|
| `rm` | highest reward-model score |
| `rm+checks` (default) | drop candidates that are blocked, unsafe, error or return nothing, then take the highest score |
| `vote` | the result most candidates agree on (self-consistency) |
| `vote+rm` | the most common result, ties broken by reward-model score |

The agent returns:
- the chosen SQL and every candidate's score and status
- the result and a one-sentence answer
- a confidence: the share of candidates that agree with the chosen answer
- a needs-review flag when confidence is low
- the SQL rendered in Snowflake and Databricks dialects, via sqlglot

### 6. Evaluation (`run_evals.py`)

For each question, the evaluation collects five pools:
- the 8-candidate standard pool, which shows what no selection gives
- the agent's pool
- a second, independent agent pool, for consistency
- the agent's pool without business rules, for the context ablation
- the agent's pool for the question's other wording

Every candidate is labeled correct only if its result matches the reference on all three
database copies. Every trained reward model scores every candidate, and the records are
saved, so all metrics can be recomputed without Claude or the models (`--from-records`).

## Detailed results

### End-to-end accuracy on test, by number of candidates

Each cell is the average over 30 random draws of N candidates from the agent's pool.

| Strategy | N=1 | N=2 | N=4 | N=8 |
|---|---|---|---|---|
| random candidate from the pool | 87.7% | 87.7% | 87.7% | 87.7% |
| reward model + execution checks (agent) | 87.7% | 91.4% | 93.2% | 94.0% |
| majority vote | 87.7% | 90.4% | 91.8% | 93.2% |
| vote, ties broken by reward model | 87.7% | 91.4% | 93.1% | 94.0% |
| hand-built features (synthetic only), same checks | 87.7% | 88.3% | 87.7% | 80.0% |
| ceiling: best candidate | 87.7% | 93.8% | 95.7% | 96.0% |

A single candidate from the agent's pool (87.7%) is slightly worse than Claude's standard
answer (90.2%), because the "alternatives" are less often right. Selection more than makes up
for it. Full output: [`results/e2e_test.md`](results/e2e_test.md).

### Consistency

Two answers count as the same if their rows match the way correctness is judged.

| Strategy | Same answer, two independent runs | Same answer, two wordings |
|---|---|---|
| Claude's standard answer | 94.0% | 88.0% |
| agent (reward model + checks) | 98.0% | 90.0% |
| vote, ties broken by reward model | 100.0% | 90.0% |

Selection made repeated runs more consistent. It barely changed sensitivity to wording.

### Context ablation: business rules removed from the prompt

| | Validation, with rules | Validation, without | Test, with rules | Test, without |
|---|---|---|---|---|
| Claude's standard answer | 89.5% | 75.7% | 90.0% | 87.0% |
| agent, N=8 | 100.0% | 84.2% | 94.0% | 82.0% |
| ceiling, N=8 | 100.0% | 100.0% | 96.0% | 96.0% |

The business rules matter more than selection: removing them cost 14 points on validation
and 3 on test. The reward model didn't reliably recover rules missing from the prompt. It
gained +8.6 points on validation and lost 5.0 on test, and both intervals include zero.

### Abstaining

Confidence is the share of candidates that agree with the chosen answer. Requiring at least
40% agreement answered 96% of test questions at 95.8% accuracy, against 94.0% when answering
everything. Even unanimous answers were wrong twice. The remaining errors are ones where
every candidate made the same mistake, and agreement can't catch those.

### Reward models on the synthetic test set

66 test questions, 396 (good, bad) pairs. Full table: [`results/rm_comparison.md`](results/rm_comparison.md).

| Approach | Pairwise accuracy (95% CI) |
|---|---|
| prefer shorter SQL / random / prefer longer SQL | 42.3% / 50.0% / 57.7% |
| keyword rules / guardrail flags | 58.3% / 61.4% |
| sentence embeddings + logistic regression | 89.6% (84.7 to 94.4) |
| MiniLM + Claude pairs | 93.7% (89.4 to 97.6) |
| hand-built features + logistic regression | 96.2% (92.9 to 99.0) |
| ModernBERT-base | 96.2% (91.9 to 100.0) |
| MiniLM | 96.5% (93.2 to 99.1) |
| hand-built features + Claude pairs | 97.0% (93.1 to 100.0) |
| MiniLM + hand-built features | 97.2% (93.8 to 100.0) |

- **No surface shortcuts:** the length and keyword baselines get 58%, so surface cues don't
  solve the synthetic test.
- **Embeddings miss small edits:** embedding the question and SQL separately trails the
  hand-built features by 6.6 points (+2.2 to +11.1).
- **The top models tie:** MiniLM, ModernBERT and the hand-built features are statistically
  tied. ModernBERT is 6.6 times larger and gained nothing.
- **Claude pairs trade synthetic accuracy for real accuracy:** adding them cost MiniLM
  2.8 points on synthetic pairs and gained 11.5 on real ones. The model fits the
  distribution it actually faces.

## Design decisions

- **Split by template, not by question.** Rewordings never appear on both sides of a split.
- **Test-suite accuracy.** A query counts as correct only if it matches the reference on all
  three database copies (Zhong et al. 2020).
- **Answer comparison** (`sqlrm/compare.py`):
  - numbers are compared to 2 decimals, and 5 equals 5.0
  - column names and column order are ignored
  - row order matters only when the question implies an order
  - extra columns are allowed
- **Shortcut audit.** A test fails if any SQL token appears only in broken queries, except
  `CROSS`. Another keeps the share of longer broken queries between 30% and 70%.
- **Scalar reward, trained on pairs.** It avoids position bias and N² comparisons, and still
  provides the A-or-B interface.
- **Guardrails are separate from the reward model.** Rules block what's unacceptable, and the
  reward model ranks what's left. The agent never runs a query the guardrails block, even if
  the reward model scores it highest (tested in `tests/test_agent.py`).
- **Two selections, both on validation.** The synthetic comparison picks on validation pairs.
  The agent's model is chosen on Claude's real validation candidates: best agent accuracy at
  N=8, ties broken by real-pair accuracy. Test results are computed once and not used to
  change anything.
- **Label audit before evaluation.** Questions with two defensible answers were rewritten,
  based only on training and validation answers.
- **Paired comparisons that resample templates,** so question difficulty cancels out and
  near-duplicate questions don't shrink the intervals.
- **Record and replay** for every Claude call, plus saved candidate records, so reviewers need
  no key.

## Known limitations

- **Few real mistakes.** Only 16 of the 50 test questions had both correct and wrong
  candidates, giving 78 real pairs. Many intervals include zero.
- **Easy questions for a strong model.** The 5-table schema and template questions leave
  Haiku 5.5 little room to fail when the business rules are in the prompt.
- **Wider pool by prompt.** Diversity comes from the "write different queries" prompt. Those
  alternatives are less often correct (87.7% against 90.2%), so the pool is partly built to
  give the reward model choices.
- **Errors that agreement can't catch.** When every candidate makes the same mistake, neither
  selection nor abstaining helps. Context does, through the business rules in the prompt.
- **One schema.** The reward model never sees the schema, so it would need retraining or
  schema-aware input for a new database.
- **Reproducibility.** Training on Apple MPS isn't bit-for-bit deterministic. ModernBERT needs
  about 4 GB and its own process on a 16 GB machine.

## Next steps

1. Error analysis of the remaining test mistakes, where every candidate agreed on a wrong answer.
2. Harder questions, such as multi-step logic, ambiguous definitions and entity resolution
   across spellings, where a strong model fails more often and selection has more room.
3. A second RLHF round: label the agent's new mistakes and retrain.
4. Policy training: DPO or GRPO on a small open model, using the reward model plus execution as
   the reward, as in SQL-R1.

## Repository layout

```
generate_dataset.py      build databases and the synthetic dataset
collect_claude_pairs.py  label Claude's candidates on training questions (the RLHF loop's data)
train_rm.py              train and compare reward models
ask.py                   ask the agent one question
run_evals.py             end-to-end evaluation (val chooses the agent's model, test reports)
sqlrm/
  config.py              paths and constants
  schema.py              schema, business rules, prompt
  db.py                  database builder and read-only executor
  compare.py             answer comparison, test-suite accuracy
  guardrails.py          static safety checks on the parsed SQL
  templates.py           53 question templates with correct SQL
  mutations.py           18 rule-based corruptions
  dataset.py             labeling, balancing and splitting
  features.py            48 hand-built features
  scorers.py             baselines, logistic regressions, cross-encoders, loader
  train.py               Bradley-Terry training loop
  rm_eval.py             accuracy, bootstrap intervals, paired comparisons
  llm.py                 Claude client with record and replay
  agent.py               candidate pools, selection, answer
data/                    databases, datasets, Claude cache (llm_cache/)
models/                  logistic regressions and the agent's MiniLM
results/                 comparison tables, saved scores, evaluation records
tests/                   74 tests
```

## Progress log

### 2026-12-08: setup
- Created the private GitHub repo. `.env` is git-ignored, and commits use a noreply address.

### 2026-12-09: database, dataset, guardrails (commit `ef14cf9`)
- Built the shop database in three seeded copies, with read-only connections, a timeout and a row cap.
- Wrote 48 question templates and 18 mutation types on sqlglot syntax trees.
- **Found:** 147 of 3,264 generated broken variants still returned the right answer. Every
  variant is now run, and those are dropped.
- **Found:** some SQL tokens appeared only in broken queries (`ASC`, `AVG`, `'web'`,
  `order_item_id`, `oix`), so a model could have spotted broken queries without
  understanding them. I fixed the rendering and added 5 templates. Only `CROSS` remains.
- **Found:** 61% of broken queries were shorter than the correct one. I capped unsafe variants
  and alternated longer and shorter picks.

### 2026-12-09: reward models, agent and harness (commit `b040b93`)
- Trained and compared 11 scoring approaches, and added paired bootstrap comparisons.
- **Problem:** ModernBERT stalled after pushing a 16 GB machine into 20 GB of swap. Fix:
  - each model trains in its own process
  - one question group per forward pass, with gradients added up
  - gradient checkpointing

### 2026-12-09: Claude runs and the RLHF loop
- **Bug:** the first Claude batch stalled. Threads were sharing one SQLite connection and
  deadlocked. Each thread now gets its own connection, and a regression test covers it. The
  Claude API also no longer has a temperature setting, so each call is an independent sample.
- **Found:** Haiku 5.5 was right on 191 of 201 training and validation questions on its first
  try, and repeated samples were nearly identical. Of the 10 misses, 6 were ambiguous
  questions:
  - a return rate as a fraction or a percentage
  - customers who share a name
  - whether to list categories with zero products

  I rewrote those 3 templates, rebuilt the dataset and retrained every model.
- Added the agent's mixed candidate pool (4 independent samples + 4 alternatives), after
  measuring pools on validation. Independent samples alone reached a 92% ceiling; the mixed
  pool reached 100%.
- Collected 999 Claude pairs on training questions and trained the "+ Claude pairs" models.
- Chose the agent's model on validation, then ran the test evaluation once.
- **Bugs found while checking results:**
  - the judge parser joined every digit in a reply ("0, 1, 3" became 13), which scored
    Claude-as-judge at 37% instead of 82%
  - consistency compared exact result fingerprints, which counted two correct answers with
    different extra columns as disagreeing

  Both were fixed before the test run.
- Total Claude spend for the project: about $1.70.

## References

- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), 2022. Pairwise reward-model loss.
- Ma et al., *SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning*, arXiv:2504.08600, 2025. Layered execution rewards and self-consistency selection.
- Roy Dipta, Kalmath and Husmann, *When RLHF Meets Text2SQL*, Scale AI blog, January 2025. Hybrid execution-plus-LLM reward.
- Pourreza et al., *CHASE-SQL: Multi-Path Reasoning and Preference Optimized Candidate Selection in Text-to-SQL*, 2024. Diverse candidate generators plus a trained selector.
- Zhong, Yu and Klein, *Semantic Evaluation for Text-to-SQL with Distilled Test Suites*, EMNLP 2020. Test-suite accuracy.
- Shi et al., *Natural Language to Code Translation with Execution*, EMNLP 2022. Execution-based selection among samples.
- Gao, Schulman and Hilton, *Scaling Laws for Reward Model Overoptimization*, 2022. Why best-of-N needs a check against the reward model being gamed.
