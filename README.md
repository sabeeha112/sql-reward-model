# SQL Reward Model: a mini-RLHF pipeline for text-to-SQL

A small reward model that scores SQL queries for correctness, safety and fit with a business
question, an agent that uses it to pick the best of several Claude-generated queries, and an
evaluation harness that measures both against real model mistakes as well as synthetic ones.

## Summary

- **A reward model can score 96% on synthetic pairs and still be close to chance on real mistakes.**
  Every model trained only on rule-made broken queries scored 48% to 64% on Claude's actual
  mistakes. The worst one made the agent *less* accurate the more candidates it had (88% at 2,
  80% at 8). That's reward over-optimization, reproduced at small scale.
- **Training on the model's own mistakes fixes it.** I ran Claude's candidates on the training
  questions, labeled them by their results, and added the 999 resulting pairs to training. That
  raised accuracy on real mistakes from 64% to 76%, a gain of +14.9 points on validation
  (95% CI +3.6 to +25.0). That loop is the "mini-RLHF" in the title.
- **The agent beats Claude's standard answer, and a 22M-parameter reward model beats Claude Sonnet as judge.**
  On 50 held-out test questions:
  - Claude Haiku 5.5's standard answer: 90.2%
  - the agent: 94.0%, out of a 96.0% ceiling
  - Claude Sonnet 5.5 picking from the same candidates: 86.0%

  The reward model runs locally in 2 ms per candidate.
- **Business context matters more than selection.** Removing the business definitions from the
  prompt cost Claude 14 points on validation, and no selection method recovered them.
- **Most remaining "errors" are label ambiguity, not model mistakes.** Most early misses on
  training and validation questions were questions with two defensible answers, which I fixed.
  Two of the agent's three remaining test mistakes are the same kind of ambiguity in test
  questions, left unchanged on purpose (see [Label audit](#label-audit)).

Every number in this README reproduces from committed files with no API key and no training
(see [Reproduce the results](#reproduce-the-results)). The whole project cost **$1.70** in
Claude calls.

![Accuracy against number of candidates](results/figures/selection_vs_n.png)

![Synthetic against real reward-model accuracy](results/figures/synthetic_vs_real.png)

## Contents

- [Requirements checklist](#requirements-checklist)
- [Reproduce the results](#reproduce-the-results)
- [How it works](#how-it-works)
- [Results](#results)
- [Label audit](#label-audit)
- [Design decisions](#design-decisions)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [Repository layout](#repository-layout)
- [Progress log](#progress-log)
- [References](#references)

## Requirements checklist

| Requirement | Where |
|---|---|
| Synthetic dataset, at least 200 examples, with the four failure patterns | 267 questions and 1,579 broken variants: `generate_dataset.py`, `data/dataset.jsonl` |
| Pairwise-ranking reward model | Bradley-Terry loss; `train_rm.py`. `scorers.compare(q, a, b)` returns P(A better than B) |
| RM-powered agent: N candidates, scores, best SQL, SQLite execution, answer | `ask.py`, `sqlrm/agent.py` |
| Evaluation harness: RM accuracy on good vs bad, execution stats, end-to-end accuracy | `python run_evals.py --n 50`; `results/e2e_test.md` |
| Optional critique text | `ask.py --critique` |
| Deliverables: README, dataset script, training script, weights, agent, results | This repo. The agent's model is in `models/rm-minilm-claude-lr3e-05/` |
| Bonus: critique-then-refine, safety filtering, perplexity, beam search | All four: `run_bonus.py`, `results/bonus_test.md` |

## Reproduce the results

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate
python -m pytest                              # 79 tests, about 2 seconds

# Every reported number, from saved records (no API key, no training):
python run_evals.py --from-records            # test evaluation        -> results/e2e_test.md
python run_evals.py --split val --from-records
python run_bonus.py --from-records            # bonus methods on test  -> results/bonus_test.md
python train_rm.py --report                   # synthetic comparison   -> results/rm_comparison.md
python make_figures.py                        # the two charts above
```

To ask the agent a new question, put an Anthropic API key in `.env` (`cp .env.example .env`):

```bash
python ask.py "What was total revenue by category last month?"
python ask.py "..." --critique        # add a critique of the chosen query
python ask.py "..." --refine          # critique-then-refine every candidate before scoring
python ask.py "..." --beam 3 2        # reward-model-guided beam search: width 3, 2 rounds
```

To rebuild everything from scratch (about an hour on an M-series Mac, about $2 in Claude calls):

```bash
python generate_dataset.py            # databases + synthetic dataset
python collect_claude_pairs.py        # Claude's candidates on training questions, labeled by running them
python train_rm.py                    # train and compare every reward model
python run_evals.py --split val       # choose the agent's reward model on validation
python run_evals.py --n 50            # test evaluation
python run_bonus.py --split val       # choose the perplexity weight on validation
python run_bonus.py --split test      # bonus methods on test
```

Notes:
- **Python:** 3.11 or newer.
- **Hardware:** training uses Apple's MPS or CUDA when available. ModernBERT needs its own
  process on a 16 GB machine, which `train_rm.py` handles. Perplexity scoring downloads
  Qwen2.5-Coder-1.5B, about 3 GB.
- **Replay mode:** with `SQLRM_LLM_MODE=replay`, Claude is never called, and a missing cache
  entry raises an error.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Claude writes 8 candidates]
    G --> S[Guardrails: block writes, flag unsafe patterns]
    S --> X[Run each on the read-only database]
    X --> R[Reward model scores each]
    R --> P[Pick the best that runs and returns rows]
    P --> A[SQL, result, answer, confidence, critique]
```

### Database (`sqlrm/db.py`, `sqlrm/schema.py`)

A five-table shop: customers, categories, products, orders and order_items, with 300
customers and 48 products. The date is frozen at 2025-06-15, so "last month" always means
May 2025.

There are **three copies with different random data.** A query counts as correct only if it
matches the reference answer on all three, so a wrong query can't pass by luck (test-suite
accuracy, Zhong et al. 2020).

Connections are read-only, one per thread, with a 2-second timeout and a 5,000-row cap.

The prompt has two parts:
- **The schema and value lists.**
- **The business rules,** for example "revenue counts only completed orders" and "average
  order value = revenue / completed orders." They are a separate block, so the context
  ablation can remove them and nothing else.

### Synthetic dataset (`generate_dataset.py`, `sqlrm/templates.py`, `sqlrm/mutations.py`)

53 question templates in 6 families: revenue, counts, "never ordered" LEFT JOINs, HAVING
thresholds, ratios and lookups. Each template has two wordings and several parameter sets,
giving **267 questions**.

Each correct query is broken by **18 rules applied to the parsed SQL tree:**

| Failure pattern | Mutations |
|---|---|
| missing filters | missing filter, wrong extra filter, off-by-one date boundary |
| wrong aggregation | SUM(units) for revenue, AVG over rows instead of a ratio, COUNT(*) with a LEFT JOIN, integer division, list price instead of charged price, wrong GROUP BY, missing DISTINCT |
| unsafe patterns | SELECT *, cross join |
| misjoined tables | wrong join key, INNER instead of LEFT, LEFT JOIN filter moved to WHERE, unneeded one-to-many join |
| ordering | wrong sort direction, missing ORDER BY on top-k |

Three checks keep the dataset honest:

1. **Every broken variant is executed.** It's kept only if it's wrong on at least one
   database copy, or unsafe. 151 of 3,270 generated variants still returned the right
   answer, so a rule-made broken query can't be assumed wrong.
2. **A shortcut audit.** No SQL token appears only in broken queries, except `CROSS`, which is
   the unsafe pattern itself. The first version leaked `ASC`, `AVG`, `'web'` and others.
3. **Length balance.** 41% of broken variants are longer than the correct query and 56% are
   shorter, so "prefer the longer query" scores only 58%.

**1,579 broken variants** in the format the assignment asks for, split by template:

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

### Claude's labeled mistakes: the RLHF loop (`collect_claude_pairs.py`)

For each training question, Claude writes 16 candidates: 8 with the business rules in the
prompt and 8 without them. The rule-free half supplies realistic definition errors.

Every candidate is run and labeled against the reference. Of 2,608 candidates, 2,186 were
correct. 117 questions had at least one wrong candidate, which gave **999 (correct, wrong)
pairs**. Validation and test questions are never used here.

### Reward models (`train_rm.py`, `sqlrm/scorers.py`, `sqlrm/train.py`)

Every model gives one score per (question, SQL). It's trained on pairs with the Bradley-Terry
loss used for InstructGPT's reward model: `-log sigmoid(r(q, better) - r(q, worse))`. The
assignment's "question + SQL_A + SQL_B, which is better?" interface is `scorers.compare`. A
single score per query, rather than a model that reads both queries, avoids position bias and
needs N scores instead of N² comparisons to rank N candidates.

| Approach | What it is |
|---|---|
| Baselines | random; prefer longer or shorter SQL; keyword rules; guardrail flags |
| Hand-built features + logistic regression | 48 features from the parsed SQL and the question (`sqlrm/features.py`), e.g. "the question says revenue but the query doesn't multiply quantity by price" |
| Sentence embeddings + logistic regression | frozen `all-MiniLM-L6-v2`, question and SQL embedded separately |
| MiniLM cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` (22M parameters), fine-tuned; reads question and SQL together |
| ModernBERT cross-encoder | `answerdotai/ModernBERT-base` (149M parameters, pretrained partly on code) |
| MiniLM + hand-built features | weighted sum, weight chosen on validation |
| ... + Claude pairs | the same recipes, with the 999 Claude pairs added |

The cross-encoders also train on "less bad vs. more bad" pairs, where a safe wrong query beats
an unsafe one. A variant without them showed no difference.

**Why MiniLM:** the spec allows BERT-style models, LoRA on Llama 3 1B, sentence embeddings with
a classifier, or logistic regression.
- **Llama 3 1B with LoRA:** too large for about 1,000 training pairs, slow on a laptop, and
  hard for reviewers to rerun.
- **Embeddings:** they compress each text separately, so a one-character change like `>` to
  `>=` barely registers. The results confirm this: embeddings trail by 6.6 points on
  synthetic pairs.
- **MiniLM:** a small cross-encoder reads both texts together and trains in minutes. It also
  starts from a checkpoint already trained to score (query, passage) pairs.

### Agent (`sqlrm/agent.py`, `ask.py`)

1. **Candidates:** Claude writes 8 candidates, 4 independent samples and 4 from one call
   asking for "4 different queries, covering other reasonable readings." Independent samples
   from a strong model are nearly identical (1.1 different answers per question), which leaves
   nothing to choose between. The alternatives widen the pool, similar in spirit to
   CHASE-SQL's multiple generators.
2. **Guardrails:** they block anything that isn't a single read-only query, checked on the
   parsed syntax tree rather than with regexes, and flag unsafe or suspicious patterns.
3. **Execution:** every candidate runs on the read-only database.
4. **Scoring:** the reward model scores every candidate.
5. **Selection (`rm+checks`):** drop candidates that are blocked, unsafe, error or return
   nothing, then take the highest score. A query the guardrails block never runs, even if the
   reward model ranks it first (tested in `tests/test_agent.py`).
6. **Output:**
   - the best SQL, all scores and each candidate's status
   - the result rows and a one-sentence answer
   - a confidence: the share of candidates agreeing with the chosen answer
   - a needs-review flag
   - an optional critique
   - Snowflake and Databricks versions of the SQL

Other strategies, for comparison: reward model only, majority vote on results (self-consistency),
vote with reward-model tie-breaks, and the safety-filtered `rm+safety`.

### Evaluation (`run_evals.py`, `run_bonus.py`)

For each question, the evaluation collects five candidate pools from `claude-haiku-5-5`:
- **standard:** 8 independent samples, showing what you get with no selection
- **run A:** the agent's pool
- **run B:** a second, independent agent pool, for consistency
- **no rules:** run A's recipe without the business rules, for the context ablation
- **wording:** run A's recipe on the question's other wording

Every candidate is labeled, every reward model scores every candidate, and the records are
saved. `run_bonus.py` uses the same pools, so every bonus method is compared question by
question against the agent.

**Protocol:**
- Everything is chosen on validation questions: hyperparameters, the agent's reward model and
  the perplexity weight.
- Each method is then run on test once.
- Differences use a paired bootstrap that resamples templates. Questions from one template
  are near-duplicates, so resampling questions would make intervals too narrow.

## Results

### End to end, on 50 test questions

| Answer | Correct | Minus Claude's standard answer, points (95% CI) |
|---|---|---|
| Claude's standard answer, no selection | 90.2% | |
| a random candidate from the agent's pool | 87.7% | -2.5 (-6.9 to +1.2) |
| **agent: reward model + execution checks** | **94.0%** | +3.8 (-3.1 to +10.7) |
| majority vote on results | 93.2% | +2.9 (-0.1 to +6.7) |
| vote, ties broken by reward model | 94.0% | +3.8 (+0.5 to +7.3) |
| Claude Sonnet 5.5 as judge over the same 8 candidates | 86.0% | |
| ceiling: best candidate in the pool | 96.0% | +5.8 (+0.7 to +12.0) |

What the numbers mean:
- **Room to improve is small.** The agent closes about two-thirds of the 5.8-point gap to the
  ceiling. With 50 questions and 13 templates, its gain over the standard answer isn't
  statistically clear, though the same gain from vote with reward-model tie-breaks is.
- **The pool makes a single answer worse.** A single candidate from the agent's pool is right
  87.7% of the time, below the standard answer, because the "alternatives" are less often
  correct. Selection more than makes up for it.
- **The local reward model beats the large judge.** It scored 8.0 points higher than Sonnet
  (0.0 to +17.4). The judge picked worse than Claude's standard answer alone.

Execution stats for the agent's pool: 99.8% of candidates ran and returned rows, 0.2% returned
nothing, and none errored or were unsafe. Full output: [`results/e2e_test.md`](results/e2e_test.md).

### Reward models: synthetic pairs against Claude's real mistakes

Synthetic: 396 (good, bad) pairs from the 66 synthetic test questions. Real: 78 (correct,
wrong) pairs from Claude's candidates on the 16 test questions that had both.

| Reward model | Synthetic pairs | Real pairs | Agent accuracy with this model, N=8 |
|---|---|---|---|
| sentence embeddings + logistic regression | 89.6% | 47.4% | 92.0% |
| hand-built features + logistic regression | 96.2% | 52.6% | 80.0% |
| ModernBERT-base | 96.2% | 53.8% | 88.0% |
| MiniLM + hand-built features | 97.2% | 61.5% | 88.0% |
| MiniLM | 96.5% | 64.1% | 92.0% |
| **MiniLM + Claude pairs** (agent's model) | 93.7% | 75.6% | 94.0% |
| hand-built features + Claude pairs | 97.0% | 80.8% | 96.0% |

Simple baselines on synthetic pairs: random 50.0%, prefer longer SQL 57.7%, keyword rules
58.3%, guardrail flags 61.4%.

What this shows:
- **Synthetic accuracy is a poor guide.** The models are statistically tied on synthetic pairs
  (within about ±4 points), but far apart on real mistakes and in the agent.
- **Real data trades a little synthetic accuracy for a lot of real accuracy.** Claude pairs cost
  MiniLM 2.8 points on synthetic pairs and gained 11.5 on real ones.
- **The agent's model was chosen on validation, not on test.** The rule: best agent accuracy
  on validation, ties broken by accuracy on real pairs. MiniLM + Claude pairs and the hand-built
  features tied at 100% agent accuracy, and MiniLM + Claude pairs won the tie-break (73.0%
  against 66.2%). On test, the hand-built features + Claude pairs did better. The agent keeps the validation
  choice, because switching after seeing test results would overstate the gain.
- **Bigger wasn't better.** ModernBERT is 6.6 times larger than MiniLM and did worse on real
  mistakes.

Full synthetic comparison with paired intervals: [`results/rm_comparison.md`](results/rm_comparison.md).

### Bonus methods, on the same test pools

| Method | Correct | Minus agent, points (95% CI) |
|---|---|---|
| agent: reward model + checks | 94.0% | |
| + safety filter | 94.0% | 0.0 |
| perplexity alone, with checks | 94.0% | 0.0 (-5.8 to +6.0) |
| reward model + perplexity (weight 1, chosen on validation) | 94.0% | 0.0 |
| critique-then-refine, then reward model + checks | 94.0% | 0.0 |
| beam search (width 3, 2 rounds) | 94.0% | 0.0 |

All four bonus methods tie the agent, because they all miss the same three questions (see
[Label audit](#label-audit)). Each still did something measurable:

- **Safety filter.** Two new guardrail flags:
  - **missing value filter:** the question names a country, category, channel, status,
    segment, city or product that the query never uses, and doesn't group by. This is the
    read-query version of a missing WHERE clause.
  - **unbounded read:** a full dump of orders or order_items.

  Together with the existing missing-date-filter check, they raised **zero false alarms on all
  267 reference queries**. Claude never made these mistakes, so the filter never changed a
  pick. It's a backstop.
- **Perplexity as a secondary signal.** Qwen2.5-Coder-1.5B scores each query by the mean
  log-probability of its tokens, given the generator's prompt. The Claude API has no token
  probabilities, so a local model is needed. Perplexity alone scored 70.5% on real pairs.
  Added to the reward model, it raised real-pair accuracy from **75.6% to 80.8%**, but didn't
  change the agent's picks. It takes 0.3 s per candidate.
- **Critique-then-refine.** Claude Haiku reviews each candidate against the business rules and
  the first rows of the candidate's own result, then accepts or fixes it. On test it **fixed 14
  wrong candidates and broke 3 correct ones**. The reward model was already picking correct
  candidates, so the final answers didn't change. The critique also wrongly approved all three
  of the agent's wrong answers. It costs $0.05 per 50 questions.
- **Beam search.** The Claude API offers no token-level control, so this is a beam over whole
  queries: keep the 3 best by reward-model score, refine them, rescore, and repeat. It added
  only 0.06 new candidates per question, because most refinements returned the query unchanged.

Full output: [`results/bonus_test.md`](results/bonus_test.md).

### Context ablation: business rules removed from the prompt

| | Validation, with rules | Validation, without | Test, with rules | Test, without |
|---|---|---|---|---|
| Claude's standard answer | 89.5% | 75.7% | 90.0% | 87.0% |
| agent, N=8 | 100.0% | 84.2% | 94.0% | 82.0% |
| ceiling, N=8 | 100.0% | 100.0% | 96.0% | 96.0% |

- **Definitions matter most.** Removing them cost 14 points on validation and 3 on test.
- **Selection can't replace them.** Without the rules, the reward model gained +8.6 points on
  validation and lost 5.0 on test, and both intervals include zero. A good pool still contains
  the right answer (the ceiling stays at 96 to 100%), but the reward model can't reliably find
  it without knowing the definitions.

### Consistency and abstaining

| Strategy | Same answer, two independent runs | Same answer, two wordings |
|---|---|---|
| Claude's standard answer | 94.0% | 88.0% |
| agent (reward model + checks) | 98.0% | 90.0% |
| vote, ties broken by reward model | 100.0% | 90.0% |

- **Consistency:** selection made repeated runs more consistent, but barely changed
  sensitivity to wording.
- **Abstaining:** requiring at least 40% of candidates to agree answered 96% of test questions
  at 95.8% accuracy. Even unanimous answers were wrong twice. When every candidate makes the
  same mistake, agreement can't catch it.

## Label audit

A question with two defensible answers is a bad label for any model, and it shows up as a
false "error."

**Training and validation questions, fixed before any evaluation.** After Claude's first pass, 6
of its 10 misses on training and validation questions were ambiguous questions:

| Template | Ambiguity | Fix |
|---|---|---|
| T45, return rate by channel | a fraction (0.08) or a percentage (8%)? | the question now says "as a percentage" |
| T48, customers who bought X | two customers share a name, so a name-only answer merges them | the question now asks for customer IDs |
| T30, products per category | list categories that have zero? | the question now says "including categories with none" |

I rebuilt the dataset and retrained every model after these fixes.

**Test questions, found afterwards and left unchanged.** The agent's three remaining test
mistakes:

| Question | Agent's answer | Reference |
|---|---|---|
| T43, "What share of orders in Q1 2025 were returned?" | a fraction | a percentage |
| T43, "What share of orders in April 2025 were completed?" | a fraction | a percentage |
| T18, "average spend per customer in each segment" | averages over every customer in the segment | averages over customers who ordered |

The first two are the same fraction-or-percentage ambiguity as T45. In both, all 8 candidates
gave a fraction, so no selection method could match the reference. The third is a reasonable
alternative reading.

I didn't change these questions, because editing the test set after seeing results would make
it a second validation set. Under a lenient reading, the agent answered 49 or 50 of the 50 test
questions correctly.

## Design decisions

- **Split by template, not by question,** so rewordings never appear on both sides of a split.
- **Test-suite accuracy on three database copies,** so a wrong query can't pass on one lucky dataset.
- **Answer comparison** (`sqlrm/compare.py`):
  - numbers to 2 decimals, and 5 equals 5.0
  - column names and column order ignored
  - row order only when the question implies one
  - extra columns allowed
- **Execution-verified negatives, a shortcut audit and length balance,** so the synthetic test
  measures understanding rather than surface cues.
- **Scalar reward trained on pairs,** following InstructGPT. It avoids position bias and N²
  comparisons, and still provides the A-or-B interface.
- **Guardrails separate from the reward model.** A learned model is never the only thing
  between a query and `DROP TABLE`.
- **Selection on validation, test used once,** with paired, template-level bootstrap intervals.
- **Real mistakes as the main measure.** Synthetic pairs are the dataset the assignment asks
  for, but the reward model's actual job is ranking an LLM's real candidates.
- **A label audit before evaluating,** using only training and validation questions.
- **Record and replay** for every Claude call, plus saved candidate records, so reviewers need
  no key.

## Limitations

- **Few real mistakes on test.** Only 16 of the 50 test questions had both correct and wrong
  candidates, giving 78 real pairs, so many intervals are wide.
- **Easy questions for a strong model.** A five-table schema and template questions leave Claude
  Haiku 5.5 little room to fail when the business rules are in the prompt.
- **Pool diversity comes from a prompt.** The "write different queries" alternatives are less
  often correct, so the pool is partly built to give the reward model choices.
- **Errors that agreement can't catch.** When every candidate makes the same mistake, neither
  selection, critique nor abstaining helps.
- **One schema.** The reward model never sees the schema, so a new database needs retraining or
  schema-aware input.
- **Heuristic checks.** The guardrail and feature patterns are tuned to these templates.
- **Reproducibility of training.** Training on Apple MPS isn't bit-for-bit deterministic, so
  retrained models can differ slightly. Evaluations reproduce exactly from the saved records.

## Next steps

1. Harder questions where a strong model fails more often: multi-step logic, ambiguous
   definitions, and matching one customer across spellings ("Acme Inc" and "acme_inc").
2. A second round of the RLHF loop: label the agent's new mistakes and retrain.
3. A written clarification policy, such as "shares are percentages," added to the business rules.
   This targets the fraction-or-percentage ambiguity behind most remaining errors.
4. Policy training: DPO or GRPO on a small open model, with the reward model plus execution as
   the reward, as in SQL-R1.

## Repository layout

```
generate_dataset.py      build databases and the synthetic dataset
collect_claude_pairs.py  label Claude's candidates on training questions (the RLHF loop's data)
train_rm.py              train and compare reward models
ask.py                   ask the agent one question
run_evals.py             end-to-end evaluation (validation chooses the agent's model, test reports)
run_bonus.py             safety filter, perplexity, critique-then-refine and beam search
make_figures.py          the README charts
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
  refine.py              critique-then-refine, beam search
  perplexity.py          Qwen perplexity scorer
data/                    databases, datasets, Claude cache (llm_cache/)
models/                  logistic regressions and the agent's MiniLM (44 MB)
results/                 comparison tables, evaluation records, figures
tests/                   79 tests
```

## Progress log

### 2026-12-08: setup
- Created the GitHub repo. `.env` is git-ignored, and commits use a noreply address.

### 2026-12-09: database, dataset and guardrails
- Built the shop database in three copies, and wrote 48 templates and 18 mutation types.
- **Found:** 147 generated "broken" queries still returned the right answer. Every variant is
  now run, and those are dropped.
- **Found:** words like `ASC`, `AVG` and `'web'` appeared only in broken queries, and most broken
  queries were shorter. I fixed the rendering, added 5 templates and balanced lengths.

### 2026-12-09: reward models, agent and harness
- Compared 11 approaches on synthetic pairs, and added paired bootstrap comparisons.
- **Problem:** ModernBERT stalled after pushing a 16 GB machine into 20 GB of swap. Fixed with
  one process per model, smaller micro-batches and gradient checkpointing.

### 2026-12-09: Claude runs and the RLHF loop
- **Bug:** a SQLite connection shared across threads deadlocked the first batch. Each thread now
  has its own connection, with a regression test.
- **Found:** Claude was right 95% of the time on its first try, and 6 of its 10 misses were
  ambiguous questions. I fixed 3 templates, rebuilt the dataset and retrained.
- Added the mixed candidate pool, after measuring candidate pools on validation.
- Collected 999 Claude pairs, chose the agent's model on validation and ran the test evaluation once.
- **Bugs:** the judge parser joined every digit in a reply ("0, 1, 3" became 13), and consistency
  compared exact fingerprints. Both were fixed before the test run.

### 2026-12-10: bonus items
- Added the safety filter, perplexity scoring, critique-then-refine, beam search, the agent's
  critique text and synthetic-pair accuracy in `run_evals.py`. Chose settings on validation,
  then ran test once. All tie the agent at 94.0%.
- **Found:** two of the three remaining test mistakes are the fraction-or-percentage ambiguity,
  in a test template. I left them unchanged and documented them in the label audit.
- Added the two charts.

## References

- Ouyang et al., [*Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155) (InstructGPT), NeurIPS 2022. Pairwise reward-model loss.
- Gao, Schulman and Hilton, [*Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760), 2022. Why best-of-N with a flawed reward model gets worse with N.
- Ma et al., [*SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning*](https://arxiv.org/abs/2504.08600), NeurIPS 2025. Execution rewards and self-consistency selection.
- Roy Dipta, Kalmath and Husmann, [*When RLHF Meets Text2SQL*](https://scale.com/blog/rlhf-text2sql), Scale AI blog, January 2025. Execution plus an LLM judge as a hybrid reward.
- Pourreza et al., [*CHASE-SQL: Multi-Path Reasoning and Preference Optimized Candidate Selection in Text-to-SQL*](https://arxiv.org/abs/2410.01943), 2024. Diverse generators plus a trained selector.
- Zhong, Yu and Klein, [*Semantic Evaluation for Text-to-SQL with Distilled Test Suites*](https://arxiv.org/abs/2010.02840), EMNLP 2020. Test-suite accuracy.
- Shi et al., [*Natural Language to Code Translation with Execution*](https://arxiv.org/abs/2204.11454), EMNLP 2022. Execution-based selection.
