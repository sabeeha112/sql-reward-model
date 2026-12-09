# SQL Reward Model: a mini-RLHF pipeline for text-to-SQL

A small reward model that scores SQL queries for correctness, safety and fit with a
natural-language question, plus an agent that uses it to pick the best of several
LLM-generated queries, and an evaluation harness that measures both.

> **Status (2026-12-09):** the database, dataset, guardrails and reward-model comparison
> are done, and their results are below. The agent and evaluation harness are built and
> tested offline with fake candidates, but have not been run against Claude yet. See
> [Next steps](#next-steps) and the [progress log](#progress-log).

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Results so far](#results-so-far-reward-models-on-the-synthetic-test-set)
- [Design decisions](#design-decisions)
- [Known limitations](#known-limitations)
- [Next steps](#next-steps)
- [Repository layout](#repository-layout)
- [Progress log](#progress-log)
- [References](#references)

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate

python generate_dataset.py          # databases + dataset, a few seconds
python -m pytest                    # 72 tests, about 1 second

python train_rm.py                  # train and compare every reward model (about 25 min on an M-series Mac)
python train_rm.py --only minilm    # or train one approach
python train_rm.py --report         # rebuild the comparison from saved scores, no training

cp .env.example .env                # then add ANTHROPIC_API_KEY
python ask.py "What was total revenue by category last month?"
python run_evals.py --n 50          # end-to-end evaluation (not yet run, see Status)
```

Python 3.11 or newer. Training uses Apple's MPS or CUDA when available and falls back to CPU.
The two logistic-regression models are committed in `models/`. The cross-encoder weights
(44 MB for MiniLM, 289 MB for ModernBERT) are not, so `train_rm.py` rebuilds them.

## How it works

```mermaid
flowchart LR
    Q[Question] --> G[Claude writes N candidate queries]
    G --> S[Guardrails: block writes, flag SELECT * and cartesian joins]
    S --> X[Run each on the read-only database]
    X --> R[Reward model scores each candidate]
    R --> P[Pick one: reward model + execution checks, or vote]
    P --> A[Answer, confidence, needs-review flag]
```

### 1. Toy database (`sqlrm/db.py`, `sqlrm/schema.py`)

A five-table shop (customers, categories, products, orders, order_items) with about
300 customers and 48 products. The date is frozen at 2025-06-15, so "last month" always
means May 2025. There are **three copies with different random data** (seeds 0, 1 and 2),
used for test-suite accuracy (see [Design decisions](#design-decisions)).

Connections are opened read-only with `PRAGMA query_only`. A query is stopped after
2 seconds, and at most 5,000 rows are fetched.

### 2. Synthetic preference dataset (`generate_dataset.py`, `sqlrm/templates.py`, `sqlrm/mutations.py`)

- **53 question templates in 6 families:** revenue, counts, LEFT JOIN and "never ordered"
  questions, HAVING thresholds, ratios, and lookups. Each template has two wordings and
  several parameter sets (period, category, country and so on), giving **267 questions**.
- **18 rule-based corruptions** applied to the parsed SQL tree, grouped into the
  assignment's failure patterns:

  | Category | Mutations |
  |---|---|
  | filters | missing filter, wrong extra filter, off-by-one date boundary |
  | aggregation | SUM(units) instead of revenue, AVG over rows instead of a ratio, COUNT(*) with a LEFT JOIN, integer division, list price instead of charged price, wrong GROUP BY column, missing DISTINCT |
  | unsafe | SELECT *, cross join |
  | joins | wrong join key, INNER instead of LEFT, LEFT JOIN filter moved to WHERE, unneeded one-to-many join |
  | ordering | wrong sort direction, missing ORDER BY on top-k |

- **Every broken variant is executed** on all three databases. It's kept only if it gives
  a wrong answer on at least one copy, or is unsafe. 147 of 3,264 generated variants still
  gave the right answer and were dropped. Most of those were off-by-one boundaries (73) and
  added filters (51), so a rule-made broken query can't be assumed wrong.
- Each question keeps up to 6 broken variants, at most one of them unsafe, rotating across
  categories and alternating between longer and shorter than the correct query.

Totals: **1,579 broken variants** (filters 568, joins 417, aggregation 284, unsafe 267,
ordering 43). Of these, 41% are longer than the correct query and 56% are shorter.
Full statistics are in `data/dataset_stats.json`.

| Split | Questions | Templates |
|---|---|---|
| train | 163 | 32 |
| validation | 38 | 8 |
| test | 66 | 13 |

Each row has the format the assignment asks for, plus metadata:

```json
{"question": "What was total revenue by category last month?",
 "sql_good": "SELECT cat.name AS category, SUM(oi.quantity * oi.unit_price) AS revenue FROM orders AS o JOIN ...",
 "sql_bad": ["SELECT cat.name AS category, SUM(oi.quantity) AS revenue FROM ...", "SELECT * FROM orders AS o JOIN ..."],
 "bad_meta": [{"failure_type": "wrong_aggregation", "category": "aggregation", "quality": "wrong"}, "..."],
 "split": "train", "template_id": "T01", "difficulty": "moderate"}
```

### 3. Reward models (`train_rm.py`, `sqlrm/scorers.py`, `sqlrm/train.py`)

Every model outputs **one score per (question, SQL)**, trained on pairs with the
Bradley-Terry loss used for InstructGPT's reward model:
`loss = -log sigmoid(r(q, better) - r(q, worse))`. The assignment's "question + SQL_A +
SQL_B, which is better?" interface is `scorers.compare(scorer, q, a, b)`, which returns
P(A is better) = sigmoid(r_A - r_B).

The approaches compared:

| Approach | What it is |
|---|---|
| Baselines | random, prefer longer SQL, prefer shorter SQL, keyword rules (SELECT *, CROSS JOIN), guardrail flags |
| Hand-built features + logistic regression | 48 features from the parsed SQL and the question, e.g. "the question says revenue but the query doesn't multiply quantity by price" (`sqlrm/features.py`) |
| Sentence embeddings + logistic regression | frozen `all-MiniLM-L6-v2` embeddings of the question and the SQL, embedded separately |
| MiniLM cross-encoder | `cross-encoder/ms-marco-MiniLM-L6-v2` (22M parameters), fine-tuned. It reads the question and the SQL together. |
| ModernBERT cross-encoder | `answerdotai/ModernBERT-base` (149M parameters, pretrained partly on code), same setup |
| MiniLM + hand-built features | weighted sum of the two scores, weight chosen on validation |

The cross-encoders also train on extra "less bad vs. more bad" pairs (weight 0.5): a
safe query that answers wrong beats an unsafe one. One MiniLM variant trains without
them, to measure their effect.

### 4. Agent (`sqlrm/agent.py`, `ask.py`)

For each question, Claude (`claude-haiku-5-5` by default) writes N independent candidate
queries, one independent API call each. Each candidate goes through the guardrails, runs on the
database, and gets a reward-model score. Then one of six selection strategies picks the
answer:

| Strategy | Rule |
|---|---|
| `first` | Claude's first candidate, no selection |
| `random` | a random candidate |
| `rm` | highest reward-model score |
| `rm+checks` (default) | drop candidates that are blocked, unsafe, error or return nothing, then take the highest score |
| `vote` | the result most candidates agree on (self-consistency) |
| `vote+rm` | the most common result, ties broken by reward-model score |

The agent returns:
- the chosen SQL and every candidate's score and status
- the result rows and a one-sentence answer
- a confidence: the share of runnable candidates that agree with the chosen answer
- a **needs review** flag when confidence is below a threshold
- the chosen SQL rendered in Snowflake and Databricks dialects, via sqlglot

### 5. Evaluation harness (`run_evals.py`)

`python run_evals.py --n 50` evaluates 50 test questions with 8 candidates each and reports:

1. Execution stats: share of candidates that run, error, are unsafe, return nothing, or are correct
2. Reward-model accuracy on **Claude's real mistakes**: (correct, wrong) candidate pairs from the same question
3. End-to-end QA accuracy per strategy at N = 1, 2, 4 and 8, against an oracle ceiling (any candidate correct), plus Claude-as-judge as a baseline
4. Abstaining: accuracy on answered questions against the share answered, at several confidence thresholds
5. Consistency: the same answer across two independent runs, and across the question's two wordings
6. Context ablation: the same pipeline with the business rules removed from the prompt
7. Cost and latency

All Claude replies are cached in `data/llm_cache/`, and every labeled candidate is saved to
`results/e2e_candidates.jsonl`. Reviewers can rerun the evaluation with
`SQLRM_LLM_MODE=replay` (no API calls), or rebuild every number with `--from-records`
(no API key and no trained models).

## Results so far: reward models on the synthetic test set

66 test questions from 13 templates never seen in training, giving 396 (good, bad) pairs.
Settings were chosen on validation, and each approach was scored on test once. Intervals are 95% bootstrap
intervals that **resample whole templates**, because questions from one template are
near-duplicates. Full output: [`results/rm_comparison.md`](results/rm_comparison.md).

| Approach | Test pairwise accuracy (95% CI) | Test top-1 (95% CI) |
|---|---|---|
| prefer shorter SQL | 42.3% (36.9 to 47.6) | 0.0% |
| random | 50.0% | 14.3% |
| prefer longer SQL | 57.7% (52.4 to 63.1) | 1.5% |
| keyword rules (SELECT *, CROSS JOIN) | 58.3% | 16.7% |
| guardrail flags | 61.7% (60.2 to 63.4) | 18.0% |
| sentence embeddings + logistic regression | 89.4% (84.6 to 94.0) | 45.5% (25.4 to 65.7) |
| MiniLM cross-encoder, no less-bad pairs | 95.5% (91.1 to 99.0) | 74.2% (50.0 to 94.2) |
| MiniLM cross-encoder | 95.7% (91.7 to 99.0) | 74.2% (50.0 to 94.2) |
| hand-built features + logistic regression (selected on validation) | 96.2% (92.9 to 99.0) | 77.3% (57.4 to 94.0) |
| ModernBERT-base cross-encoder | 96.2% (92.2 to 99.5) | 77.3% (53.5 to 97.0) |
| MiniLM + hand-built features | 97.2% (93.8 to 100.0) | 83.3% (62.7 to 100.0) |

*Pairwise:* the share of (good, bad) pairs where the good query scores higher.
*Top-1:* the share of questions where the good query beats all of its broken variants.

**Paired comparison**, hand-built features minus each approach, on the same questions:

| Other approach | Pairwise difference, points (95% CI) |
|---|---|
| MiniLM + hand-built features | -1.0 (-2.5 to 0.0) |
| ModernBERT-base | 0.0 (-2.9 to +3.9) |
| MiniLM | +0.5 (-2.1 to +4.2) |
| sentence embeddings | **+6.8 (+2.6 to +11.3)** |
| best baseline (guardrail flags) | **+34.5 (+30.1 to +38.3)** |

**What this shows**

- **The test can't be gamed by surface cues.** "Prefer the longer query" gets 58% and
  keyword rules get 58%. An early version of the dataset had broken queries that were
  shorter, or used words that never appeared in correct queries. Both were fixed before
  training (see the [progress log](#progress-log)).
- **Embedding the question and SQL separately loses the small errors.** Embeddings plus
  logistic regression trail the hand-built features by 6.8 points, and the interval
  excludes zero. A one-character change like `>` to `>=` barely moves a sentence embedding.
- **The hand-built features, MiniLM and ModernBERT are statistically tied.** Every gap is
  within ±4 points, and every interval includes zero. ModernBERT is 6.6 times larger and
  gains nothing measurable here.
- **This tie on synthetic data is optimistic for the hand-built features.** They were
  written knowing how the broken queries are generated. The deciding test is Claude's
  real mistakes (next steps).
- **The learned models are weaker on aggregation mistakes:** 83% against 91% for the
  hand-built features. Filter, join, ordering and unsafe errors are all at 97% or higher.
- **The "less bad vs. more bad" pairs had no measurable effect** (95.7% with, 95.5% without).
- Combining MiniLM with the hand-built features gave the best number (97.2%), but the gain
  over the features alone is small and its interval touches zero.

Training settings that were chosen on validation:
- **MiniLM:** learning rate 1e-4, picked over 3e-5; best at epoch 8; 2.5 minutes.
- **ModernBERT:** learning rate 5e-5; best at epoch 4; 12 minutes.
- **Logistic regression:** C = 0.01 for the features, C = 10 for the embeddings.

## Design decisions

- **Split by template, not by question.** Rewordings of one question never appear on both
  sides of the split. A random split would inflate every score.
- **Test-suite accuracy.** A query counts as correct only if it matches the reference on
  all three database copies, so a wrong query can't pass by luck on one dataset
  (Zhong et al. 2020).
- **Answer comparison rules** (`sqlrm/compare.py`):
  - numbers are compared to 2 decimals, and 5 equals 5.0
  - column names and column order are ignored
  - row order matters only when the question implies an order
  - extra columns are allowed (such as an id next to a name), as long as the requested ones match
- **Shortcut audit.** A test fails if any SQL token appears only in broken queries.
  `CROSS` is the one allowed exception, because the cross join is the unsafe pattern
  itself. Another test keeps the share of longer broken queries between 30% and 70%.
- **Scalar reward, trained on pairs.** Reading A and B together would let the order of
  the queries bias the result, and ranking N candidates would take N² comparisons. A
  scalar score avoids both and still provides the A-or-B interface.
- **Guardrails are separate from the reward model.** A learned model should never be the
  only thing between a query and `DROP TABLE`. Rules block what's unacceptable, and the
  reward model ranks what's left (`sqlrm/guardrails.py`, which checks the parsed syntax tree).
- **Choose on validation, report on test once.** With 11 approaches, picking by test score
  would overstate the winner. Approaches are compared question by question with a paired
  bootstrap, so question difficulty cancels out.
- **Business rules are a separate block in the prompt** (`sqlrm/schema.py`). The context
  ablation can then drop exactly the definitions, such as "revenue counts only completed
  orders," and measure how many errors are definition errors rather than SQL errors.
- **Record and replay for Claude.** Responses are cached and committed, so evaluation
  numbers can be reproduced without a key.

## Known limitations

- **One schema.** The reward model is trained on one five-table database and never sees
  the schema, so it would need retraining (or schema-aware input) for a new database.
- **Synthetic negatives.** Every training mistake comes from 18 hand-written rules.
  Claude's real mistakes may look different. Measuring that gap is the next step.
- **Small test set.** Results rest on 13 test templates, so intervals are wide and only
  clear differences are detectable.
- **Heuristic checks.** The time-word and question-cue patterns in the guardrails and
  features are regular expressions tuned to these templates.
- **Reproducibility.** Training on Apple MPS isn't bit-for-bit deterministic, so retrained
  cross-encoders can differ slightly from the reported numbers.

## Next steps

These need an Anthropic API key in `.env`. With `claude-haiku-5-5` writing candidates and
`claude-sonnet-5-5` as the judge, the expected cost is about $1 to $2.

1. **Validation questions.** Collect Claude's candidates for the 38 validation questions,
   and choose the agent's reward model by its accuracy on real mistakes there. That keeps
   the test set untouched.
2. **Training questions: the RLHF loop.** Collect candidates for the 163 training
   questions, label them by running them, add the resulting (correct, wrong) pairs to
   training, retrain, and measure the change on real mistakes.
3. **Test questions.** Run `run_evals.py --n 50`, commit the cache and records, and add
   the results to this README.
4. **Write-up.** Error analysis of 3 to 5 cases where the reward model picked wrong, and
   final recommendations.

Possible later work: DPO or GRPO fine-tuning of a small open model, using the reward model
and execution checks as the reward (as in SQL-R1), and evaluation on Spider or BIRD.

## Repository layout

```
generate_dataset.py      build databases and dataset
train_rm.py              train and compare reward models
ask.py                   ask the agent one question
run_evals.py             end-to-end evaluation
sqlrm/
  config.py              paths and constants
  schema.py              schema, business rules, LLM prompt
  db.py                  database builder and read-only executor
  compare.py             answer comparison, test-suite accuracy
  guardrails.py          static safety checks on the parsed SQL
  templates.py           53 question templates with correct SQL
  mutations.py           18 rule-based corruptions
  dataset.py             labeling, balancing and splitting
  features.py            48 hand-built features
  scorers.py             baselines, logistic regressions, cross-encoder, loader
  train.py               Bradley-Terry training loop
  rm_eval.py             accuracy, bootstrap intervals, paired comparisons
  llm.py                 Claude client with record and replay
  agent.py               candidate generation, selection, answer
data/                    databases, dataset, dataset stats (and later the Claude cache)
models/                  logistic-regression weights (cross-encoders are rebuilt locally)
results/                 comparison tables and saved scores
tests/                   72 tests
```

## Progress log

### 2026-12-08: setup
- Created the private GitHub repo with a `.gitignore` that excludes `.env`. Commits use a noreply address.

### 2026-12-09: database, dataset, guardrails (commit `ef14cf9`)
- Built the five-table shop database in three seeded copies, with read-only connections,
  a 2-second timeout and a 5,000-row cap.
- Wrote 48 question templates and 18 mutation types on sqlglot syntax trees.
- **Found:** 147 of 3,264 generated broken variants still returned the right answer. The
  dataset now runs every variant and drops those.
- **Found:** the first dataset had several SQL tokens that appeared only in broken
  queries (`ASC`, `AVG`, `'web'`, `order_item_id`, the alias `oix`). Any of them would
  have let a model spot broken queries without understanding them. Fixes:
  - sort flips render as a person would write them
  - added joins use natural aliases
  - added filters are merged into the WHERE clause without extra parentheses
  - 5 new templates (T49 to T53) use those tokens correctly

  After the fixes, only `CROSS` remains.
- **Found:** 61% of broken queries were shorter than the correct one, and unsafe variants
  were easy to spot. I capped unsafe variants at one per question and alternated longer and
  shorter picks.
- Wrote 64 tests covering the database, comparison rules, guardrails, mutations, and
  dataset hygiene.

### 2026-12-09: reward models, agent and evaluation harness (commit `b040b93`)
- Trained and compared 11 scoring approaches (5 baselines, 6 learned), with results above.
- Added paired bootstrap comparisons that resample templates, after deciding the 66-question
  test set was too small to rank close approaches by their overall scores.
- **Problem:** the first ModernBERT run stalled. It used 11 GB on a 16 GB machine, which
  pushed 20 GB into swap. Fixes:
  - each model now trains in its own process (`train_rm.py --only`)
  - ModernBERT processes one question group per forward pass and adds up gradients
  - gradient checkpointing

  It then trained in 12 minutes.
- Refined the `SELECT *` guardrail so a star over the query's own subquery or WITH clause
  isn't flagged.
- Built the agent, the CLI, the record-and-replay Claude client and the evaluation
  harness. They were tested offline with a fake candidate generator. Total tests: 72.
- Read and compared two related works, SQL-R1 and Scale AI's "When RLHF Meets Text2SQL".
  Both score SQL against a reference answer, which isn't available for a new question.
  This project's reward model learns to predict that signal without a reference. Scale's
  finding that execution plus a judge beats either alone motivated the combined and
  judge baselines.

## References

- Ouyang et al., *Training language models to follow instructions with human feedback* (InstructGPT), 2022. Pairwise reward-model loss.
- Ma et al., *SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning*, arXiv:2504.08600, 2025. Layered execution rewards and self-consistency selection.
- Roy Dipta, Kalmath and Husmann, *When RLHF Meets Text2SQL*, Scale AI blog, January 2025. Hybrid execution-plus-LLM reward.
- Zhong, Yu and Klein, *Semantic Evaluation for Text-to-SQL with Distilled Test Suites*, EMNLP 2020. Test-suite accuracy.
- Shi et al., *Natural Language to Code Translation with Execution*, EMNLP 2022. Execution-based selection among samples.
- Gao, Schulman and Hilton, *Scaling Laws for Reward Model Overoptimization*, 2022. Why best-of-N needs a check against the reward model being gamed.
