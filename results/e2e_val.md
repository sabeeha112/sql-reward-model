# End-to-end evaluation (val split)

38 val questions from 8 templates. Candidates from `claude-haiku-5-5`. The agent's pool has 8 candidates per question: 4 independent samples plus 4 from one "write 4 different queries" call. Agent's reward model: **MiniLM cross-encoder + Claude pairs**. A candidate is correct only if its result matches the reference on all three database copies. Intervals are 95% bootstrap intervals that resample templates.

## 1. Candidates

- Claude's standard answer is correct 88.5% of the time, and its 8 independent samples give 1.11 different answers per question on average.
- In the agent's pool, 87.2% of candidates are correct, with 1.45 different answers per question.
- Status of pool candidates: ok 100.0%

## 2. Reward model accuracy: synthetic (good, bad) pairs and Claude's real mistakes

Synthetic: the 66 held-out test questions of the synthetic dataset, every (good, bad) pair (from `results/rm_comparison.json`). Real: (correct, wrong) candidate pairs from the same question's pool; 14 questions had both.

| Reward model | Synthetic pairs (95% CI) | Real pairs | Real pairwise accuracy (95% CI) | Real, difference from agent's model, points (95% CI) |
|---|---|---|---|---|
| sentence embeddings + logistic regression | 89.6% (84.7% to 94.4%) | 74 | 78.4% (71.7% to 91.2%) | +5.4 (-15.2 to +21.9) |
| feature logistic regression + Claude pairs | 97.0% (93.1% to 100.0%) | 74 | 64.9% (32.1% to 100.0%) | -8.1 (-59.5 to +28.0) |
| feature logistic regression | 96.2% (92.9% to 99.0%) | 74 | 66.2% (52.8% to 88.2%) | -6.8 (-24.2 to +15.5) |
| MiniLM cross-encoder + Claude pairs | 93.7% (89.4% to 97.6%) | 74 | 73.0% (57.0% to 91.7%) | agent's model |
| MiniLM cross-encoder, no less-bad pairs | 97.0% (94.1% to 99.3%) | 74 | 59.5% (37.6% to 77.2%) | -13.5 (-20.4 to -0.0) |
| MiniLM cross-encoder | 96.5% (93.2% to 99.1%) | 74 | 58.1% (33.3% to 82.3%) | -14.9 (-25.0 to -3.6) |
| ModernBERT-base cross-encoder | 96.2% (91.9% to 100.0%) | 74 | 56.8% (40.9% to 71.0%) | -16.2 (-24.1 to -4.0) |
| MiniLM cross-encoder + hand-built features | 97.2% (93.8% to 100.0%) | 74 | 56.8% (35.6% to 83.8%) | -16.2 (-28.6 to +8.0) |

## 3. End-to-end QA accuracy

Strategies pick from N candidates drawn from the pool (averaged over 30 random draws).

| Strategy | N=1 | N=2 | N=4 | N=8 | N=8 minus standard answer, points (95% CI) |
|---|---|---|---|---|---|
| Claude's standard answer (no selection) | 88.5% | | | | |
| random candidate from the pool | 88.8% | 88.8% | 88.8% | 88.8% | +0.3 (-6.1 to +8.7) |
| reward model only | 88.8% | 92.0% | 95.3% | 100.0% |  |
| reward model + execution checks (agent default) | 88.8% | 92.0% | 95.3% | 100.0% | +11.5 (+0.0 to +32.4) |
| majority vote on results | 88.8% | 89.0% | 89.6% | 89.6% | +1.2 (+0.0 to +3.0) |
| vote, ties broken by reward model | 88.8% | 92.0% | 92.7% | 92.1% | +3.6 (+0.0 to +8.9) |
| oracle: best candidate in the pool (ceiling) | 88.8% | 95.2% | 98.6% | 100.0% | +11.5 (+0.0 to +32.4) |
| reward model + checks, using sentence embeddings + logistic regression | 88.8% | 92.1% | 93.8% | 94.7% | |
| reward model + checks, using feature logistic regression + Claude pairs | 88.8% | 88.8% | 87.4% | 86.8% | |
| reward model + checks, using feature logistic regression | 88.8% | 90.5% | 91.8% | 100.0% | |
| reward model + checks, using MiniLM cross-encoder, no less-bad pairs | 88.8% | 89.8% | 90.4% | 92.1% | |
| reward model + checks, using MiniLM cross-encoder | 88.8% | 89.6% | 89.8% | 89.5% | |
| reward model + checks, using ModernBERT-base cross-encoder | 88.8% | 89.4% | 90.2% | 92.1% | |
| reward model + checks, using MiniLM cross-encoder + hand-built features | 88.8% | 88.9% | 89.2% | 92.1% | |

Claude as judge (`claude-sonnet-5-5`, sees all 8 candidates and their first result rows): **81.6%**; reward model + checks minus judge: +18.4 (+0.0 to +46.0) points.

Other paired differences at N=8: rm+checks vs vote: +10.3 (+0.0 to +31.0); vote+rm vs vote: +2.5 (+0.0 to +7.3)

## 4. Abstaining (reward model + checks, N=8)

Confidence is the share of runnable candidates that agree with the chosen answer. Below the threshold the agent says 'needs review' instead of answering.

| Threshold | Answered | Accuracy when answered | Wrong answers given |
|---|---|---|---|
| 0.00 | 100.0% | 100.0% | 0 |
| 0.25 | 100.0% | 100.0% | 0 |
| 0.40 | 92.1% | 100.0% | 0 |
| 0.50 | 92.1% | 100.0% | 0 |
| 0.60 | 84.2% | 100.0% | 0 |
| 0.75 | 79.0% | 100.0% | 0 |
| 1.00 | 57.9% | 100.0% | 0 |

## 5. Consistency

Same answer across two independent runs (different samples), and across the two wordings of a question. Two answers count as the same if their rows match the way correctness is judged (column names, column order and row order ignored; extra columns allowed).

| Strategy | Two runs | Two wordings |
|---|---|---|
| Claude's standard answer (no selection) | 97.4% | 89.5% |
| reward model + execution checks (agent default) | 89.5% | 97.4% |
| majority vote on results | 100.0% | 94.7% |
| vote, ties broken by reward model | 100.0% | 97.4% |

## 6. Context ablation: business rules removed from the prompt

| | With rules | Without rules |
|---|---|---|
| Claude's standard answer (no selection) | 89.5% | 75.7% |
| reward model + execution checks (agent default), N=8 | 100.0% | 84.2% |
| majority vote on results, N=8 | 89.6% | 77.2% |
| vote, ties broken by reward model, N=8 | 92.1% | 79.0% |
| oracle: best candidate in the pool (ceiling), N=8 | 100.0% | 100.0% |

Without rules, reward model + checks minus standard answer: +8.6 (-14.1 to +34.2) points; minus vote: +7.0 (-15.0 to +31.5) points.

## 7. Cost and latency

- Claude calls: 760 (0 live), 870,807 input and 189,812 output tokens, **$0.18** at list price.
- Live Claude latency: every reply came from the cache in this run.
- Reward model time per candidate: sentence embeddings + logistic regression 1.7 ms, feature logistic regression + Claude pairs 0.79 ms, feature logistic regression 0.37 ms, MiniLM cross-encoder + Claude pairs 2.33 ms, MiniLM cross-encoder, no less-bad pairs 2.23 ms, MiniLM cross-encoder 2.21 ms, ModernBERT-base cross-encoder 14.0 ms, MiniLM cross-encoder + hand-built features 2.41 ms
