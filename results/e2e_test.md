# End-to-end evaluation (test split)

50 test questions from 13 templates. Candidates from `claude-haiku-5-5`. The agent's pool has 8 candidates per question: 4 independent samples plus 4 from one "write 4 different queries" call. Agent's reward model: **MiniLM cross-encoder + Claude pairs**. A candidate is correct only if its result matches the reference on all three database copies. Intervals are 95% bootstrap intervals that resample templates.

## 1. Candidates

- Claude's standard answer is correct 90.2% of the time, and its 8 independent samples give 1.12 different answers per question on average.
- In the agent's pool, 88.0% of candidates are correct, with 1.32 different answers per question.
- Status of pool candidates: ok 99.8%, empty 0.2%

## 2. Reward model accuracy: synthetic (good, bad) pairs and Claude's real mistakes

Synthetic: the 66 held-out test questions of the synthetic dataset, every (good, bad) pair (from `results/rm_comparison.json`). Real: (correct, wrong) candidate pairs from the same question's pool; 16 questions had both.

| Reward model | Synthetic pairs (95% CI) | Real pairs | Real pairwise accuracy (95% CI) | Real, difference from agent's model, points (95% CI) |
|---|---|---|---|---|
| sentence embeddings + logistic regression | 89.6% (84.7% to 94.4%) | 78 | 47.4% (36.8% to 58.1%) | -28.2 (-41.7 to -20.0) |
| feature logistic regression + Claude pairs | 97.0% (93.1% to 100.0%) | 78 | 80.8% (62.0% to 90.4%) | +5.1 (-22.9 to +24.1) |
| feature logistic regression | 96.2% (92.9% to 99.0%) | 78 | 52.6% (31.7% to 74.4%) | -23.1 (-54.8 to +9.0) |
| MiniLM cross-encoder + Claude pairs | 93.7% (89.4% to 97.6%) | 78 | 75.6% (61.4% to 92.0%) | agent's model |
| MiniLM cross-encoder, no less-bad pairs | 97.0% (94.1% to 99.3%) | 78 | 60.3% (44.4% to 77.0%) | -15.4 (-29.7 to -4.7) |
| MiniLM cross-encoder | 96.5% (93.2% to 99.1%) | 78 | 64.1% (46.4% to 84.1%) | -11.5 (-27.0 to +1.3) |
| ModernBERT-base cross-encoder | 96.2% (91.9% to 100.0%) | 78 | 53.8% (31.0% to 70.4%) | -21.8 (-51.7 to -1.1) |
| MiniLM cross-encoder + hand-built features | 97.2% (93.8% to 100.0%) | 78 | 61.5% (47.2% to 78.0%) | -14.1 (-32.1 to +2.4) |

## 3. End-to-end QA accuracy

Strategies pick from N candidates drawn from the pool (averaged over 30 random draws).

| Strategy | N=1 | N=2 | N=4 | N=8 | N=8 minus standard answer, points (95% CI) |
|---|---|---|---|---|---|
| Claude's standard answer (no selection) | 90.2% | | | | |
| random candidate from the pool | 87.7% | 87.7% | 87.7% | 87.7% | -2.5 (-6.9 to +1.2) |
| reward model only | 87.7% | 91.4% | 93.2% | 94.0% |  |
| reward model + execution checks (agent default) | 87.7% | 91.4% | 93.2% | 94.0% | +3.8 (-3.1 to +10.7) |
| majority vote on results | 87.7% | 90.4% | 91.8% | 93.2% | +2.9 (-0.1 to +6.7) |
| vote, ties broken by reward model | 87.7% | 91.4% | 93.1% | 94.0% | +3.8 (+0.5 to +7.3) |
| oracle: best candidate in the pool (ceiling) | 87.7% | 93.8% | 95.7% | 96.0% | +5.8 (+0.7 to +12.0) |
| reward model + checks, using sentence embeddings + logistic regression | 87.7% | 89.1% | 90.4% | 92.0% | |
| reward model + checks, using feature logistic regression + Claude pairs | 87.7% | 92.4% | 95.3% | 96.0% | |
| reward model + checks, using feature logistic regression | 87.7% | 88.3% | 87.7% | 80.0% | |
| reward model + checks, using MiniLM cross-encoder, no less-bad pairs | 87.7% | 90.4% | 92.2% | 92.0% | |
| reward model + checks, using MiniLM cross-encoder | 87.7% | 90.6% | 92.5% | 92.0% | |
| reward model + checks, using ModernBERT-base cross-encoder | 87.7% | 89.2% | 89.3% | 88.0% | |
| reward model + checks, using MiniLM cross-encoder + hand-built features | 87.7% | 90.7% | 91.4% | 88.0% | |

Claude as judge (`claude-sonnet-5-5`, sees all 8 candidates and their first result rows): **86.0%**; reward model + checks minus judge: +8.0 (+0.0 to +17.4) points.

Other paired differences at N=8: rm+checks vs vote: +0.8 (-5.9 to +8.1); vote+rm vs vote: +0.8 (+0.0 to +2.5)

## 4. Abstaining (reward model + checks, N=8)

Confidence is the share of runnable candidates that agree with the chosen answer. Below the threshold the agent says 'needs review' instead of answering.

| Threshold | Answered | Accuracy when answered | Wrong answers given |
|---|---|---|---|
| 0.00 | 100.0% | 94.0% | 3 |
| 0.25 | 100.0% | 94.0% | 3 |
| 0.40 | 96.0% | 95.8% | 2 |
| 0.50 | 96.0% | 95.8% | 2 |
| 0.60 | 94.0% | 95.7% | 2 |
| 0.75 | 90.0% | 95.6% | 2 |
| 1.00 | 68.0% | 94.1% | 2 |

## 5. Consistency

Same answer across two independent runs (different samples), and across the two wordings of a question. Two answers count as the same if their rows match the way correctness is judged (column names, column order and row order ignored; extra columns allowed).

| Strategy | Two runs | Two wordings |
|---|---|---|
| Claude's standard answer (no selection) | 94.0% | 88.0% |
| reward model + execution checks (agent default) | 98.0% | 90.0% |
| majority vote on results | 96.0% | 90.0% |
| vote, ties broken by reward model | 100.0% | 90.0% |

## 6. Context ablation: business rules removed from the prompt

| | With rules | Without rules |
|---|---|---|
| Claude's standard answer (no selection) | 90.0% | 87.0% |
| reward model + execution checks (agent default), N=8 | 94.0% | 82.0% |
| majority vote on results, N=8 | 93.2% | 84.2% |
| vote, ties broken by reward model, N=8 | 94.0% | 86.0% |
| oracle: best candidate in the pool (ceiling), N=8 | 96.0% | 96.0% |

Without rules, reward model + checks minus standard answer: -5.0 (-15.1 to +4.2) points; minus vote: -2.2 (-11.8 to +6.7) points.

## 7. Cost and latency

- Claude calls: 1000 (995 live), 1,144,795 input and 239,284 output tokens, **$0.23** at list price.
- Live Claude latency: 1.33 s per call.
- Reward model time per candidate: sentence embeddings + logistic regression 4.62 ms, feature logistic regression + Claude pairs 0.73 ms, feature logistic regression 0.27 ms, MiniLM cross-encoder + Claude pairs 2.31 ms, MiniLM cross-encoder, no less-bad pairs 2.11 ms, MiniLM cross-encoder 2.07 ms, ModernBERT-base cross-encoder 13.48 ms, MiniLM cross-encoder + hand-built features 2.37 ms
