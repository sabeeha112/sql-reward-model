# Bonus evaluations (test split)

50 test questions from 13 templates, on the same 8-candidate pools as `results/e2e_test.md`. Differences are paired against the agent; 95% intervals resample templates.

| Method | Correct | Minus agent, points (95% CI) |
|---|---|---|
| Claude's standard answer (no selection) | 90.2% | |
| agent: reward model + checks | 94.0% | agent |
| + safety filter (soft flags) | 94.0% | +0.0 (+0.0 to +0.0) |
| perplexity alone + checks | 94.0% | +0.0 (-5.8 to +6.0) |
| reward model + perplexity (weight 1) + checks | 94.0% | +0.0 (+0.0 to +0.0) |
| critique-then-refine, then reward model + checks | 94.0% | +0.0 (+0.0 to +0.0) |
| beam search (width 3, 2 rounds) | 94.0% | +0.0 (+0.0 to +0.0) |

## Perplexity as a secondary signal

Scorer: perplexity (Qwen2.5-Coder-1.5B), 0.313 s per candidate. Weight chosen on validation: 1.

| Score | Accuracy on real (correct, wrong) pairs | Pairs |
|---|---|---|
| reward model | 75.6% | 78 |
| perplexity | 70.5% | 78 |
| reward model + perplexity (weight 1) | 80.8% | 78 |

## Safety filter

Distinct pool candidates by soft safety flag (missing time filter, missing value filter, unbounded read) and correctness:

- clean & correct: 204
- clean & wrong: 33

## Critique-then-refine

Critic: `claude-haiku-5-5`. What refinement did to each distinct pool candidate:

- broken: correct to wrong: 3
- changed, still correct: 1
- changed, still wrong: 1
- fixed: wrong to correct: 14
- kept (OK), correct: 200
- kept (OK), wrong: 18

The critique as a check on the agent's chosen answer:

- correct answer, critic says OK: 47
- wrong answer, critic says OK: 3

Beam search added 0.06 refined candidates per question on average.

## Cost

- Critic calls: 238 (238 live), $0.05 at list price, 1.03 s per live call.
