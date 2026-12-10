# Bonus evaluations (val split)

38 val questions from 8 templates, on the same 8-candidate pools as `results/e2e_val.md`. Differences are paired against the agent; 95% intervals resample templates.

| Method | Correct | Minus agent, points (95% CI) |
|---|---|---|
| Claude's standard answer (no selection) | 88.5% | |
| agent: reward model + checks | 100.0% | agent |
| + safety filter (soft flags) | 100.0% | +0.0 (+0.0 to +0.0) |
| perplexity alone + checks | 81.6% | -18.4 (-46.0 to +0.0) |
| reward model + perplexity (weight 1) + checks | 100.0% | +0.0 (+0.0 to +0.0) |
| critique-then-refine, then reward model + checks | 100.0% | +0.0 (+0.0 to +0.0) |
| beam search (width 3, 2 rounds) | 100.0% | +0.0 (+0.0 to +0.0) |

## Perplexity as a secondary signal

Scorer: perplexity (Qwen2.5-Coder-1.5B), 0.329 s per candidate. Weight chosen on validation: 1.

| Score | Accuracy on real (correct, wrong) pairs | Pairs |
|---|---|---|
| reward model | 73.0% | 74 |
| perplexity | 47.3% | 74 |
| reward model + perplexity (weight 1) | 79.7% | 74 |

## Safety filter

Distinct pool candidates by soft safety flag (missing time filter, missing value filter, unbounded read) and correctness:

- clean & correct: 164
- clean & wrong: 24

## Critique-then-refine

Critic: `claude-haiku-5-5`. What refinement did to each distinct pool candidate:

- changed, still correct: 6
- changed, still wrong: 5
- fixed: wrong to correct: 12
- kept (OK), correct: 157
- kept (OK), wrong: 7
- kept (UNPARSED), correct: 1

The critique as a check on the agent's chosen answer:

- correct answer, critic says OK: 38

Beam search added 0.16 refined candidates per question on average.

## Cost

- Critic calls: 191 (191 live), $0.04 at list price, 1.12 s per live call.
