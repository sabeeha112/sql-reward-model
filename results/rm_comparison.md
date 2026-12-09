# Reward model comparison (synthetic test set)

Test set: 66 questions from 13 templates never seen in training, 396 (good, bad) pairs. Intervals are 95% bootstrap intervals that resample whole templates.

Selected on validation: **feature logistic regression**

| Approach | Val pairwise | Test pairwise (95% CI) | Test top-1 (95% CI) |
|---|---|---|---|
| prefer shorter SQL | 45.7 | 42.3 (36.9 to 47.6) | 0.0 (0.0 to 0.0) |
| random (ties) | 50.0 | 50.0 (50.0 to 50.0) | 14.3 (14.3 to 14.3) |
| prefer longer SQL | 54.3 | 57.7 (52.4 to 63.1) | 1.5 (0.0 to 4.7) |
| keyword rules (SELECT *, CROSS JOIN) | 58.5 | 58.3 (58.3 to 58.3) | 16.7 (16.7 to 16.7) |
| guardrail flags | 61.2 | 61.7 (60.2 to 63.4) | 18.0 (17.4 to 18.7) |
| sentence embeddings + logistic regression | 90.6 | 89.4 (84.6 to 94.0) | 45.5 (25.4 to 65.7) |
| MiniLM cross-encoder, no less-bad pairs | 94.6 | 95.5 (91.1 to 99.0) | 74.2 (50.0 to 94.2) |
| MiniLM cross-encoder | 94.6 | 95.7 (91.7 to 99.0) | 74.2 (50.0 to 94.2) |
| feature logistic regression **(selected)** | 97.8 | 96.2 (92.9 to 99.0) | 77.3 (57.4 to 94.0) |
| ModernBERT-base cross-encoder | 93.7 | 96.2 (92.2 to 99.5) | 77.3 (53.5 to 97.0) |
| MiniLM cross-encoder + hand-built features | 96.0 | 97.2 (93.8 to 100.0) | 83.3 (62.7 to 100.0) |

## Paired comparison: feature logistic regression minus each other approach

Same test questions for both. A positive difference means the selected approach is better.

| Other approach | Pairwise diff, points (95% CI) | Top-1 diff, points (95% CI) | Questions better / worse / tied |
|---|---|---|---|
| MiniLM cross-encoder + hand-built features | -1.0 (-2.5 to +0.0) | -6.1 (-14.7 to +0.0) | 0 / 4 / 62 |
| ModernBERT-base cross-encoder | +0.0 (-2.9 to +3.9) | +0.0 (-17.1 to +23.2) | 6 / 6 / 54 |
| MiniLM cross-encoder | +0.5 (-2.1 to +4.2) | +3.0 (-12.7 to +25.4) | 6 / 4 / 56 |
| MiniLM cross-encoder, no less-bad pairs | +0.8 (-2.0 to +4.5) | +3.0 (-12.7 to +25.4) | 7 / 4 / 55 |
| sentence embeddings + logistic regression | +6.8 (+2.6 to +11.3) | +31.8 (+11.1 to +52.7) | 28 / 4 / 34 |
| guardrail flags | +34.5 (+30.1 to +38.3) | +59.2 (+39.1 to +76.3) | 66 / 0 / 0 |
| keyword rules (SELECT *, CROSS JOIN) | +37.9 (+34.6 to +40.7) | +60.6 (+40.7 to +77.4) | 66 / 0 / 0 |
| prefer longer SQL | +38.5 (+33.2 to +44.0) | +75.8 (+56.7 to +91.5) | 65 / 0 / 1 |
| random (ties) | +46.2 (+42.9 to +49.0) | +63.0 (+43.1 to +79.7) | 66 / 0 / 0 |
| prefer shorter SQL | +53.9 (+46.9 to +60.7) | +77.3 (+57.4 to +94.0) | 66 / 0 / 0 |

## Test pairwise accuracy by failure category

| Approach | aggregation | filters | joins | ordering | unsafe |
|---|---|---|---|---|---|
| prefer longer SQL | 76.3 | 48.0 | 25.0 | 100.0 | 100.0 |
| keyword rules (SELECT *, CROSS JOIN) | 50.0 | 50.0 | 50.0 | 50.0 | 100.0 |
| sentence embeddings + logistic regression | 82.0 | 83.8 | 96.7 | 100.0 | 100.0 |
| feature logistic regression | 91.0 | 94.8 | 100.0 | 100.0 | 100.0 |
| MiniLM cross-encoder, no less-bad pairs | 83.3 | 97.4 | 100.0 | 100.0 | 98.5 |
| MiniLM cross-encoder | 83.3 | 97.4 | 100.0 | 100.0 | 100.0 |
| ModernBERT-base cross-encoder | 83.3 | 98.7 | 100.0 | 100.0 | 100.0 |
| MiniLM cross-encoder + hand-built features | 91.0 | 97.4 | 100.0 | 100.0 | 100.0 |

## Largest hand-built feature weights

`cartesian_join` -1.46, `select_star` -1.06, `join_key_mismatch` -0.72, `group_cue_missing` -0.52, `unrequested_literal` -0.44, `has_group` +0.42, `revenue_expr` +0.41, `unused_join` -0.41, `n_joins` -0.40, `revenue_q_no_revenue_expr` -0.37, `date_lt` +0.36, `date_gte` +0.35
