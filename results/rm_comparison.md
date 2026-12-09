# Reward model comparison (synthetic test set)

Test set: 66 questions from 13 templates never seen in training, 396 (good, bad) pairs. Intervals are 95% bootstrap intervals that resample whole templates.

Selected on validation: **feature logistic regression**

| Approach | Val pairwise | Test pairwise (95% CI) | Test top-1 (95% CI) |
|---|---|---|---|
| prefer shorter SQL | 45.7 | 42.3 (36.9 to 47.6) | 0.0 (0.0 to 0.0) |
| random (ties) | 50.0 | 50.0 (50.0 to 50.0) | 14.3 (14.3 to 14.3) |
| prefer longer SQL | 54.3 | 57.7 (52.4 to 63.1) | 1.5 (0.0 to 4.7) |
| keyword rules (SELECT *, CROSS JOIN) | 58.5 | 58.3 (58.3 to 58.3) | 16.7 (16.7 to 16.7) |
| guardrail flags | 60.8 | 61.4 (60.0 to 63.0) | 17.9 (17.3 to 18.5) |
| sentence embeddings + logistic regression | 91.0 | 89.6 (84.7 to 94.4) | 47.0 (26.2 to 68.7) |
| MiniLM cross-encoder + Claude pairs | 95.5 | 93.7 (89.4 to 97.6) | 65.1 (42.2 to 86.6) |
| feature logistic regression **(selected)** | 97.8 | 96.2 (92.9 to 99.0) | 77.3 (57.4 to 94.0) |
| ModernBERT-base cross-encoder | 93.3 | 96.2 (91.9 to 100.0) | 80.3 (56.7 to 100.0) |
| MiniLM cross-encoder | 96.4 | 96.5 (93.2 to 99.1) | 80.3 (60.6 to 95.7) |
| feature logistic regression + Claude pairs | 95.5 | 97.0 (93.1 to 100.0) | 84.9 (65.6 to 100.0) |
| MiniLM cross-encoder, no less-bad pairs | 95.5 | 97.0 (94.1 to 99.3) | 83.3 (66.1 to 97.0) |
| MiniLM cross-encoder + hand-built features | 97.8 | 97.2 (93.8 to 100.0) | 83.3 (62.7 to 100.0) |

## Paired comparison: feature logistic regression minus each other approach

Same test questions for both. A positive difference means the selected approach is better.

| Other approach | Pairwise diff, points (95% CI) | Top-1 diff, points (95% CI) | Questions better / worse / tied |
|---|---|---|---|
| MiniLM cross-encoder + hand-built features | -1.0 (-2.5 to +0.0) | -6.1 (-14.7 to +0.0) | 0 / 4 / 62 |
| feature logistic regression + Claude pairs | -0.8 (-2.4 to +1.1) | -7.6 (-15.9 to +0.0) | 3 / 6 / 57 |
| MiniLM cross-encoder, no less-bad pairs | -0.8 (-3.6 to +1.8) | -6.1 (-22.7 to +8.7) | 4 / 8 / 54 |
| MiniLM cross-encoder | -0.2 (-2.1 to +1.5) | -3.0 (-12.9 to +5.1) | 2 / 4 / 60 |
| ModernBERT-base cross-encoder | +0.0 (-3.6 to +4.3) | -3.0 (-23.9 to +21.5) | 8 / 8 / 50 |
| MiniLM cross-encoder + Claude pairs | +2.5 (-2.3 to +7.4) | +12.1 (-15.2 to +40.0) | 17 / 8 / 41 |
| sentence embeddings + logistic regression | +6.6 (+2.2 to +11.1) | +30.3 (+9.2 to +51.4) | 27 / 4 / 35 |
| guardrail flags | +34.8 (+30.9 to +38.4) | +59.4 (+39.4 to +76.3) | 66 / 0 / 0 |
| keyword rules (SELECT *, CROSS JOIN) | +37.9 (+34.6 to +40.7) | +60.6 (+40.7 to +77.4) | 66 / 0 / 0 |
| prefer longer SQL | +38.5 (+33.2 to +44.0) | +75.8 (+56.7 to +91.5) | 65 / 0 / 1 |
| random (ties) | +46.2 (+42.9 to +49.0) | +63.0 (+43.1 to +79.7) | 66 / 0 / 0 |
| prefer shorter SQL | +53.9 (+46.9 to +60.7) | +77.3 (+57.4 to +94.0) | 66 / 0 / 0 |

## Test pairwise accuracy by failure category

| Approach | aggregation | filters | joins | ordering | unsafe |
|---|---|---|---|---|---|
| prefer longer SQL | 76.3 | 48.0 | 25.0 | 100.0 | 100.0 |
| keyword rules (SELECT *, CROSS JOIN) | 50.0 | 50.0 | 50.0 | 50.0 | 100.0 |
| sentence embeddings + logistic regression | 83.3 | 83.8 | 96.7 | 100.0 | 100.0 |
| feature logistic regression + Claude pairs | 91.0 | 98.7 | 100.0 | 100.0 | 95.5 |
| feature logistic regression | 91.0 | 94.8 | 100.0 | 100.0 | 100.0 |
| MiniLM cross-encoder + Claude pairs | 71.8 | 100.0 | 96.7 | 100.0 | 100.0 |
| MiniLM cross-encoder, no less-bad pairs | 85.9 | 99.4 | 100.0 | 100.0 | 100.0 |
| MiniLM cross-encoder | 89.7 | 96.8 | 98.9 | 100.0 | 100.0 |
| ModernBERT-base cross-encoder | 83.3 | 98.7 | 100.0 | 100.0 | 100.0 |
| MiniLM cross-encoder + hand-built features | 91.0 | 97.4 | 100.0 | 100.0 | 100.0 |

## Largest hand-built feature weights

`cartesian_join` -1.45, `select_star` -1.06, `join_key_mismatch` -0.71, `group_cue_missing` -0.52, `unrequested_literal` -0.43, `has_group` +0.42, `revenue_expr` +0.41, `unused_join` -0.41, `n_joins` -0.40, `revenue_q_no_revenue_expr` -0.37, `date_lt` +0.36, `date_gte` +0.35
