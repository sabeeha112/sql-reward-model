"""Decide whether a predicted query returns the same answer as the reference query.

Rules:
- Numbers are compared after rounding to 2 decimals, and ints equal floats (5 == 5.0).
  The LLM prompt asks for unrounded numbers, so rounding only absorbs float noise.
- Column names and column order are ignored.
- Row order matters only when the question implies one (top-k, monthly series).
- Lenient mode (the default) accepts extra columns, e.g. a customer_id next to the
  requested name, as long as the requested columns are all present with the same rows.
  Strict mode requires exactly the requested columns.
- A query is correct under test-suite accuracy only if it matches on every database copy.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Sequence

from .db import ExecResult, execute


def _norm(v):
    if v is None:
        return None
    if isinstance(v, bool):
        v = int(v)
    if isinstance(v, (int, float)):
        return round(float(v), 2) + 0.0  # + 0.0 turns -0.0 into 0.0
    if isinstance(v, bytes):
        return v.hex()
    return str(v)


def _column_assignments(gold_cols: list[list], pred_cols: list[list]):
    """Yield injective maps gold column -> pred column whose value multisets agree."""
    g_counts = [Counter(c) for c in gold_cols]
    p_counts = [Counter(c) for c in pred_cols]
    options = [[i for i, pc in enumerate(p_counts) if pc == gc] for gc in g_counts]
    if any(not o for o in options):
        return

    def backtrack(j: int, used: tuple[int, ...]):
        if j == len(options):
            yield used
            return
        for i in options[j]:
            if i not in used:
                yield from backtrack(j + 1, used + (i,))

    yield from backtrack(0, ())


def results_match(gold: ExecResult, pred: ExecResult, ordered: bool, lenient: bool = True) -> bool:
    if not (gold.ok and pred.ok) or pred.truncated:
        return False
    g_rows = [tuple(_norm(v) for v in r) for r in gold.rows]
    p_rows = [tuple(_norm(v) for v in r) for r in pred.rows]
    n_g, n_p = len(gold.columns), len(pred.columns)
    if len(g_rows) != len(p_rows) or n_p < n_g or (not lenient and n_p != n_g):
        return False
    if not g_rows:
        return True
    g_cols = [[r[j] for r in g_rows] for j in range(n_g)]
    p_cols = [[r[i] for r in p_rows] for i in range(n_p)]
    target = g_rows if ordered else Counter(g_rows)
    for mapping in _column_assignments(g_cols, p_cols):
        projected = [tuple(r[i] for i in mapping) for r in p_rows]
        if (projected == target) if ordered else (Counter(projected) == target):
            return True
    return False


def gold_results(gold_sql: str, dbs: Sequence[Path]) -> list[ExecResult]:
    return [execute(db, gold_sql) for db in dbs]


def matches_all(pred_sql: str, gold: Sequence[ExecResult], dbs: Sequence[Path],
                ordered: bool, lenient: bool = True) -> bool:
    """Test-suite accuracy: the prediction must match the reference on every database copy."""
    for db, g in zip(dbs, gold):
        if not results_match(g, execute(db, pred_sql), ordered, lenient):
            return False
    return True
