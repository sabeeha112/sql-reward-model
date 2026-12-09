"""Reward-model accuracy on (good, bad) pairs, with bootstrap confidence intervals.

Two metrics:
  pairwise accuracy  share of (good, bad) pairs where the good SQL scores higher
  top-1 accuracy     share of questions where the good SQL beats every bad variant

Ties count as half a win, so a constant scorer gets exactly 50% pairwise.

Uncertainty. Questions from one template differ only in their parameters, so they are
near-duplicates. By default the bootstrap resamples whole TEMPLATES, which gives wider
but honest intervals. Question-level intervals are reported too, for reference.

Paired comparisons. Two scorers are compared on the same questions, and the bootstrap
resamples the per-question DIFFERENCE. Question difficulty cancels out, so a real gap
shows up even when the two overall intervals overlap.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np

from .scorers import Scorer


def score_rows(rows: Sequence[dict], scorer: Scorer) -> list[dict]:
    """One record per question: scores for the good SQL and each bad variant."""
    out = []
    for r in rows:
        scores = scorer.score(r["question"], [r["sql_good"], *r["sql_bad"]])
        out.append({**{k: r[k] for k in ("id", "template_id", "family", "difficulty")},
                    "good": scores[0], "bad": scores[1:], "bad_meta": r["bad_meta"]})
    return out


def _win(a: float, b: float) -> float:
    return 1.0 if a > b else (0.5 if a == b else 0.0)


def _per_question(rec: dict) -> tuple[float, int, float]:
    """(pairwise wins, number of pairs, top-1 credit) for one scored question."""
    wins = [_win(rec["good"], b) for b in rec["bad"]]
    best_bad = max(rec["bad"])
    n_tied = sum(b == rec["good"] for b in rec["bad"])
    top1 = 1.0 if rec["good"] > best_bad else (1 / (1 + n_tied) if rec["good"] == best_bad else 0.0)
    return sum(wins), len(wins), top1


def _bootstrap(num, den, clusters, n_boot: int, seed: int) -> np.ndarray:
    """Bootstrap distribution of sum(num) / sum(den), resampling clusters."""
    keys = sorted(set(clusters))
    pos = {k: i for i, k in enumerate(keys)}
    n_c, d_c = np.zeros(len(keys)), np.zeros(len(keys))
    for v, d, c in zip(num, den, clusters):
        n_c[pos[c]] += v
        d_c[pos[c]] += d
    pick = np.random.default_rng(seed).integers(0, len(keys), size=(n_boot, len(keys)))
    return n_c[pick].sum(axis=1) / d_c[pick].sum(axis=1)


def _ci(stats: np.ndarray) -> list[float]:
    return [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]


def summarize(scored: list[dict], n_boot: int = 4000, seed: int = 0) -> dict:
    per_q = [_per_question(r) for r in scored]
    wins = [w for w, _, _ in per_q]
    pairs = [n for _, n, _ in per_q]
    top1 = [t for _, _, t in per_q]
    templates = [r["template_id"] for r in scored]
    ids = [r["id"] for r in scored]

    groups: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for rec in scored:
        for b, meta in zip(rec["bad"], rec["bad_meta"]):
            w = _win(rec["good"], b)
            groups["category"][meta["category"]].append(w)
            groups["failure_type"][meta["failure_type"]].append(w)
            groups["difficulty"][rec["difficulty"]].append(w)
            groups["family"][rec["family"]].append(w)

    ones = [1] * len(scored)
    return {
        "questions": len(scored),
        "templates": len(set(templates)),
        "pairs": sum(pairs),
        "pairwise_accuracy": round(sum(wins) / sum(pairs), 4),
        "pairwise_ci95": _ci(_bootstrap(wins, pairs, templates, n_boot, seed)),
        "pairwise_ci95_by_question": _ci(_bootstrap(wins, pairs, ids, n_boot, seed)),
        "top1_accuracy": round(sum(top1) / len(top1), 4),
        "top1_ci95": _ci(_bootstrap(top1, ones, templates, n_boot, seed)),
        "top1_ci95_by_question": _ci(_bootstrap(top1, ones, ids, n_boot, seed)),
        "by": {dim: {k: {"accuracy": round(sum(v) / len(v), 4), "pairs": len(v)} for k, v in sorted(d.items())}
               for dim, d in groups.items()},
    }


def paired(scored_a: list[dict], scored_b: list[dict], n_boot: int = 4000, seed: int = 0) -> dict:
    """A minus B on the same questions, with template-level and question-level intervals."""
    b_by_id = {r["id"]: r for r in scored_b}
    assert {r["id"] for r in scored_a} == set(b_by_id), "scorers must be evaluated on the same questions"
    d_wins, pairs, d_top1, templates, ids = [], [], [], [], []
    better = worse = 0
    for ra in scored_a:
        wa, n, ta = _per_question(ra)
        wb, _, tb = _per_question(b_by_id[ra["id"]])
        d_wins.append(wa - wb)
        pairs.append(n)
        d_top1.append(ta - tb)
        templates.append(ra["template_id"])
        ids.append(ra["id"])
        better += wa > wb
        worse += wa < wb

    def block(num, den):
        diff = sum(num) / sum(den)
        by_t = _bootstrap(num, den, templates, n_boot, seed)
        by_q = _bootstrap(num, den, ids, n_boot, seed)
        p = min(1.0, 2 * min(float((by_t <= 0).mean()), float((by_t >= 0).mean())))
        return {"difference": round(diff, 4), "ci95": _ci(by_t), "ci95_by_question": _ci(by_q),
                "p_two_sided": round(p, 4)}

    return {
        "questions": len(scored_a),
        "a_better_on": int(better),
        "b_better_on": int(worse),
        "tied_on": len(scored_a) - int(better) - int(worse),
        "pairwise": block(d_wins, pairs),
        "top1": block(d_top1, [1] * len(scored_a)),
    }


def pairwise_accuracy(scored: list[dict]) -> float:
    per_q = [_per_question(r) for r in scored]
    return sum(w for w, _, _ in per_q) / sum(n for _, n, _ in per_q)


def top1_accuracy(scored: list[dict]) -> float:
    return sum(t for _, _, t in map(_per_question, scored)) / len(scored)


def combine(scored_parts: list[list[dict]], weights: list[float], scales: list[float]) -> list[dict]:
    """Weighted sum of several scorers' already-computed scores, each divided by its scale."""
    out = []
    for recs in zip(*scored_parts):
        good = sum(w * r["good"] / s for r, w, s in zip(recs, weights, scales))
        bad = [sum(w * r["bad"][i] / s for r, w, s in zip(recs, weights, scales)) for i in range(len(recs[0]["bad"]))]
        out.append({**recs[0], "good": good, "bad": bad})
    return out


def score_scale(scored: list[dict]) -> float:
    """Standard deviation of all scores, used to put scorers on one scale before combining."""
    vals = np.array([v for r in scored for v in [r["good"], *r["bad"]]], dtype=float)
    s = float(vals.std())
    return s if s > 0 else 1.0
