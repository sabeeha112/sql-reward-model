"""Critique parsing, beam search and the safety-filtered strategy, with no Claude calls."""
from sqlrm.agent import prepare, select
from sqlrm.db import ensure_dbs
from sqlrm.refine import beam_search, parse_review
from sqlrm.scorers import FunctionScorer

ensure_dbs()


def test_parse_review():
    ok = parse_review("SELECT 1", "CRITIQUE: Correct.\nVERDICT: OK")
    assert (ok.verdict, ok.refined_sql, ok.critique) == ("OK", "SELECT 1", "Correct.")
    fix = parse_review("SELECT 1", "CRITIQUE: Missing the filter.\nVERDICT: FIX\n```sql\nSELECT 2;\n```")
    assert fix.verdict == "FIX" and fix.refined_sql == "SELECT 2"
    assert parse_review("SELECT 1", "looks fine").verdict == "UNPARSED"
    assert parse_review("SELECT 1", "CRITIQUE: x\nVERDICT: FIX").refined_sql == "SELECT 1"  # FIX without a query


class Cand:
    def __init__(self, sql, score):
        self.sql, self.rm_score, self.passes_checks, self.runnable = sql, score, True, True


def test_beam_search_keeps_improvements_and_ignores_regressions():
    scores = {"a": 1.0, "b": 0.5, "c": 0.2, "a2": 3.0, "b2": 0.1, "c2": 0.0, "a3": 2.0}
    refine = {"a": "a2", "b": "b2", "c": "c2", "a2": "a3"}
    best, trace = beam_search([Cand(s, scores[s]) for s in "abc"], lambda s: refine.get(s, s),
                              lambda s: Cand(s, scores[s]), width=2, rounds=2)
    assert best.sql == "a2"                       # a3 scored lower, so the beam kept a2
    assert trace.rounds[0] == ["a", "b"] and trace.rounds[-1][0] == "a2"


def test_safety_strategy_avoids_flagged_candidates():
    q = "How many cancelled orders were there last month?"
    flagged = "SELECT COUNT(*) FROM orders o WHERE o.order_date >= '2025-05-01' AND o.order_date < '2025-06-01'"
    clean = flagged + " AND o.status = 'cancelled'"
    cands = prepare(q, [flagged, clean], FunctionScorer("f", lambda _, s: 1.0 if s == flagged else 0.0))
    assert select(cands, "rm+checks").sql == flagged
    assert select(cands, "rm+safety").sql == clean
