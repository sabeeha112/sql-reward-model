"""Agent selection logic, with fixed candidates instead of Claude (no API key needed)."""
from sqlrm.agent import agreement, prepare, select
from sqlrm.db import ensure_dbs
from sqlrm.scorers import FunctionScorer

ensure_dbs()
QUESTION = "How many orders were placed last month?"
GOOD = "SELECT COUNT(*) FROM orders o WHERE o.order_date >= '2025-05-01' AND o.order_date < '2025-06-01'"
GOOD_2 = "SELECT COUNT(o.order_id) FROM orders AS o WHERE o.order_date BETWEEN '2025-05-01' AND '2025-05-31'"
NO_FILTER = "SELECT COUNT(*) FROM orders o"
BROKEN = "SELECT COUNT(*) FROM orderz"
EMPTY = "SELECT COUNT(*) FROM orders o WHERE o.order_date >= '2030-01-01' GROUP BY o.status"
DROP = "DROP TABLE orders"


def scorer(prefs):
    return FunctionScorer("fixed", lambda q, s: prefs.get(s, 0.0))


def test_statuses():
    cands = prepare(QUESTION, [GOOD, BROKEN, EMPTY, DROP, "SELECT * FROM orders"], None)
    assert [c.status for c in cands] == ["ok", "error", "empty", "blocked", "unsafe"]


def test_checks_override_a_wrongly_confident_reward_model():
    cands = prepare(QUESTION, [BROKEN, GOOD, DROP], scorer({BROKEN: 9.0, DROP: 10.0, GOOD: 1.0}))
    assert select(cands, "rm").sql == DROP          # the reward model alone would pick the DROP
    assert select(cands, "rm+checks").sql == GOOD   # the guardrails never let it through


def test_vote_picks_the_answer_most_candidates_agree_on():
    cands = prepare(QUESTION, [NO_FILTER, GOOD, GOOD_2, NO_FILTER, GOOD], scorer({NO_FILTER: 5.0}))
    assert select(cands, "vote").sql in (GOOD, GOOD_2)
    assert select(cands, "rm+checks").sql == NO_FILTER
    assert abs(agreement(select(cands, "vote"), cands) - 0.6) < 1e-9


def test_first_and_random_are_deterministic():
    cands = prepare(QUESTION, [NO_FILTER, GOOD, GOOD_2], None)
    assert select(cands, "first").sql == NO_FILTER
    assert select(cands, "random", seed=3).sql == select(cands, "random", seed=3).sql


def test_judge_reply_parsing():
    from run_evals import parse_pick

    assert parse_pick("3", 8) == 3
    assert parse_pick("Candidates 0, 1, 3, 4, 5 are all correct", 8) == 0
    assert parse_pick("All eight candidates return identical results.", 8) is None
    assert parse_pick("Candidate 12", 8) is None
