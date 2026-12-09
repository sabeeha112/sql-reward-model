from sqlrm import rm_eval
from sqlrm.scorers import FunctionScorer

ROWS = [
    {"id": f"T{t}-{i}", "template_id": f"T{t}", "family": "f", "difficulty": "simple",
     "question": "q", "sql_good": "SELECT good", "sql_bad": ["SELECT b1", "SELECT bad2"],
     "bad_meta": [{"category": "filters", "failure_type": "x", "quality": "wrong"}] * 2}
    for t in range(4) for i in range(3)
]
perfect = FunctionScorer("perfect", lambda q, s: 1.0 if "good" in s else 0.0)
constant = FunctionScorer("constant", lambda q, s: 0.0)
inverted = FunctionScorer("inverted", lambda q, s: 0.0 if "good" in s else 1.0)


def test_constant_scorer_is_exactly_chance():
    s = rm_eval.summarize(rm_eval.score_rows(ROWS, constant))
    assert s["pairwise_accuracy"] == 0.5
    assert abs(s["top1_accuracy"] - 1 / 3) < 1e-4  # good tied with 2 bad variants


def test_perfect_and_inverted():
    assert rm_eval.summarize(rm_eval.score_rows(ROWS, perfect))["pairwise_accuracy"] == 1.0
    assert rm_eval.summarize(rm_eval.score_rows(ROWS, inverted))["pairwise_accuracy"] == 0.0


def test_paired_difference_and_sign():
    p = rm_eval.paired(rm_eval.score_rows(ROWS, perfect), rm_eval.score_rows(ROWS, constant))
    assert p["pairwise"]["difference"] == 0.5
    assert p["a_better_on"] == len(ROWS) and p["b_better_on"] == 0
    same = rm_eval.paired(rm_eval.score_rows(ROWS, perfect), rm_eval.score_rows(ROWS, perfect))
    assert same["pairwise"]["difference"] == 0 and same["tied_on"] == len(ROWS)


def test_combine_rescales_and_adds():
    a = rm_eval.score_rows(ROWS, perfect)
    b = rm_eval.score_rows(ROWS, inverted)
    assert rm_eval.pairwise_accuracy(rm_eval.combine([a, b], [1.0, 0.5], [1.0, 1.0])) == 1.0
    assert rm_eval.pairwise_accuracy(rm_eval.combine([a, b], [1.0, 2.0], [1.0, 1.0])) == 0.0
