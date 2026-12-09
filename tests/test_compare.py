from sqlrm.compare import results_match
from sqlrm.db import ExecResult


def r(columns, rows):
    return ExecResult(True, columns, rows)


GOLD = r(["category", "revenue"], [("Books", 100.0), ("Toys", 50.5)])


def test_row_order_ignored_when_unordered():
    assert results_match(GOLD, r(["c", "rev"], [("Toys", 50.5), ("Books", 100.0)]), ordered=False)


def test_row_order_matters_when_ordered():
    assert not results_match(GOLD, r(["c", "rev"], [("Toys", 50.5), ("Books", 100.0)]), ordered=True)


def test_column_order_and_names_ignored():
    assert results_match(GOLD, r(["rev", "cat"], [(100.0, "Books"), (50.5, "Toys")]), ordered=True)


def test_int_equals_float_and_float_noise_absorbed():
    assert results_match(r(["n"], [(5,)]), r(["n"], [(5.0,)]), ordered=False)
    assert results_match(r(["x"], [(0.1 + 0.2,)]), r(["x"], [(0.3,)]), ordered=False)
    assert not results_match(r(["x"], [(8.27,)]), r(["x"], [(8.0,)]), ordered=False)


def test_extra_columns_allowed_only_in_lenient_mode():
    pred = r(["id", "c", "rev"], [(1, "Books", 100.0), (2, "Toys", 50.5)])
    assert results_match(GOLD, pred, ordered=False, lenient=True)
    assert not results_match(GOLD, pred, ordered=False, lenient=False)


def test_missing_column_fails():
    assert not results_match(GOLD, r(["c"], [("Books",), ("Toys",)]), ordered=False)


def test_duplicate_rows_matter():
    gold = r(["name"], [("Ana",), ("Ben",)])
    assert not results_match(gold, r(["name"], [("Ana",), ("Ana",), ("Ben",)]), ordered=False)


def test_failed_or_truncated_prediction_never_matches():
    assert not results_match(GOLD, ExecResult(False, error="boom"), ordered=False)
    truncated = r(["c", "rev"], [("Books", 100.0), ("Toys", 50.5)])
    truncated.truncated = True
    assert not results_match(GOLD, truncated, ordered=False)
