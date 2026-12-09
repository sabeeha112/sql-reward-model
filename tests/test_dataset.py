"""Checks on the committed dataset: size, split hygiene, shortcut leaks, and labels."""
import random
import re
from collections import Counter

import pytest

from sqlrm import dataset
from sqlrm.compare import results_match
from sqlrm.db import ensure_dbs, execute

ROWS = dataset.load()


def test_size_and_format():
    assert len(ROWS) >= 200
    for r in ROWS:
        assert {"question", "sql_good", "sql_bad"} <= r.keys()
        assert len(r["sql_bad"]) == len(r["bad_meta"]) >= 1
    assert len(dataset.load("test")) >= 50


def test_split_by_template_with_no_overlap():
    splits_per_template = {}
    for r in ROWS:
        splits_per_template.setdefault(r["template_id"], set()).add(r["split"])
    assert all(len(s) == 1 for s in splits_per_template.values())
    test_families = {r["family"] for r in ROWS if r["split"] == "test"}
    assert test_families == {r["family"] for r in ROWS}


def test_no_token_only_in_broken_queries_except_cross_join():
    """A token that appears only in broken SQL would let the model cheat."""
    tok = lambda s: set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*|\S", s))
    good, bad = Counter(), Counter()
    for r in ROWS:
        good.update(tok(r["sql_good"]))
        for b in r["sql_bad"]:
            bad.update(tok(b))
    assert {t for t in bad if good[t] == 0} <= {"CROSS"}


def test_length_is_not_a_giveaway():
    longer = sum(len(b) > len(r["sql_good"]) for r in ROWS for b in r["sql_bad"])
    total = sum(len(r["sql_bad"]) for r in ROWS)
    assert 0.3 < longer / total < 0.7


@pytest.mark.parametrize("row", random.Random(0).sample(ROWS, 25), ids=lambda r: r["id"])
def test_wrong_variants_really_give_wrong_answers(row):
    dbs = ensure_dbs()
    gold = [execute(db, row["sql_good"]) for db in dbs]
    assert all(g.ok and g.non_empty for g in gold)
    for sql, meta in zip(row["sql_bad"], row["bad_meta"]):
        if meta["quality"] != "wrong":
            continue
        results = [execute(db, sql) for db in dbs]
        assert any(not res.ok or not results_match(g, res, row["ordered"]) for g, res in zip(gold, results)), sql
