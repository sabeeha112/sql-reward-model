"""Build the synthetic preference dataset.

For every template instance:
1. Run the correct query on all three database copies. An error means a template bug,
   so the build stops. An empty answer drops the instance, since too many wrong queries
   also return nothing.
2. Generate every rule-based broken variant (see mutations.py).
3. Label each variant by what actually happens:
     unsafe  flagged by the guardrails (SELECT *, cartesian join) or timed out
     error   fails to execute
     wrong   runs, but gives a different answer on at least one database copy
   Variants that give the right answer on all three copies are dropped and counted.
4. Keep up to MAX_BAD_PER_EXAMPLE variants, rotating across failure categories and
   alternating between variants longer and shorter than the correct query, so that
   length alone can't separate good from bad.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

import sqlglot
from sqlglot import exp

from .compare import results_match
from .config import DATASET_PATH, DATASET_STATS_PATH, MAX_BAD_PER_EXAMPLE, MAX_PER_CATEGORY
from .db import ExecResult, ensure_dbs, execute
from .guardrails import canonicalize, inspect
from .mutations import Variant, generate_variants
from .templates import TEMPLATES, Template

SPLIT_SEED = 13
TEST_SHARE = 0.25
VAL_SHARE = 0.12

# Used to build extra "less bad vs. more bad" pairs: a wrong-but-safe query beats one
# that errors, and both beat an unsafe one, which could hurt a production database.
QUALITY_RANK = {"correct": 3, "wrong": 2, "error": 1, "unsafe": 0}


def assign_splits(templates: list[Template]) -> dict[str, str]:
    """Split by template, stratified by family, so every family appears in test."""
    by_family: dict[str, list[str]] = defaultdict(list)
    for t in templates:
        by_family[t.family].append(t.id)
    rng = random.Random(SPLIT_SEED)
    split = {}
    for _, ids in sorted(by_family.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * TEST_SHARE))
        n_val = max(1, round(len(ids) * VAL_SHARE)) if len(ids) >= 4 else 0
        for i, tid in enumerate(ids):
            split[tid] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    return split


def difficulty(sql: str) -> str:
    tree = sqlglot.parse_one(sql, read="sqlite")
    n_joins = sum(len(s.args.get("joins") or []) for s in tree.find_all(exp.Select))
    nested = len(list(tree.find_all(exp.Select))) > 1
    special = nested or tree.find(exp.Window) is not None or any(
        j.args.get("side") == "LEFT" for j in tree.find_all(exp.Join))
    score = n_joins + 2 * special + (tree.find(exp.Having) is not None)
    return "simple" if score <= 1 else ("moderate" if score <= 3 else "challenging")


def _differs(sql: str, first: ExecResult, gold: list[ExecResult], dbs, ordered: bool) -> bool:
    if not results_match(gold[0], first, ordered):
        return True
    for db, g in zip(dbs[1:], gold[1:]):
        r = execute(db, sql)
        if not r.ok or not results_match(g, r, ordered):
            return True
    return False


def label_variant(v: Variant, gold: list[ExecResult], dbs, ordered: bool) -> str | None:
    """'unsafe', 'error' or 'wrong'; None if the variant turns out to be correct."""
    report = inspect(v.sql)
    if not report.allowed:
        return "error"
    if report.unsafe:
        return "unsafe"  # never executed: static analysis is enough
    first = execute(dbs[0], v.sql)
    if not first.ok:
        return "unsafe" if first.timed_out else "error"
    return "wrong" if _differs(v.sql, first, gold, dbs, ordered) else None


def _select(kept: list[tuple[Variant, str]], gold_len: int, rng: random.Random) -> list[tuple[Variant, str]]:
    by_cat: dict[str, list[tuple[Variant, str]]] = defaultdict(list)
    for item in kept:
        by_cat[item[0].category].append(item)
    for cat, items in by_cat.items():
        rng.shuffle(items)
        del items[MAX_PER_CATEGORY.get(cat, len(items)):]
    cats = sorted(by_cat)
    rng.shuffle(cats)
    chosen: list[tuple[Variant, str]] = []
    want_longer = rng.random() < 0.5
    while len(chosen) < MAX_BAD_PER_EXAMPLE and any(by_cat[c] for c in cats):
        for c in cats:
            if not by_cat[c] or len(chosen) >= MAX_BAD_PER_EXAMPLE:
                continue
            items = by_cat[c]
            pick = next((i for i, (v, _) in enumerate(items) if (len(v.sql) > gold_len) == want_longer), 0)
            chosen.append(items.pop(pick))
            want_longer = not want_longer
    return chosen


def build(verbose: bool = True) -> tuple[list[dict], dict]:
    dbs = ensure_dbs()
    split_of = assign_splits(TEMPLATES)
    rows: list[dict] = []
    dropped_equivalent: Counter = Counter()
    candidates_by_type: Counter = Counter()
    skipped_empty: list[str] = []

    for template in TEMPLATES:
        for inst in template.instances():
            gold_sql = canonicalize(inst["sql_good"])
            gold = [execute(db, gold_sql) for db in dbs]
            failed = [g.error for g in gold if not g.ok]
            if failed:
                raise ValueError(f"{inst['id']}: correct query failed: {failed[0]}\n{gold_sql}")
            if not all(g.non_empty for g in gold):
                skipped_empty.append(inst["id"])
                continue

            kept = []
            for v in generate_variants(gold_sql):
                candidates_by_type[v.failure_type] += 1
                quality = label_variant(v, gold, dbs, inst["ordered"])
                if quality is None:
                    dropped_equivalent[v.failure_type] += 1
                else:
                    kept.append((v, quality))

            rng = random.Random(inst["id"])
            chosen = _select(kept, len(gold_sql), rng)
            if not chosen:
                skipped_empty.append(inst["id"])
                continue
            rows.append({
                "id": inst["id"],
                "template_id": inst["template_id"],
                "family": inst["family"],
                "split": split_of[inst["template_id"]],
                "difficulty": difficulty(gold_sql),
                "ordered": inst["ordered"],
                "question": inst["question"],
                "sql_good": gold_sql,
                "sql_bad": [v.sql for v, _ in chosen],
                "bad_meta": [{"failure_type": v.failure_type, "category": v.category, "quality": q}
                             for v, q in chosen],
            })
        if verbose:
            print(f"  {template.id} ({template.family}): {sum(r['template_id'] == template.id for r in rows)} examples")

    stats = summarize(rows, dropped_equivalent, candidates_by_type, skipped_empty)
    return rows, stats


def summarize(rows, dropped_equivalent, candidates_by_type, skipped_empty) -> dict:
    metas = [m for r in rows for m in r["bad_meta"]]
    longer = shorter = 0
    for r in rows:
        for bad in r["sql_bad"]:
            if len(bad) > len(r["sql_good"]):
                longer += 1
            elif len(bad) < len(r["sql_good"]):
                shorter += 1
    n_bad = len(metas)
    return {
        "examples": len(rows),
        "templates": len({r["template_id"] for r in rows}),
        "examples_by_split": dict(Counter(r["split"] for r in rows)),
        "templates_by_split": dict(Counter(split for _, split in {(r["template_id"], r["split"]) for r in rows})),
        "examples_by_family": dict(Counter(r["family"] for r in rows)),
        "examples_by_difficulty": dict(Counter(r["difficulty"] for r in rows)),
        "bad_variants": n_bad,
        "good_vs_bad_pairs": n_bad,
        "bad_by_category": dict(Counter(m["category"] for m in metas)),
        "bad_by_failure_type": dict(Counter(m["failure_type"] for m in metas)),
        "bad_by_quality": dict(Counter(m["quality"] for m in metas)),
        "share_bad_longer_than_good": round(longer / n_bad, 3) if n_bad else 0,
        "share_bad_shorter_than_good": round(shorter / n_bad, 3) if n_bad else 0,
        "mutations_generated_by_type": dict(candidates_by_type),
        "mutations_dropped_as_still_correct": dict(dropped_equivalent),
        "instances_skipped": skipped_empty,
    }


def save(rows: list[dict], stats: dict) -> None:
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    DATASET_STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n")


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET_PATH.read_text().splitlines() if line.strip()]
    return [r for r in rows if split is None or r["split"] == split]
