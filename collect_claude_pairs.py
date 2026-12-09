"""The RLHF loop's data step: label Claude's own candidates on TRAINING questions by running them.

    python collect_claude_pairs.py        # writes data/claude_train_pairs.jsonl

For each training question, Claude writes the agent's pool twice: once with the business
rules in the prompt and once without. The rule-free pool supplies realistic definition
errors, such as counting cancelled orders as revenue. Every candidate is executed and
labeled correct or wrong against the reference answer on all three database copies.

Output rows have the same format as data/dataset.jsonl:
- sql_good: the reference query plus up to 2 distinct correct Claude queries, each in its own row
- sql_bad: the distinct wrong Claude queries
Questions where every candidate was correct give no pairs and are skipped.
Only training questions are used, so validation and test stay untouched.
"""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from sqlrm import dataset
from sqlrm.agent import ClaudeGenerator, DiverseGenerator, prepare
from sqlrm.compare import gold_results, matches_all
from sqlrm.config import DATA_DIR
from sqlrm.db import ensure_dbs
from sqlrm.guardrails import canonicalize

OUT = DATA_DIR / "claude_train_pairs.jsonl"
MAX_EXTRA_GOOD = 2
QUALITY = {"ok": "wrong", "empty": "wrong", "error": "error", "timeout": "unsafe", "blocked": "error", "unsafe": "unsafe"}


def main() -> None:
    dbs = ensure_dbs()
    rows = dataset.load("train")
    gens = [(ClaudeGenerator(include_rules=True), DiverseGenerator(include_rules=True)),
            (ClaudeGenerator(include_rules=False), DiverseGenerator(include_rules=False))]

    def pool(row):
        sqls = []
        for std, div in gens:
            sqls += std.candidates(row["question"], 4) + div.candidates(row["question"], 4)
        return row, sqls

    with ThreadPoolExecutor(6) as ex:
        pools = list(ex.map(pool, rows))

    out, stats = [], Counter()
    for row, sqls in pools:
        gold = gold_results(row["sql_good"], dbs)
        good, bad = {}, {}
        for c in prepare(row["question"], sqls, None):
            sql = canonicalize(c.sql)
            stats["candidates"] += 1
            if c.runnable and matches_all(c.sql, gold, dbs, row["ordered"]):
                good.setdefault(sql, c)
                stats["correct"] += 1
            else:
                bad.setdefault(sql, c)
                stats[f"wrong_{c.status}"] += 1
        if not bad:
            stats["questions_all_correct"] += 1
            continue
        stats["questions_with_pairs"] += 1
        goods = [row["sql_good"]] + [s for s in good if s != row["sql_good"]][:MAX_EXTRA_GOOD]
        for j, g in enumerate(goods):
            out.append({**{k: row[k] for k in ("template_id", "family", "split", "difficulty", "ordered", "question")},
                        "id": f"{row['id']}-claude{j}", "source": "claude", "sql_good": g, "sql_bad": list(bad),
                        "bad_meta": [{"failure_type": f"claude_{c.status}", "category": "claude",
                                      "quality": QUALITY[c.status]} for c in bad.values()]})
    OUT.write_text("".join(json.dumps(r) + "\n" for r in out))
    usage = [u for std, div in gens for u in std.usage + div.usage]
    print(f"{len(rows)} training questions, {stats['candidates']} candidates, {stats['correct']} correct.")
    print(f"Questions with at least one wrong candidate: {stats['questions_with_pairs']}; "
          f"all correct: {stats['questions_all_correct']}.")
    print("Wrong candidates by status:", {k[6:]: v for k, v in stats.items() if k.startswith("wrong_")})
    print(f"Wrote {len(out)} groups, {sum(len(r['sql_bad']) for r in out)} pairs, to {OUT.name}. "
          f"Claude cost: ${sum(u.cost_usd for u in usage if not u.cached):.3f}")


if __name__ == "__main__":
    main()
