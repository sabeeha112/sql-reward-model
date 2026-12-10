"""Bonus evaluations, on the same candidate pools as run_evals.py (so every comparison is paired).

    python run_bonus.py --split val          # choose the perplexity weight on validation
    python run_bonus.py --split test         # report on test once
    python run_bonus.py --split test --from-records   # recompute from saved records: no key, no models

Compared against the agent (reward model + execution checks, 8 candidates):
  safety filter      also avoid candidates with soft safety flags: missing time filter,
                     missing value filter (the question names a value the query never uses)
                     or unbounded read
  perplexity         Qwen2.5-Coder-1.5B mean log-probability of the SQL, alone and added to
                     the reward-model score (weight chosen on validation)
  critique-refine    Claude critiques every candidate against the business rules and its own
                     result rows and fixes it if needed; the reward model then scores the
                     refined candidates
  beam search        keep the 3 best candidates by reward-model score, refine them, rescore,
                     keep the best 3, for 2 rounds

Writes results/bonus_<split>.md and .json, and results/bonus_<split>_records.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from statistics import mean, pstdev

from sqlrm import dataset
from sqlrm.agent import prepare, result_key, select
from sqlrm.compare import gold_results, matches_all
from sqlrm.config import RESULTS_DIR
from sqlrm.db import ensure_dbs
from sqlrm.guardrails import SOFT_FLAGS
from run_evals import paired_diff, pct, pts

WEIGHTS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
CHOICE = RESULTS_DIR / "bonus_choice.json"


def log(s):
    print(s, flush=True)


class C:
    """A labeled candidate, shaped for agent.select()."""

    def __init__(self, sql, d, score):
        self.sql, self.d, self.rm_score = sql, d, score
        self.flags, self.status, self.correct = d["flags"], d["status"], d["correct"]

    runnable = property(lambda self: self.status in ("ok", "empty"))
    passes_checks = property(lambda self: self.status == "ok")


# ------------------------------------------------------------------ collection

def collect(split, width, rounds):
    from sqlrm.perplexity import PerplexityScorer
    from sqlrm.refine import Critic, beam_search
    from sqlrm.scorers import load_scorer

    lines = (RESULTS_DIR / f"e2e_{split}_candidates.jsonl").read_text().splitlines()
    e2e = [json.loads(l) for l in lines[1:]]
    rows = {r["id"]: r for r in dataset.load(split)}
    dbs = ensure_dbs()
    rm, ppl, critic = load_scorer("agent"), PerplexityScorer(), Critic()
    t_ppl, out = [], []

    for i, rec in enumerate(e2e, 1):
        row, q = rows[rec["id"]], rec["question"]
        gold = gold_results(row["sql_good"], dbs)
        info: dict[str, dict] = {}

        def add(sql):
            if sql in info:
                return info[sql]
            c = prepare(q, [sql], None)[0]
            correct = bool(c.runnable and matches_all(c.sql, gold, dbs, row["ordered"]))
            start = time.time()
            lp = ppl.score(q, [sql])[0]
            t_ppl.append(time.time() - start)
            info[sql] = {"status": c.status, "correct": correct, "key": repr(result_key(c.result)),
                         "flags": c.guard.flags, "rm": rm.score(q, [sql])[0], "lp": lp}
            return info[sql]

        def refine(sql):
            r = critic.review(q, sql)
            info[sql].update(critique=r.critique, verdict=r.verdict, refined=r.refined_sql)
            add(r.refined_sql)
            return r.refined_sql

        pool = [d["sql"] for d in rec["run_a"]]
        for sql in pool:
            add(sql)
        for sql in dict.fromkeys(pool):
            refine(sql)
        cands = [C(s, info[s], info[s]["rm"]) for s in pool]
        chosen, trace = beam_search(cands, refine, lambda s: C(s, add(s), info[s]["rm"]), width, rounds)
        out.append({k: rec[k] for k in ("id", "template_id", "family", "question")} | {
            "standard_acc": mean(c["correct"] for c in rec["standard"]),
            "pool": pool, "info": info, "beam_choice": chosen.sql, "beam_rounds": trace.rounds,
            "beam_added": trace.added})
        if i % 10 == 0 or i == len(e2e):
            log(f"  {i}/{len(e2e)} questions")

    live = [u for u in critic.usage if not u.cached]
    meta = {"critic_model": critic.client.model, "critic_calls": len(critic.usage), "critic_calls_live": len(live),
            "critic_cost_usd": round(sum(u.cost_usd for u in critic.usage), 4),
            "critic_seconds_per_call": round(mean(u.seconds for u in live), 2) if live else None,
            "perplexity_model": ppl.name, "perplexity_s_per_candidate": round(mean(t_ppl), 3),
            "beam": {"width": width, "rounds": rounds}}
    return out, meta


# ------------------------------------------------------------------ metrics

def pool_cands(rec, score):
    return [C(s, rec["info"][s], score(rec["info"][s])) for s in rec["pool"]]


def pick(rec, strategy="rm+checks", score=lambda d: d["rm"], refined=False):
    pool = [rec["info"][s].get("refined", s) if refined else s for s in rec["pool"]]
    cands = [C(s, rec["info"][s], score(rec["info"][s])) for s in pool]
    return select(cands, strategy)


def real_pair_acc(records, score):
    wins = n = 0
    for rec in records:
        uniq = {s: rec["info"][s] for s in rec["pool"]}
        good = [d for d in uniq.values() if d["correct"]]
        bad = [d for d in uniq.values() if not d["correct"]]
        for g in good:
            for b in bad:
                a, c = score(g), score(b)
                wins += 1.0 if a > c else (0.5 if a == c else 0.0)
                n += 1
    return (wins / n if n else None), n


def scales(records):
    ds = [rec["info"][s] for rec in records for s in rec["pool"]]
    return pstdev([d["rm"] for d in ds]) or 1.0, pstdev([d["lp"] for d in ds]) or 1.0


def compute(records, meta, choice):
    s_rm, s_lp = choice["scales"]
    w = choice["perplexity_weight"]
    combo = lambda d: d["rm"] / s_rm + w * d["lp"] / s_lp
    acc = lambda picks: [float(p.correct) for p in picks]

    base = acc([pick(r) for r in records])
    rows = {
        "agent: reward model + checks": base,
        "+ safety filter (soft flags)": acc([pick(r, "rm+safety") for r in records]),
        "perplexity alone + checks": acc([pick(r, score=lambda d: d["lp"]) for r in records]),
        f"reward model + perplexity (weight {w:g}) + checks": acc([pick(r, score=combo) for r in records]),
        "critique-then-refine, then reward model + checks": acc([pick(r, refined=True) for r in records]),
        f"beam search (width {meta['beam']['width']}, {meta['beam']['rounds']} rounds)":
            [float(r["info"][r["beam_choice"]]["correct"]) for r in records],
    }
    res = {"meta": meta, "choice": choice, "questions": len(records),
           "templates": len({r["template_id"] for r in records}),
           "standard_answer": round(mean(r["standard_acc"] for r in records), 4),
           "accuracy": {k: round(mean(v), 4) for k, v in rows.items()},
           "minus_agent": {k: paired_diff(records, v, base) for k, v in rows.items() if v is not base}}

    # real (correct, wrong) pairs from the pool
    res["real_pairs"] = {}
    for name, f in [("reward model", lambda d: d["rm"]), ("perplexity", lambda d: d["lp"]),
                    (f"reward model + perplexity (weight {w:g})", combo)]:
        a, n = real_pair_acc(records, f)
        res["real_pairs"][name] = {"accuracy": round(a, 4) if a is not None else None, "pairs": n}

    # safety flags on distinct pool candidates
    flag_counts = Counter()
    for r in records:
        for s in dict.fromkeys(r["pool"]):
            d = r["info"][s]
            flagged = bool(SOFT_FLAGS & set(d["flags"]))
            flag_counts[("flagged" if flagged else "clean", "correct" if d["correct"] else "wrong")] += 1
    res["safety_flags"] = {f"{a} & {b}": v for (a, b), v in sorted(flag_counts.items())}

    # what refinement did to each distinct pool candidate
    outcome = Counter()
    for r in records:
        for s in dict.fromkeys(r["pool"]):
            d = r["info"][s]
            if d.get("verdict") != "FIX" or d["refined"] == s:
                outcome[f"kept ({d.get('verdict', 'n/a')}), {'correct' if d['correct'] else 'wrong'}"] += 1
            else:
                after = r["info"][d["refined"]]["correct"]
                outcome[{(False, True): "fixed: wrong to correct", (True, False): "broken: correct to wrong",
                         (False, False): "changed, still wrong", (True, True): "changed, still correct"}
                        [(d["correct"], after)]] += 1
    res["refine_outcomes"] = dict(sorted(outcome.items()))

    # the critique as a check on the agent's chosen answer
    crit = Counter()
    for r in records:
        chosen = pick(r)
        v = r["info"][chosen.sql].get("verdict", "n/a")
        crit[("correct" if chosen.correct else "wrong", "critic says FIX" if v == "FIX" else "critic says OK")] += 1
    res["critique_on_agent_choice"] = {f"{a} answer, {b}": v for (a, b), v in sorted(crit.items())}
    res["beam_added_per_question"] = round(mean(r["beam_added"] for r in records), 2)
    return res


def choose(records):
    s_rm, s_lp = scales(records)
    best = None
    for w in WEIGHTS:
        a, _ = real_pair_acc(records, lambda d: d["rm"] / s_rm + w * d["lp"] / s_lp)
        log(f"    perplexity weight {w:<4} val real-pair accuracy {a:.3f}")
        if best is None or a > best[1] + 1e-9:
            best = (w, a)
    return {"perplexity_weight": best[0], "scales": [s_rm, s_lp], "chosen_on": "val",
            "rule": "highest real-pair accuracy on validation; ties go to the smaller weight"}


def render(res, split):
    m, n = res["meta"], res["questions"]
    lines = [f"# Bonus evaluations ({split} split)", "",
             f"{n} {split} questions from {res['templates']} templates, on the same 8-candidate pools as "
             f"`results/e2e_{split}.md`. Differences are paired against the agent; 95% intervals resample templates.",
             "", "| Method | Correct | Minus agent, points (95% CI) |", "|---|---|---|",
             f"| Claude's standard answer (no selection) | {pct(res['standard_answer'])} | |"]
    for k, v in res["accuracy"].items():
        lines.append(f"| {k} | {pct(v)} | {pts(res['minus_agent'][k]) if k in res['minus_agent'] else 'agent'} |")
    lines += ["", "## Perplexity as a secondary signal", "",
              f"Scorer: {m['perplexity_model']}, {m['perplexity_s_per_candidate']} s per candidate. "
              f"Weight chosen on validation: {res['choice']['perplexity_weight']:g}.", "",
              "| Score | Accuracy on real (correct, wrong) pairs | Pairs |", "|---|---|---|"]
    for k, v in res["real_pairs"].items():
        lines.append(f"| {k} | {pct(v['accuracy'])} | {v['pairs']} |")
    lines += ["", "## Safety filter", "",
              "Distinct pool candidates by soft safety flag (missing time filter, missing value filter, "
              "unbounded read) and correctness:", "",
              *[f"- {k}: {v}" for k, v in res["safety_flags"].items()],
              "", "## Critique-then-refine", "",
              f"Critic: `{m['critic_model']}`. What refinement did to each distinct pool candidate:", "",
              *[f"- {k}: {v}" for k, v in res["refine_outcomes"].items()],
              "", "The critique as a check on the agent's chosen answer:", "",
              *[f"- {k}: {v}" for k, v in res["critique_on_agent_choice"].items()],
              "", f"Beam search added {res['beam_added_per_question']} refined candidates per question on average.",
              "", "## Cost", "",
              f"- Critic calls: {m['critic_calls']} ({m['critic_calls_live']} live), "
              f"${m['critic_cost_usd']:.2f} at list price"
              + (f", {m['critic_seconds_per_call']} s per live call." if m["critic_seconds_per_call"] else ".")]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--from-records", action="store_true")
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    path = RESULTS_DIR / f"bonus_{args.split}_records.jsonl"
    if args.from_records:
        lines = path.read_text().splitlines()
        meta, records = json.loads(lines[0])["meta"], [json.loads(l) for l in lines[1:]]
    else:
        records, meta = collect(args.split, args.width, args.rounds)
        path.write_text(json.dumps({"meta": meta}) + "\n" + "".join(json.dumps(r) + "\n" for r in records))
    if args.split == "val":
        choice = choose(records)
        CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    else:
        choice = json.loads(CHOICE.read_text())
    res = compute(records, meta, choice)
    (RESULTS_DIR / f"bonus_{args.split}.json").write_text(json.dumps(res, indent=2) + "\n")
    md = render(res, args.split)
    (RESULTS_DIR / f"bonus_{args.split}.md").write_text(md)
    log("\n" + md)


if __name__ == "__main__":
    main()
