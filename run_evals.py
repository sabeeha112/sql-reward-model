"""End-to-end evaluation of the RM-powered SQL agent on held-out test questions.

    python run_evals.py --n 50                    # uses cached Claude replies; calls Claude only on a miss
    SQLRM_LLM_MODE=replay python run_evals.py     # never calls Claude (needs the committed cache)
    python run_evals.py --from-records            # recompute every number from results/e2e_candidates.jsonl,
                                                  # with no Claude key and no trained models

Reports (results/e2e_eval.md):
  1. Execution stats for Claude's candidates: runs, errors, unsafe, empty, correct
  2. Reward-model accuracy on Claude's real mistakes: (correct, wrong) pairs from the same question
  3. End-to-end QA accuracy per selection strategy at N = 1, 2, 4, 8 candidates, with the oracle ceiling
  4. Abstaining: accuracy on answered questions against the share answered
  5. Consistency: same answer across two independent runs, and across two wordings of a question
  6. Context ablation: the same pipeline when the prompt has no business rules
  7. Cost and latency

"Correct" means the query's result matches the reference query's result on all three
database copies (test-suite accuracy, see sqlrm/compare.py).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from statistics import mean

from sqlrm import dataset
from sqlrm.agent import ClaudeGenerator, agreement, prepare, result_key, select
from sqlrm.compare import gold_results, matches_all
from sqlrm.config import RESULTS_DIR
from sqlrm.db import ensure_dbs
from sqlrm.guardrails import canonicalize
from sqlrm.llm import ClaudeClient, extract_sql
from sqlrm.rm_eval import paired, summarize
from sqlrm.schema import schema_prompt
from sqlrm.templates import TEMPLATES

RECORDS = RESULTS_DIR / "e2e_candidates.jsonl"
N_MAX = 8
N_GRID = [1, 2, 4, 8]
PERMUTATIONS = 30
STRATEGIES = ["first", "rm", "rm+checks", "vote", "vote+rm"]
THRESHOLDS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]

JUDGE_INSTRUCTIONS = """You review candidate SQL queries written for a business question against a SQLite database.
Each candidate is shown with the first rows of its result. Pick the candidate that answers the question correctly,
following the schema notes exactly. Reply with only the candidate number."""


def log(s: str) -> None:
    print(s, flush=True)


def other_wording(row: dict) -> str | None:
    """The same question in the template's other phrasing."""
    tid, idx = row["id"].rsplit("-", 1)
    template = next(t for t in TEMPLATES if t.id == tid)
    if len(template.phrasings) < 2:
        return None
    inst = template.instances()[int(idx)]
    alt = template.phrasings[(int(idx) + 1) % len(template.phrasings)].format(**inst["params"])
    alt = alt[0].upper() + alt[1:]
    return alt if alt != row["question"] else None


# ------------------------------------------------------------------ collection

def collect(rows, scorers, model, judge_model, log_every=10):
    """Generate, run, label and score every candidate. Returns one record per question."""
    dbs = ensure_dbs()
    with_rules = ClaudeGenerator(model, include_rules=True)
    no_rules = ClaudeGenerator(model, include_rules=False)
    judge = ClaudeClient("judge", model=judge_model) if judge_model else None
    records = []
    t_rm = []

    def label(row, gold, sqls, question):
        cands = prepare(question, sqls, None)
        out = []
        for c in cands:
            correct = c.runnable and matches_all(c.sql, gold, dbs, row["ordered"])
            out.append({"sql": canonicalize(c.sql), "status": c.status, "flags": c.guard.flags,
                        "correct": bool(correct), "key": repr(result_key(c.result)),
                        "non_empty": bool(c.result is not None and c.result.ok and c.result.non_empty),
                        "rows": len(c.result.rows) if c.result is not None and c.result.ok else None,
                        "exec_ms": round(c.result.elapsed_ms, 2) if c.result is not None else None})
        for name, scorer in scorers.items():
            start = time.time()
            scores = scorer.score(question, [c["sql"] for c in out])
            t_rm.append((name, (time.time() - start) / max(1, len(out))))
            for c, s in zip(out, scores):
                c.setdefault("scores", {})[name] = float(s)
        return out

    for i, row in enumerate(rows, 1):
        gold = gold_results(row["sql_good"], dbs)
        rec = {"id": row["id"], "template_id": row["template_id"], "family": row["family"],
               "difficulty": row["difficulty"], "question": row["question"], "ordered": row["ordered"]}
        rec["candidates"] = label(row, gold, with_rules.candidates(row["question"], N_MAX), row["question"])
        rec["no_rules"] = label(row, gold, no_rules.candidates(row["question"], N_MAX), row["question"])
        alt = other_wording(row)
        if alt:
            rec["alt_question"] = alt
            rec["alt"] = label(row, gold, with_rules.candidates(alt, 4), alt)
        if judge is not None:
            rec["judge_pick"] = judge_pick(judge, row["question"], rec["candidates"], dbs)
        records.append(rec)
        if i % log_every == 0 or i == len(rows):
            log(f"  {i}/{len(rows)} questions")

    usage = with_rules.usage + no_rules.usage
    meta = {
        "generator_model": with_rules.client.model, "judge_model": judge_model,
        "claude_calls": len(usage), "claude_calls_live": sum(not u.cached for u in usage),
        "input_tokens": sum(u.input_tokens for u in usage), "output_tokens": sum(u.output_tokens for u in usage),
        "cost_usd_if_live": round(sum(u.cost_usd for u in usage), 4),
        "live_seconds_per_call": round(mean([u.seconds for u in usage if not u.cached]), 2)
        if any(not u.cached for u in usage) else None,
        "rm_ms_per_candidate": {n: round(1000 * mean(t for m, t in t_rm if m == n), 2) for n in scorers},
    }
    return records, meta


def judge_pick(judge: ClaudeClient, question: str, cands: list[dict], dbs) -> int | None:
    from sqlrm.db import execute

    parts = []
    for i, c in enumerate(cands):
        preview = "not run (" + c["status"] + ")"
        if c["status"] in ("ok", "empty"):
            r = execute(dbs[0], c["sql"])
            preview = "\n".join([" | ".join(r.columns)] + [" | ".join(map(str, row)) for row in r.rows[:5]])
        parts.append(f"Candidate {i}:\n{c['sql']}\nResult (first rows):\n{preview}")
    user = f"Question: {question}\n\n" + "\n\n".join(parts)
    reply = judge.complete(JUDGE_INSTRUCTIONS + "\n\n" + schema_prompt(), user, temperature=0.0,
                           max_tokens=20, effort="medium").text
    digits = "".join(ch for ch in reply if ch.isdigit())
    return int(digits) if digits and int(digits) < len(cands) else None


# ------------------------------------------------------------------ metrics

class _C:
    """A labeled candidate, shaped like agent.Candidate for select()."""

    def __init__(self, i, d, scorer):
        self.index, self.d = i, d
        self.sql, self.correct = d["sql"], d["correct"]
        self.rm_score = d["scores"].get(scorer, 0.0)
        self.status = d["status"]
        self.key = d["key"]

    @property
    def runnable(self):
        return self.status in ("ok", "empty")

    @property
    def passes_checks(self):
        return self.status == "ok"

    @property
    def result(self):
        return self


def _select(cands, strategy, seed=0):
    """agent.select over labeled records (results compared through their saved fingerprints)."""
    import sqlrm.agent as agent_mod

    original = agent_mod.result_key
    agent_mod.result_key = lambda res: None if res is None or not res.runnable else res.key
    try:
        return select(cands, strategy, seed)
    finally:
        agent_mod.result_key = original


def _agreement(chosen, cands):
    runnable = [c for c in cands if c.runnable]
    if not runnable or not chosen.runnable:
        return 0.0
    return sum(c.key == chosen.key for c in runnable) / len(runnable)


def e2e(records, field, scorer, n_grid=N_GRID, perms=PERMUTATIONS):
    """Accuracy of each strategy for each N, averaged over random orderings of the candidates."""
    acc = {s: {n: [] for n in n_grid} for s in STRATEGIES + ["oracle"]}
    per_q = {s: [] for s in STRATEGIES + ["oracle"]}  # at N = max, for paired comparisons
    for rec in records:
        cands = [_C(i, d, scorer) for i, d in enumerate(rec[field])]
        rng = random.Random(rec["id"])
        orders = [rng.sample(range(len(cands)), len(cands)) for _ in range(perms)]
        for n in n_grid:
            hits = defaultdict(list)
            for order in orders:
                subset = [cands[i] for i in order[:n]]
                for s in STRATEGIES:
                    hits[s].append(_select(subset, s).correct)
                hits["oracle"].append(any(c.correct for c in subset))
            for s, h in hits.items():
                acc[s][n].append(mean(h))
                if n == n_grid[-1]:
                    per_q[s].append(mean(h))
    table = {s: {n: round(mean(v), 4) for n, v in d.items()} for s, d in acc.items()}
    return table, per_q


def paired_strategy(records, per_q, a, b, n_boot=4000, seed=0):
    """Paired bootstrap (resampling templates) of strategy a minus strategy b at the largest N."""
    import numpy as np

    templates = sorted({r["template_id"] for r in records})
    pos = {t: i for i, t in enumerate(templates)}
    diff = np.zeros(len(templates))
    count = np.zeros(len(templates))
    for rec, x, y in zip(records, per_q[a], per_q[b]):
        diff[pos[rec["template_id"]]] += x - y
        count[pos[rec["template_id"]]] += 1
    pick = np.random.default_rng(seed).integers(0, len(templates), size=(n_boot, len(templates)))
    stats = diff[pick].sum(1) / count[pick].sum(1)
    return {"difference": round(float(diff.sum() / count.sum()), 4),
            "ci95": [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]}


def real_pairs(records, scorer_names):
    """(correct, wrong) candidate pairs from the same question, scored by each scorer."""
    scored = {name: [] for name in scorer_names}
    n_questions = 0
    for rec in records:
        uniq = {}
        for c in rec["candidates"]:
            uniq.setdefault(c["sql"], c)
        good = [c for c in uniq.values() if c["correct"]]
        bad = [c for c in uniq.values() if not c["correct"]]
        if not good or not bad:
            continue
        n_questions += 1
        for name in scorer_names:
            for g in good:
                scored[name].append({"id": f"{rec['id']}|{g['sql'][:40]}", "template_id": rec["template_id"],
                                     "family": rec["family"], "difficulty": rec["difficulty"],
                                     "good": g["scores"][name], "bad": [b["scores"][name] for b in bad],
                                     "bad_meta": [{"category": b["status"], "failure_type": b["status"],
                                                   "quality": b["status"]} for b in bad]})
    return scored, n_questions


def consistency(records, scorer):
    """Two independent runs (candidates 0-3 vs 4-7) and two wordings (main 0-3 vs alternate)."""
    out = {}
    for s in ["first", "rm+checks", "vote", "vote+rm"]:
        same_runs, same_wording, both_right = [], [], []
        for rec in records:
            cands = [_C(i, d, scorer) for i, d in enumerate(rec["candidates"])]
            run_a, run_b = cands[:4], cands[4:8]
            pick_a = _select(run_a if s != "first" else run_a[:1], s)
            pick_b = _select(run_b if s != "first" else run_b[:1], s)
            same_runs.append(pick_a.runnable and pick_b.runnable and pick_a.key == pick_b.key)
            both_right.append(pick_a.correct and pick_b.correct)
            if "alt" in rec:
                alt = [_C(i, d, scorer) for i, d in enumerate(rec["alt"])]
                pick_alt = _select(alt if s != "first" else alt[:1], s)
                same_wording.append(pick_a.runnable and pick_alt.runnable and pick_a.key == pick_alt.key)
        out[s] = {"same_answer_two_runs": round(mean(same_runs), 4),
                  "same_answer_two_wordings": round(mean(same_wording), 4) if same_wording else None,
                  "both_runs_correct": round(mean(both_right), 4), "questions": len(records),
                  "questions_with_two_wordings": len(same_wording)}
    return out


def abstain_curve(records, scorer, strategy="vote+rm"):
    points = []
    picks = []
    for rec in records:
        cands = [_C(i, d, scorer) for i, d in enumerate(rec["candidates"])]
        chosen = _select(cands, strategy)
        picks.append((_agreement(chosen, cands) if chosen.passes_checks else 0.0, chosen.correct))
    for t in THRESHOLDS:
        answered = [ok for conf, ok in picks if conf >= t]
        points.append({"threshold": t, "answered": round(len(answered) / len(picks), 4),
                       "accuracy_when_answered": round(mean(answered), 4) if answered else None,
                       "wrong_answers_given": sum(1 for ok in answered if not ok)})
    return points


def compute(records, meta, scorer_names, main_scorer):
    res = {"meta": meta, "main_scorer": main_scorer, "questions": len(records),
           "templates": len({r["template_id"] for r in records})}
    statuses = Counter(c["status"] for r in records for c in r["candidates"])
    total = sum(statuses.values())
    res["execution"] = {
        "candidates": total,
        "by_status": {k: round(v / total, 4) for k, v in statuses.most_common()},
        "correct": round(mean(c["correct"] for r in records for c in r["candidates"]), 4),
        "correct_no_rules": round(mean(c["correct"] for r in records for c in r["no_rules"]), 4),
        "distinct_sql_per_question": round(mean(len({c["sql"] for c in r["candidates"]}) for r in records), 2),
        "distinct_answers_per_question": round(mean(len({c["key"] for c in r["candidates"] if c["status"] == "ok"})
                                                    for r in records), 2),
    }

    scored, n_q = real_pairs(records, scorer_names)
    res["real_pairs"] = {"questions_with_both": n_q, "by_scorer": {}, "paired_vs_main": {}}
    for name in scorer_names:
        if scored[name]:
            s = summarize(scored[name])
            res["real_pairs"]["by_scorer"][name] = {k: s[k] for k in ("pairs", "pairwise_accuracy", "pairwise_ci95",
                                                                      "top1_accuracy", "top1_ci95")}
            res["real_pairs"]["by_scorer"][name]["by_bad_status"] = s["by"]["category"]
            if name != main_scorer and scored[main_scorer]:
                res["real_pairs"]["paired_vs_main"][name] = paired(scored[main_scorer], scored[name])["pairwise"]

    table, per_q = e2e(records, "candidates", main_scorer)
    res["e2e"] = table
    feat = next((n for n in scorer_names if "hand-built" in n or "feature" in n), None)
    if feat and feat != main_scorer:
        t2, _ = e2e(records, "candidates", feat)
        res["e2e_rm_checks_with_features"] = t2["rm+checks"]
    res["e2e_paired"] = {f"{a} vs {b}": paired_strategy(records, per_q, a, b) for a, b in
                         [("rm+checks", "first"), ("vote", "first"), ("rm+checks", "rm"),
                          ("vote+rm", "vote"), ("rm+checks", "vote")]}
    if any("judge_pick" in r for r in records):
        picks = [r["candidates"][r["judge_pick"]]["correct"] if r.get("judge_pick") is not None else False
                 for r in records]
        res["judge_accuracy_at_8"] = round(mean(picks), 4)
    nr_table, _ = e2e(records, "no_rules", main_scorer)
    res["context_ablation"] = {"with_rules": {s: table[s] for s in ("first", "rm+checks", "vote+rm", "oracle")},
                               "without_rules": {s: nr_table[s] for s in ("first", "rm+checks", "vote+rm", "oracle")}}
    res["consistency"] = consistency(records, main_scorer)
    res["abstain"] = abstain_curve(records, main_scorer)
    return res


# ------------------------------------------------------------------ report

def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def render(res: dict) -> str:
    m, ex = res["meta"], res["execution"]
    n_max = max(int(k) for k in res["e2e"]["first"])
    lines = [
        "# End-to-end evaluation",
        "",
        f"{res['questions']} held-out test questions from {res['templates']} templates. "
        f"Candidates from `{m['generator_model']}`, {N_MAX} per question. Reward model: **{res['main_scorer']}**.",
        "A candidate is correct only if its result matches the reference on all three database copies.",
        "",
        "## 1. Execution stats for Claude's candidates",
        "",
        f"{ex['candidates']} candidates. Correct: **{pct(ex['correct'])}**. "
        f"Distinct SQL per question: {ex['distinct_sql_per_question']}; distinct answers: "
        f"{ex['distinct_answers_per_question']}.",
        "",
        "| Status | Share |", "|---|---|",
        *[f"| {k} | {pct(v)} |" for k, v in ex["by_status"].items()],
        "",
        "## 2. Reward models on Claude's real mistakes",
        "",
        f"(correct, wrong) candidate pairs from the same question, {res['real_pairs']['questions_with_both']} "
        "questions had both. Intervals resample templates.",
        "",
        "| Scorer | Pairs | Pairwise accuracy (95% CI) | vs main scorer, points (95% CI) |", "|---|---|---|---|",
    ]
    for name, s in res["real_pairs"]["by_scorer"].items():
        p = res["real_pairs"]["paired_vs_main"].get(name)
        vs = "main" if name == res["main_scorer"] else (
            f"{-100 * p['difference']:+.1f} ({-100 * p['ci95'][1]:+.1f} to {-100 * p['ci95'][0]:+.1f})" if p else "")
        lines.append(f"| {name} | {s['pairs']} | {pct(s['pairwise_accuracy'])} "
                     f"({pct(s['pairwise_ci95'][0])} to {pct(s['pairwise_ci95'][1])}) | {vs} |")
    lines += ["", "## 3. End-to-end QA accuracy by selection strategy", "",
              "Averaged over 30 random orderings of each question's candidates.", "",
              "| Strategy | " + " | ".join(f"N={n}" for n in res["e2e"]["first"]) + " |",
              "|---|" + "---|" * len(res["e2e"]["first"])]
    names = {"first": "first candidate (no selection)", "rm": "reward model only", "rm+checks":
             "reward model + execution checks (agent default)", "vote": "majority vote on results",
             "vote+rm": "vote, ties broken by reward model", "oracle": "oracle: any candidate correct (ceiling)"}
    for s, row in res["e2e"].items():
        lines.append(f"| {names[s]} | " + " | ".join(pct(v) for v in row.values()) + " |")
    if "e2e_rm_checks_with_features" in res:
        lines.append("| reward model + checks, hand-built features RM | " +
                     " | ".join(pct(v) for v in res["e2e_rm_checks_with_features"].values()) + " |")
    if "judge_accuracy_at_8" in res:
        lines += ["", f"Claude as judge (`{m['judge_model']}`, sees SQL and result previews) at N={N_MAX}: "
                      f"**{pct(res['judge_accuracy_at_8'])}**."]
    lines += ["", f"Paired differences at N={n_max} (points, 95% CI resampling templates):", ""]
    for k, p in res["e2e_paired"].items():
        lines.append(f"- {k}: {100 * p['difference']:+.1f} ({100 * p['ci95'][0]:+.1f} to {100 * p['ci95'][1]:+.1f})")
    lines += ["", "## 4. Abstaining (vote + reward model, N=8)", "",
              "Confidence is the share of runnable candidates that return the chosen answer. "
              "Below the threshold the agent returns 'needs review'.", "",
              "| Threshold | Answered | Accuracy when answered | Wrong answers given |", "|---|---|---|---|"]
    for p in res["abstain"]:
        lines.append(f"| {p['threshold']:.2f} | {pct(p['answered'])} | {pct(p['accuracy_when_answered'])} | "
                     f"{p['wrong_answers_given']} |")
    lines += ["", "## 5. Consistency", "",
              "Two independent runs with 4 candidates each (candidates 0-3 vs 4-7), and the same question in its "
              "other wording (4 fresh candidates).", "",
              "| Strategy | Same answer, two runs | Same answer, two wordings | Both runs correct |", "|---|---|---|---|"]
    for s, c in res["consistency"].items():
        lines.append(f"| {names[s]} | {pct(c['same_answer_two_runs'])} | {pct(c['same_answer_two_wordings'])} | "
                     f"{pct(c['both_runs_correct'])} |")
    ca = res["context_ablation"]
    lines += ["", "## 6. Context ablation: prompt without business rules", "",
              f"Same questions; the prompt keeps the schema and value lists but drops the business definitions. "
              f"Candidates correct: {pct(ex['correct'])} with rules, {pct(ex['correct_no_rules'])} without.", "",
              f"| Strategy | With rules, N={n_max} | Without rules, N={n_max} |", "|---|---|---|"]
    for s in ca["with_rules"]:
        lines.append(f"| {names[s]} | {pct(ca['with_rules'][s][n_max])} | {pct(ca['without_rules'][s][n_max])} |")
    lines += ["", "## 7. Cost and latency", "",
              f"- Claude calls: {m['claude_calls']} ({m['claude_calls_live']} live this run), "
              f"{m['input_tokens']:,} input and {m['output_tokens']:,} output tokens, "
              f"**${m['cost_usd_if_live']:.2f}** at list price.",
              f"- Live Claude latency: {m['live_seconds_per_call']} s per call" if m["live_seconds_per_call"]
              else "- Live Claude latency: all replies came from the cache this run",
              "- Reward model time per candidate: " + ", ".join(f"{k} {v} ms" for k, v in m["rm_ms_per_candidate"].items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=50, help="number of test questions")
    parser.add_argument("--model", default=None, help="Claude model for candidates (default claude-haiku-5-5)")
    parser.add_argument("--judge-model", default="claude-sonnet-5-5", help="'' to skip the Claude-as-judge baseline")
    parser.add_argument("--scorers", nargs="*", default=["selected", "features", "embeddings"],
                        help="reward models to score candidates with; the first is the agent's")
    parser.add_argument("--from-records", action="store_true", help="recompute from saved records only")
    args = parser.parse_args()

    if args.from_records:
        lines = RECORDS.read_text().splitlines()
        head = json.loads(lines[0])
        records = [json.loads(l) for l in lines[1:]]
        meta, scorer_names, main_scorer = head["meta"], head["scorers"], head["main_scorer"]
    else:
        from sqlrm.scorers import load_scorer

        rows = dataset.load("test")
        rows = sorted(random.Random(0).sample(rows, min(args.n, len(rows))), key=lambda r: r["id"])
        scorers = {}
        for key in args.scorers:
            try:
                s = load_scorer(key)
                scorers[s.name] = s
            except FileNotFoundError as e:
                log(f"Skipping scorer {key}: {e}")
        scorer_names = list(scorers)
        main_scorer = scorer_names[0]
        log(f"Evaluating {len(rows)} test questions with {N_MAX} candidates each; scorers: {', '.join(scorer_names)}")
        records, meta = collect(rows, scorers, args.model, args.judge_model or None)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        with RECORDS.open("w") as f:
            f.write(json.dumps({"meta": meta, "scorers": scorer_names, "main_scorer": main_scorer}) + "\n")
            for r in records:
                f.write(json.dumps(r) + "\n")

    res = compute(records, meta, scorer_names, main_scorer)
    (RESULTS_DIR / "e2e_eval.json").write_text(json.dumps(res, indent=2) + "\n")
    md = render(res)
    (RESULTS_DIR / "e2e_eval.md").write_text(md)
    log("\n" + md)


if __name__ == "__main__":
    main()
