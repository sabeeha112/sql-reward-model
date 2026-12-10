"""End-to-end evaluation of the RM-powered SQL agent.

    python run_evals.py --n 50                    # test questions; calls Claude only for replies not cached
    python run_evals.py --split val               # validation questions (used to choose the agent's reward model)
    SQLRM_LLM_MODE=replay python run_evals.py     # never call Claude (uses the committed cache)
    python run_evals.py --from-records            # recompute every number from the saved records,
                                                  # with no Claude key and no trained models

Candidate pools (all from claude-haiku-5-5)
  standard  8 independent samples with the normal prompt. A strong model repeats itself,
            so this pool shows what you get with no selection.
  run A     the agent's pool: 4 independent samples + 4 from one "write 4 different
            queries" call. The alternatives give the reward model something to choose from.
  run B     a second, independent agent run (different samples and a different
            "different queries" call), for consistency
  no rules  run A's recipe with the business rules removed from the prompt
  wording   run A's recipe on the template's other wording of the question

Reports (results/e2e_<split>.md)
  1. Execution stats; 2. reward-model accuracy on Claude's real mistakes;
  3. end-to-end accuracy by selection strategy and pool size; 4. abstaining;
  5. consistency across runs and wordings; 6. context ablation; 7. cost and latency.

"Correct" means the result matches the reference on all three database copies.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from statistics import mean

from sqlrm import dataset
from sqlrm.agent import ClaudeGenerator, DiverseGenerator, prepare, result_key, select
from sqlrm.compare import gold_results, matches_all
from sqlrm.config import RESULTS_DIR
from sqlrm.db import ensure_dbs, execute
from sqlrm.guardrails import canonicalize
from sqlrm.llm import ClaudeClient
from sqlrm.rm_eval import paired, summarize
from sqlrm.schema import schema_prompt
from sqlrm.templates import TEMPLATES

N_POOL = 8
N_GRID = [1, 2, 4, 8]
PERMUTATIONS = 30
STRATEGIES = ["rm", "rm+checks", "vote", "vote+rm"]
THRESHOLDS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0]
NAMES = {"standard": "Claude's standard answer (no selection)", "random": "random candidate from the pool",
         "rm": "reward model only", "rm+checks": "reward model + execution checks (agent default)",
         "vote": "majority vote on results", "vote+rm": "vote, ties broken by reward model",
         "oracle": "oracle: best candidate in the pool (ceiling)", "judge": "Claude as judge"}

JUDGE_INSTRUCTIONS = """You review candidate SQL queries written for a business question against a SQLite database.
Each candidate is shown with the first rows of its result. Pick the one candidate that answers the question correctly,
following the schema notes exactly. If several are equally good, pick the lowest-numbered of them.
Reply with only that candidate's number, for example: 3"""


def log(s: str) -> None:
    print(s, flush=True)


def other_wording(row: dict) -> str | None:
    tid, idx = row["id"].rsplit("-", 1)
    template = next(t for t in TEMPLATES if t.id == tid)
    if len(template.phrasings) < 2:
        return None
    inst = template.instances()[int(idx)]
    alt = template.phrasings[(int(idx) + 1) % len(template.phrasings)].format(**inst["params"])
    alt = alt[0].upper() + alt[1:]
    return alt if alt != row["question"] else None


# ------------------------------------------------------------------ collection

class Pools:
    def __init__(self, model=None):
        self.std = ClaudeGenerator(model, include_rules=True)
        self.div = DiverseGenerator(model, include_rules=True)
        self.std_nr = ClaudeGenerator(model, include_rules=False)
        self.div_nr = DiverseGenerator(model, include_rules=False)

    def usage(self):
        return self.std.usage + self.div.usage + self.std_nr.usage + self.div_nr.usage

    def _diverse(self, gen: DiverseGenerator, q: str, call: int) -> list[str]:
        import re

        r = gen.client.complete(gen.system, q, sample=call, max_tokens=2500)
        gen.usage.append(r)
        blocks = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", r.text, flags=re.DOTALL | re.IGNORECASE)
        return [b.strip().rstrip(";").strip() for b in blocks if b.strip()][:gen.per_call]

    def collect(self, q: str, alt: str | None) -> dict[str, list[str]]:
        std = self.std.candidates(q, N_POOL)
        out = {
            "standard": std,
            "run_a": std[:4] + self._diverse(self.div, q, 0),
            "run_b": std[4:8] + self._diverse(self.div, q, 1),
            "no_rules": self.std_nr.candidates(q, 4) + self._diverse(self.div_nr, q, 0),
        }
        if alt:
            out["wording"] = self.std.candidates(alt, 4) + self._diverse(self.div, alt, 0)
        return out


def label(row, gold, dbs, sqls, question, scorers, timings):
    cands = prepare(question, sqls, None)
    out = []
    for c in cands:
        correct = c.runnable and matches_all(c.sql, gold, dbs, row["ordered"])
        out.append({"sql": canonicalize(c.sql), "status": c.status, "flags": c.guard.flags,
                    "correct": bool(correct), "key": repr(result_key(c.result))})
    for name, scorer in scorers.items():
        start = time.time()
        for c, s in zip(out, scorer.score(question, [c["sql"] for c in out]) if out else []):
            c.setdefault("scores", {})[name] = float(s)
        timings[name].append((time.time() - start) / max(1, len(out)))
    return out


def judge_pick(judge: ClaudeClient, question: str, cands: list[dict], db) -> int | None:
    parts = []
    for i, c in enumerate(cands):
        preview = f"not run ({c['status']})"
        if c["status"] in ("ok", "empty"):
            r = execute(db, c["sql"])
            preview = "\n".join([" | ".join(r.columns)] + [" | ".join(map(str, row)) for row in r.rows[:5]])
        parts.append(f"Candidate {i}:\n{c['sql']}\nResult (first rows):\n{preview}")
    reply = judge.complete(JUDGE_INSTRUCTIONS + "\n\n" + schema_prompt(), f"Question: {question}\n\n" + "\n\n".join(parts),
                           max_tokens=60, effort="medium").text
    return parse_pick(reply, len(cands))


def parse_pick(reply: str, n: int) -> int | None:
    """The first candidate number in the reply. (Joining every digit turned "0, 1, 3" into 13.)"""
    import re

    nums = [int(x) for x in re.findall(r"\d+", reply) if int(x) < n]
    return nums[0] if nums else None


def collect(rows, scorers, model, judge_model):
    dbs = ensure_dbs()
    pools = Pools(model)
    judge = ClaudeClient("judge", model=judge_model) if judge_model else None
    timings = defaultdict(list)
    records = []
    for i, row in enumerate(rows, 1):
        gold = gold_results(row["sql_good"], dbs)
        alt = other_wording(row)
        sqls = pools.collect(row["question"], alt)
        rec = {k: row[k] for k in ("id", "template_id", "family", "difficulty", "question", "ordered", "split")}
        rec["alt_question"] = alt
        for pool, cands in sqls.items():
            q = alt if pool == "wording" else row["question"]
            rec[pool] = label(row, gold, dbs, cands, q, scorers, timings)
        if judge is not None:
            rec["judge_pick"] = judge_pick(judge, row["question"], rec["run_a"], dbs[0])
        records.append(rec)
        if i % 10 == 0 or i == len(rows):
            log(f"  {i}/{len(rows)} questions")
    usage = pools.usage()
    live = [u for u in usage if not u.cached]
    meta = {
        "generator_model": pools.std.client.model, "judge_model": judge_model,
        "claude_calls": len(usage), "claude_calls_live": len(live),
        "input_tokens": sum(u.input_tokens for u in usage), "output_tokens": sum(u.output_tokens for u in usage),
        "cost_usd_if_live": round(sum(u.cost_usd for u in usage), 4),
        "live_seconds_per_call": round(mean(u.seconds for u in live), 2) if live else None,
        "rm_ms_per_candidate": {n: round(1000 * mean(t), 2) for n, t in timings.items()},
    }
    return records, meta


# ------------------------------------------------------------------ metrics

class _C:
    """A labeled candidate, shaped like agent.Candidate so agent.select() can run on saved records."""

    def __init__(self, i, d, scorer):
        self.index, self.d, self.sql, self.correct = i, d, d["sql"], d["correct"]
        self.rm_score = d.get("scores", {}).get(scorer, 0.0)
        self.status, self.key = d["status"], d["key"]

    runnable = property(lambda self: self.status in ("ok", "empty"))
    passes_checks = property(lambda self: self.status == "ok")
    result = property(lambda self: self)


def _select(cands, strategy, seed=0):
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


def e2e(records, pool, scorer, perms=PERMUTATIONS):
    """Accuracy of each strategy for each pool size, averaged over random subsets of the pool."""
    acc = {s: {n: [] for n in N_GRID} for s in ["random"] + STRATEGIES + ["oracle"]}
    per_q = defaultdict(list)
    for rec in records:
        cands = [_C(i, d, scorer) for i, d in enumerate(rec[pool])]
        if not cands:
            continue
        rng = random.Random(rec["id"])
        orders = [rng.sample(range(len(cands)), len(cands)) for _ in range(perms)]
        for n in N_GRID:
            hits = defaultdict(list)
            for order in orders:
                subset = [cands[i] for i in order[:n]]
                hits["random"].append(subset[0].correct)
                for s in STRATEGIES:
                    hits[s].append(_select(subset, s).correct)
                hits["oracle"].append(any(c.correct for c in subset))
            for s, h in hits.items():
                acc[s][n].append(mean(h))
                if n == N_GRID[-1]:
                    per_q[s].append(mean(h))
    table = {s: {n: round(mean(v), 4) for n, v in d.items() if v} for s, d in acc.items()}
    return table, per_q


def standard_accuracy(records, pool="standard", k=None):
    vals = [mean(c["correct"] for c in rec[pool][:k]) for rec in records if rec[pool]]
    return round(mean(vals), 4), vals


def paired_diff(records, a_vals, b_vals, n_boot=4000, seed=0):
    """Paired bootstrap of mean(a - b), resampling templates."""
    import numpy as np

    templates = sorted({r["template_id"] for r in records})
    pos = {t: i for i, t in enumerate(templates)}
    diff, count = np.zeros(len(templates)), np.zeros(len(templates))
    for rec, a, b in zip(records, a_vals, b_vals):
        diff[pos[rec["template_id"]]] += a - b
        count[pos[rec["template_id"]]] += 1
    pick = np.random.default_rng(seed).integers(0, len(templates), size=(n_boot, len(templates)))
    stats = diff[pick].sum(1) / count[pick].sum(1)
    return {"difference": round(float(diff.sum() / count.sum()), 4),
            "ci95": [round(float(np.percentile(stats, 2.5)), 4), round(float(np.percentile(stats, 97.5)), 4)]}


def real_pairs(records, scorer_names, pool="run_a"):
    scored = {n: [] for n in scorer_names}
    questions = 0
    for rec in records:
        uniq = {}
        for c in rec[pool]:
            uniq.setdefault(c["sql"], c)
        good = [c for c in uniq.values() if c["correct"]]
        bad = [c for c in uniq.values() if not c["correct"]]
        if not good or not bad:
            continue
        questions += 1
        for name in scorer_names:
            for j, g in enumerate(good):
                scored[name].append({"id": f"{rec['id']}|{j}", "template_id": rec["template_id"], "family": rec["family"],
                                     "difficulty": rec["difficulty"], "good": g["scores"][name],
                                     "bad": [b["scores"][name] for b in bad],
                                     "bad_meta": [{"category": b["status"], "failure_type": b["status"],
                                                   "quality": b["status"]} for b in bad]})
    return scored, questions


class _Agree:
    """Do two chosen candidates give the same answer? Compared the way correctness is judged:
    same rows, ignoring column names and row order, and allowing extra columns on either side."""

    def __init__(self):
        from sqlrm.config import PRIMARY_DB_SEED, db_path

        self.db, self.cache = db_path(PRIMARY_DB_SEED), {}

    def result(self, sql):
        if sql not in self.cache:
            self.cache[sql] = execute(self.db, sql)
        return self.cache[sql]

    def __call__(self, a, b) -> bool:
        from sqlrm.compare import results_match

        if not (a.runnable and b.runnable):
            return False
        if a.key == b.key:
            return True
        ra, rb = self.result(a.sql), self.result(b.sql)
        return results_match(ra, rb, ordered=False) or results_match(rb, ra, ordered=False)


def consistency(records, scorer):
    agree = _Agree()
    out = {}

    def std(rec, pool):
        return _C(0, rec[pool][0], scorer)

    runs = [agree(std(r, "standard"), _C(4, r["standard"][4], scorer)) for r in records if len(r["standard"]) > 4]
    words = [agree(std(r, "standard"), std(r, "wording")) for r in records if r.get("wording")]
    out["standard"] = {"same_answer_two_runs": round(mean(runs), 4),
                       "same_answer_two_wordings": round(mean(words), 4) if words else None}
    for s in ["rm+checks", "vote", "vote+rm"]:
        runs, words = [], []
        for rec in records:
            a = _select([_C(i, d, scorer) for i, d in enumerate(rec["run_a"])], s)
            b = _select([_C(i, d, scorer) for i, d in enumerate(rec["run_b"])], s)
            runs.append(agree(a, b))
            if rec.get("wording"):
                words.append(agree(a, _select([_C(i, d, scorer) for i, d in enumerate(rec["wording"])], s)))
        out[s] = {"same_answer_two_runs": round(mean(runs), 4),
                  "same_answer_two_wordings": round(mean(words), 4) if words else None}
    return out


def abstain_curve(records, scorer, strategy="rm+checks"):
    picks = []
    for rec in records:
        cands = [_C(i, d, scorer) for i, d in enumerate(rec["run_a"])]
        chosen = _select(cands, strategy)
        picks.append((_agreement(chosen, cands) if chosen.passes_checks else 0.0, chosen.correct))
    out = []
    for t in THRESHOLDS:
        answered = [ok for conf, ok in picks if conf >= t]
        out.append({"threshold": t, "answered": round(len(answered) / len(picks), 4),
                    "accuracy_when_answered": round(mean(answered), 4) if answered else None,
                    "wrong_answers_given": sum(not ok for ok in answered)})
    return out


def compute(records, meta, scorer_names, main):
    res = {"meta": meta, "main_scorer": main, "questions": len(records),
           "templates": len({r["template_id"] for r in records}), "split": records[0].get("split")}
    run_a = [c for r in records for c in r["run_a"]]
    statuses = Counter(c["status"] for c in run_a)
    res["execution"] = {
        "candidates": len(run_a),
        "by_status": {k: round(v / len(run_a), 4) for k, v in statuses.most_common()},
        "correct_run_a": round(mean(c["correct"] for c in run_a), 4),
        "correct_standard": standard_accuracy(records)[0],
        "distinct_answers_standard": round(mean(len({c["key"] for c in r["standard"] if c["status"] == "ok"})
                                                for r in records), 2),
        "distinct_answers_run_a": round(mean(len({c["key"] for c in r["run_a"] if c["status"] == "ok"})
                                             for r in records), 2),
    }

    scored, n_q = real_pairs(records, scorer_names)
    res["real_pairs"] = {"questions_with_both": n_q, "by_scorer": {}, "paired_vs_main": {}}
    for name in scorer_names:
        if scored[name]:
            s = summarize(scored[name])
            res["real_pairs"]["by_scorer"][name] = {k: s[k] for k in ("pairs", "pairwise_accuracy", "pairwise_ci95",
                                                                      "top1_accuracy", "top1_ci95")}
            if name != main:
                res["real_pairs"]["paired_vs_main"][name] = paired(scored[main], scored[name])["pairwise"]

    std_acc, std_vals = standard_accuracy(records)
    res["standard_answer"] = std_acc
    res["e2e"] = {}
    per_q_by_scorer = {}
    for name in scorer_names:
        table, per_q = e2e(records, "run_a", name)
        res["e2e"][name] = table
        per_q_by_scorer[name] = per_q
    main_q = per_q_by_scorer[main]
    res["e2e_paired_vs_standard"] = {s: paired_diff(records, main_q[s], std_vals)
                                     for s in ["random", "rm+checks", "vote", "vote+rm", "oracle"]}
    res["e2e_paired"] = {"rm+checks vs vote": paired_diff(records, main_q["rm+checks"], main_q["vote"]),
                         "vote+rm vs vote": paired_diff(records, main_q["vote+rm"], main_q["vote"])}
    if any("judge_pick" in r for r in records):
        judge_vals = [float(r["run_a"][r["judge_pick"]]["correct"]) if r.get("judge_pick") is not None else 0.0
                      for r in records]
        res["judge"] = {"accuracy": round(mean(judge_vals), 4),
                        "rm+checks minus judge": paired_diff(records, main_q["rm+checks"], judge_vals)}

    nr_table, nr_q = e2e(records, "no_rules", main)
    nr_std, nr_std_vals = standard_accuracy(records, "no_rules", k=4)
    res["context_ablation"] = {
        "standard_answer": {"with_rules": standard_accuracy(records, "standard", k=4)[0], "without_rules": nr_std},
        "with_rules": {s: res["e2e"][main][s][N_GRID[-1]] for s in ("rm+checks", "vote", "vote+rm", "oracle")},
        "without_rules": {s: nr_table[s][N_GRID[-1]] for s in ("rm+checks", "vote", "vote+rm", "oracle")},
        "without_rules_rm+checks_minus_standard": paired_diff(records, nr_q["rm+checks"], nr_std_vals),
        "without_rules_rm+checks_minus_vote": paired_diff(records, nr_q["rm+checks"], nr_q["vote"]),
    }
    res["consistency"] = consistency(records, main)
    res["abstain"] = abstain_curve(records, main)
    return res


def choose_scorer(res) -> str:
    """The agent's reward model: best rm+checks accuracy at N=8, ties broken by real-pair accuracy."""
    def key(name):
        rp = res["real_pairs"]["by_scorer"].get(name, {}).get("pairwise_accuracy", 0)
        return res["e2e"][name]["rm+checks"][N_GRID[-1]], rp
    return max(res["e2e"], key=key)


# ------------------------------------------------------------------ report

def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def pts(p):
    return f"{100 * p['difference']:+.1f} ({100 * p['ci95'][0]:+.1f} to {100 * p['ci95'][1]:+.1f})"


def render(res: dict) -> str:
    m, ex, main = res["meta"], res["execution"], res["main_scorer"]
    n = N_GRID[-1]
    t = res["e2e"][main]
    lines = [
        f"# End-to-end evaluation ({res['split']} split)",
        "",
        f"{res['questions']} {res['split']} questions from {res['templates']} templates. Candidates from "
        f"`{m['generator_model']}`. The agent's pool has {N_POOL} candidates per question: 4 independent samples "
        "plus 4 from one \"write 4 different queries\" call. Agent's reward model: "
        f"**{main}**. A candidate is correct only if its result matches the reference on all three database copies. "
        "Intervals are 95% bootstrap intervals that resample templates.",
        "",
        "## 1. Candidates",
        "",
        f"- Claude's standard answer is correct {pct(ex['correct_standard'])} of the time, and its 8 independent "
        f"samples give {ex['distinct_answers_standard']} different answers per question on average.",
        f"- In the agent's pool, {pct(ex['correct_run_a'])} of candidates are correct, with "
        f"{ex['distinct_answers_run_a']} different answers per question.",
        "- Status of pool candidates: " + ", ".join(f"{k} {pct(v)}" for k, v in ex["by_status"].items()),
        "",
        "## 2. Reward model accuracy: synthetic (good, bad) pairs and Claude's real mistakes",
        "",
        "Synthetic: the 66 held-out test questions of the synthetic dataset, every (good, bad) pair "
        "(from `results/rm_comparison.json`). Real: (correct, wrong) candidate pairs from the same question's "
        f"pool; {res['real_pairs']['questions_with_both']} questions had both.",
        "",
        "| Reward model | Synthetic pairs (95% CI) | Real pairs | Real pairwise accuracy (95% CI) | "
        "Real, difference from agent's model, points (95% CI) |",
        "|---|---|---|---|---|",
    ]
    synth = {}
    comparison = RESULTS_DIR / "rm_comparison.json"
    if comparison.exists():
        for v in json.loads(comparison.read_text())["approaches"].values():
            st = v["test"]
            synth[v["name"]] = (f"{pct(st['pairwise_accuracy'])} ({pct(st['pairwise_ci95'][0])} to "
                                f"{pct(st['pairwise_ci95'][1])})")
    for name, s in res["real_pairs"]["by_scorer"].items():
        p = res["real_pairs"]["paired_vs_main"].get(name)
        vs = "agent's model" if name == main else (
            f"{-100 * p['difference']:+.1f} ({-100 * p['ci95'][1]:+.1f} to {-100 * p['ci95'][0]:+.1f})" if p else "")
        lines.append(f"| {name} | {synth.get(name, 'n/a')} | {s['pairs']} | {pct(s['pairwise_accuracy'])} "
                     f"({pct(s['pairwise_ci95'][0])} to {pct(s['pairwise_ci95'][1])}) | {vs} |")
    lines += ["", "## 3. End-to-end QA accuracy", "",
              f"Strategies pick from N candidates drawn from the pool (averaged over {PERMUTATIONS} random draws).", "",
              "| Strategy | " + " | ".join(f"N={k}" for k in N_GRID) + f" | N={n} minus standard answer, points (95% CI) |",
              "|---|" + "---|" * (len(N_GRID) + 1),
              f"| {NAMES['standard']} | {pct(res['standard_answer'])} | | | | |"]
    for s in ["random"] + STRATEGIES + ["oracle"]:
        p = res["e2e_paired_vs_standard"].get(s)
        lines.append(f"| {NAMES[s]} | " + " | ".join(pct(t[s].get(k)) for k in N_GRID) + f" | {pts(p) if p else ''} |")
    for name, table in res["e2e"].items():
        if name != main:
            lines.append(f"| reward model + checks, using {name} | " +
                         " | ".join(pct(table["rm+checks"].get(k)) for k in N_GRID) + " | |")
    if "judge" in res:
        lines += ["", f"Claude as judge (`{m['judge_model']}`, sees all {N_POOL} candidates and their first result rows): "
                      f"**{pct(res['judge']['accuracy'])}**; reward model + checks minus judge: "
                      f"{pts(res['judge']['rm+checks minus judge'])} points."]
    lines += ["", "Other paired differences at N=8: " + "; ".join(f"{k}: {pts(v)}" for k, v in res["e2e_paired"].items()),
              "", "## 4. Abstaining (reward model + checks, N=8)", "",
              "Confidence is the share of runnable candidates that agree with the chosen answer. Below the threshold "
              "the agent says 'needs review' instead of answering.", "",
              "| Threshold | Answered | Accuracy when answered | Wrong answers given |", "|---|---|---|---|"]
    for p in res["abstain"]:
        lines.append(f"| {p['threshold']:.2f} | {pct(p['answered'])} | {pct(p['accuracy_when_answered'])} | "
                     f"{p['wrong_answers_given']} |")
    lines += ["", "## 5. Consistency", "",
              "Same answer across two independent runs (different samples), and across the two wordings of a question. "
              "Two answers count as the same if their rows match the way correctness is judged (column names, column "
              "order and row order ignored; extra columns allowed).", "",
              "| Strategy | Two runs | Two wordings |", "|---|---|---|"]
    for s, c in res["consistency"].items():
        lines.append(f"| {NAMES[s]} | {pct(c['same_answer_two_runs'])} | {pct(c['same_answer_two_wordings'])} |")
    ca = res["context_ablation"]
    lines += ["", "## 6. Context ablation: business rules removed from the prompt", "",
              "| | With rules | Without rules |", "|---|---|---|",
              f"| {NAMES['standard']} | {pct(ca['standard_answer']['with_rules'])} | "
              f"{pct(ca['standard_answer']['without_rules'])} |"]
    for s in ca["with_rules"]:
        lines.append(f"| {NAMES[s]}, N={n} | {pct(ca['with_rules'][s])} | {pct(ca['without_rules'][s])} |")
    lines += ["", f"Without rules, reward model + checks minus standard answer: "
                  f"{pts(ca['without_rules_rm+checks_minus_standard'])} points; minus vote: "
                  f"{pts(ca['without_rules_rm+checks_minus_vote'])} points.",
              "", "## 7. Cost and latency", "",
              f"- Claude calls: {m['claude_calls']} ({m['claude_calls_live']} live), {m['input_tokens']:,} input and "
              f"{m['output_tokens']:,} output tokens, **${m['cost_usd_if_live']:.2f}** at list price.",
              f"- Live Claude latency: {m['live_seconds_per_call']} s per call." if m["live_seconds_per_call"]
              else "- Live Claude latency: every reply came from the cache in this run.",
              "- Reward model time per candidate: " + ", ".join(f"{k} {v} ms" for k, v in m["rm_ms_per_candidate"].items())]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--n", type=int, default=50, help="number of questions (test split)")
    parser.add_argument("--model", default=None, help="Claude model for candidates (default claude-haiku-5-5)")
    parser.add_argument("--judge-model", default="claude-sonnet-5-5", help="'' to skip the Claude-as-judge baseline")
    parser.add_argument("--scorers", nargs="*", default=None,
                        help="reward models to score with; default: every trained approach")
    parser.add_argument("--agent-scorer", default=None,
                        help="the agent's reward model; default: the one chosen on validation (results/agent_scorer.json)")
    parser.add_argument("--from-records", action="store_true", help="recompute from saved records only")
    args = parser.parse_args()
    records_path = RESULTS_DIR / f"e2e_{args.split}_candidates.jsonl"

    if args.from_records:
        lines = records_path.read_text().splitlines()
        head, records = json.loads(lines[0]), [json.loads(l) for l in lines[1:]]
        meta, scorer_names = head["meta"], head["scorers"]
    else:
        from sqlrm.scorers import load_scorer

        rows = dataset.load(args.split)
        if args.split == "test":
            rows = sorted(random.Random(0).sample(rows, min(args.n, len(rows))), key=lambda r: r["id"])
        keys = args.scorers or [k for k in json.loads((RESULTS_DIR / "rm_comparison.json").read_text())["approaches"]
                                if not k.startswith("baseline")]
        scorers = {}
        for key in keys:
            try:
                s = load_scorer(key)
                scorers[s.name] = s
            except FileNotFoundError as e:
                log(f"Skipping {key}: {e}")
        scorer_names = list(scorers)
        log(f"{args.split}: {len(rows)} questions; scorers: {', '.join(scorer_names)}")
        records, meta = collect(rows, scorers, args.model, args.judge_model or None)
        with records_path.open("w") as f:
            f.write(json.dumps({"meta": meta, "scorers": scorer_names}) + "\n")
            for r in records:
                f.write(json.dumps(r) + "\n")

    choice_path = RESULTS_DIR / "agent_scorer.json"
    if args.agent_scorer:
        main_scorer = args.agent_scorer
    elif args.split == "val":
        probe = compute(records, meta, scorer_names, scorer_names[0])
        main_scorer = choose_scorer(probe)
        choice_path.write_text(json.dumps({"agent_scorer": main_scorer, "chosen_on": "val",
                                           "rule": "best rm+checks accuracy at N=8, ties broken by real-pair accuracy"},
                                          indent=2) + "\n")
        log(f"Chosen on validation for the agent: {main_scorer}")
    else:
        main_scorer = json.loads(choice_path.read_text())["agent_scorer"]
    res = compute(records, meta, scorer_names, main_scorer)
    (RESULTS_DIR / f"e2e_{args.split}.json").write_text(json.dumps(res, indent=2) + "\n")
    md = render(res)
    (RESULTS_DIR / f"e2e_{args.split}.md").write_text(md)
    log("\n" + md)


if __name__ == "__main__":
    main()
