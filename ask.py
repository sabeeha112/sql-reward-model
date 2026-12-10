"""Ask the RM-powered SQL agent one question.

    python ask.py "What was total revenue by category last month?"
    python ask.py "How many orders were cancelled in Q1 2025?" --n 8 --strategy vote+rm --json
    python ask.py "What was the return rate by channel last quarter, as a percentage?" --critique
    python ask.py "..." --refine          # critique-then-refine every candidate before scoring
    python ask.py "..." --beam 3 2        # RM-guided beam search: width 3, 2 rounds
"""
from __future__ import annotations

import argparse
import json

from sqlrm.agent import STRATEGIES, ClaudeGenerator, SQLAgent
from sqlrm.scorers import load_scorer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--n", type=int, default=5, help="number of candidate queries")
    parser.add_argument("--strategy", default="rm+checks", choices=STRATEGIES)
    parser.add_argument("--rm", default="agent",
                        help="reward model key from results/rm_comparison.json (default: the agent's validation pick)")
    parser.add_argument("--model", default=None, help="Claude model for candidates (default claude-haiku-5-5)")
    parser.add_argument("--critique", action="store_true", help="add critique text for the chosen query")
    parser.add_argument("--refine", action="store_true", help="critique-then-refine every candidate before scoring")
    parser.add_argument("--beam", nargs=2, type=int, metavar=("WIDTH", "ROUNDS"), help="RM-guided beam search")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = parser.parse_args()

    agent = SQLAgent(load_scorer(args.rm), ClaudeGenerator(args.model), n=args.n, strategy=args.strategy,
                     refine=args.refine, beam=tuple(args.beam) if args.beam else None, critique=args.critique)
    out = agent.run(args.question).to_dict()
    if args.json:
        print(json.dumps(out, indent=2, default=str))
        return

    print(f"\nQuestion: {out['question']}\n")
    print(f"{'#':>2}  {'score':>7}  {'status':<8} sql")
    for c in out["candidates"]:
        mark = "*" if c["sql"] == out["best_sql"] else " "
        flags = f"  [{', '.join(c['flags'])}]" if c["flags"] else ""
        print(f"{c['index']:>2}{mark} {c['rm_score']:>7.2f}  {c['status']:<8} {c['sql']}{flags}")
    print(f"\nBest SQL:\n  {out['best_sql']}")
    if out["result"]:
        cols, rows = out["result"]["columns"], out["result"]["rows"]
        print(f"\nResult ({len(rows)} rows shown): {cols}")
        for r in rows[:10]:
            print(f"  {r}")
    print(f"\nAnswer: {out['answer']}")
    if out["critique"]:
        print(f"Critique ({out['critic_verdict']}): {out['critique']}")
    if out["beam_rounds"]:
        print(f"Beam search: {len(out['beam_rounds']) - 1} rounds, final beam of {len(out['beam_rounds'][-1])}")
    verdict = "NEEDS REVIEW" if out["needs_review"] else "confident"
    print(f"Confidence: {out['confidence']:.0%} of runnable candidates agree ({verdict})")
    if out["dialects"]:
        print(f"\nSnowflake:  {out['dialects']['snowflake']}\nDatabricks: {out['dialects']['databricks']}")


if __name__ == "__main__":
    main()
