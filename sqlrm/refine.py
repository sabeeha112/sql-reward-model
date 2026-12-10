"""Critique-then-refine, and an RM-guided beam search built on it.

Critique-then-refine (before reward-model scoring): Claude reviews each candidate against
the question, the business rules and the first rows of the candidate's own result, writes a
one- or two-sentence critique, and either accepts the query (OK) or returns a fixed one (FIX).
The reward model then scores the refined candidates. The critique is also the agent's
optional critique text.

Beam search over candidates: the Claude API exposes no token probabilities, so this is a
beam over whole queries rather than over tokens. Keep the B best candidates by reward-model
score, refine each, score the new versions, keep the best B again, and repeat for a fixed
number of rounds.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .config import PRIMARY_DB_SEED, db_path
from .db import execute
from .guardrails import canonicalize
from .llm import ClaudeClient
from .schema import schema_prompt

CRITIC_INSTRUCTIONS = """You review a SQLite query written to answer a business question. You are given the schema,
the business rules, the query, and the first rows of its result (or its error).
Check the query against the question and the business rules: filters, definitions, aggregation, joins,
grouping, ordering, and the columns returned. Do not change a query that is already correct.
Reply in exactly this format:
CRITIQUE: <one or two sentences: what is wrong, or why the query is correct>
VERDICT: OK or FIX
If the verdict is FIX, then give the corrected query in a single ```sql code block."""


@dataclass
class Review:
    sql: str
    critique: str
    verdict: str          # "OK", "FIX", or "UNPARSED"
    refined_sql: str      # the fixed query, or the original when OK / unparsed


def _preview(sql: str, max_rows: int = 5) -> str:
    res = execute(db_path(PRIMARY_DB_SEED), sql)
    if not res.ok:
        return f"Error: {res.error}"
    lines = [" | ".join(res.columns)] + [" | ".join(map(str, r)) for r in res.rows[:max_rows]]
    return f"{len(res.rows)} rows; first {min(max_rows, len(res.rows))}:\n" + "\n".join(lines)


def parse_review(sql: str, text: str) -> Review:
    critique = re.search(r"CRITIQUE:\s*(.+?)(?:\n\s*VERDICT:|$)", text, flags=re.DOTALL | re.IGNORECASE)
    verdict = re.search(r"VERDICT:\s*(OK|FIX)", text, flags=re.IGNORECASE)
    blocks = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    crit = critique.group(1).strip() if critique else text.strip()[:300]
    if not verdict:
        return Review(sql, crit, "UNPARSED", sql)
    v = verdict.group(1).upper()
    if v == "FIX" and blocks:
        return Review(sql, crit, "FIX", canonicalize(blocks[-1].strip().rstrip(";")))
    return Review(sql, crit, "OK" if v == "OK" else "UNPARSED", sql)


class Critic:
    def __init__(self, model: str | None = None):
        self.client = ClaudeClient("critique", **({"model": model} if model else {}))
        self.system = CRITIC_INSTRUCTIONS + "\n\n" + schema_prompt()
        self.usage: list = []
        self._memo: dict[tuple[str, str], Review] = {}

    def review(self, question: str, sql: str) -> Review:
        sql = canonicalize(sql)
        key = (question, sql)
        if key not in self._memo:
            user = f"Question: {question}\n\nQuery:\n```sql\n{sql}\n```\n\nResult: {_preview(sql)}"
            r = self.client.complete(self.system, user, max_tokens=900, effort="medium")
            self.usage.append(r)
            self._memo[key] = parse_review(sql, r.text)
        return self._memo[key]


@dataclass
class BeamTrace:
    rounds: list[list[str]] = field(default_factory=list)   # the beam's SQL after each round
    added: int = 0                                          # new candidates created by refinement


def beam_search(cands: Sequence, refine: Callable[[str], str], make: Callable[[str], object],
                width: int = 3, rounds: int = 2):
    """RM-guided beam over whole queries.

    cands: candidates with .sql, .rm_score, .passes_checks and .runnable
    refine(sql) -> refined sql;  make(sql) -> a scored candidate for a new query
    """
    def top(pool):
        eligible = [c for c in pool if c.passes_checks] or [c for c in pool if c.runnable] or list(pool)
        best: dict[str, object] = {}
        for c in sorted(eligible, key=lambda c: -c.rm_score):
            best.setdefault(c.sql, c)
        return list(best.values())[:width]

    known = {c.sql: c for c in cands}
    beam = top(cands)
    trace = BeamTrace([[c.sql for c in beam]])
    for _ in range(rounds):
        new = []
        for c in beam:
            sql = refine(c.sql)
            if sql not in known:
                known[sql] = make(sql)
                trace.added += 1
            new.append(known[sql])
        beam = top(beam + new)
        trace.rounds.append([c.sql for c in beam])
    return beam[0], trace
