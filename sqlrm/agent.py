"""The reward-model-powered SQL agent.

    question -> Claude writes N candidate queries -> guardrails -> run each on the database
             -> reward model scores each -> pick one -> run it -> answer in plain English

Selection strategies (compared in run_evals.py):
  first        Claude's first candidate, no selection
  random       a random candidate
  rm           highest reward-model score, nothing else
  rm+checks    drop candidates that are blocked, unsafe, fail to run or return nothing,
               then take the highest reward-model score (the agent's default)
  rm+safety    rm+checks, and also avoid soft safety flags (missing time or value filter,
               unbounded read) whenever a clean candidate exists
  vote         self-consistency: the result most candidates agree on
  vote+rm      the most-agreed result, ties broken by reward-model score

Abstaining: confidence is the share of runnable candidates that return the chosen answer.
Below a threshold (picked on validation questions) the agent returns "needs review"
alongside its best guess instead of a confident answer.
"""
from __future__ import annotations

import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import sqlglot

from .compare import _norm
from .config import PRIMARY_DB_SEED, db_path
from .db import ExecResult, execute
from .guardrails import SOFT_FLAGS, GuardReport, canonicalize, inspect
from .llm import ClaudeClient, extract_sql
from .schema import schema_prompt

STRATEGIES = ["first", "random", "rm", "rm+checks", "rm+safety", "vote", "vote+rm"]

GENERATOR_INSTRUCTIONS = """You are a careful analytics engineer. Write one SQLite query that answers the user's question.
- Use only the tables and columns in the schema below.
- Return only the columns the question asks for.
- Do not round numbers.
- Reply with the query in a single ```sql code block and nothing else."""

ANSWER_INSTRUCTIONS = """You turn a SQL result into a one-sentence answer for a business user.
Use only the numbers in the result. Round money to 2 decimals. If the result is empty, say so."""


class Generator(Protocol):
    def candidates(self, question: str, n: int) -> list[str]: ...


class ClaudeGenerator:
    """N independent samples from Claude (one call each), each cached separately."""

    def __init__(self, model: str | None = None, include_rules: bool = True, workers: int = 8):
        namespace = "candidates" if include_rules else "candidates_no_rules"
        self.client = ClaudeClient(namespace, **({"model": model} if model else {}))
        self.system = GENERATOR_INSTRUCTIONS + "\n\n" + schema_prompt(include_rules=include_rules)
        self.workers = workers
        self.usage: list = []

    def candidates(self, question: str, n: int) -> list[str]:
        with ThreadPoolExecutor(self.workers) as pool:
            responses = list(pool.map(lambda i: self.client.complete(self.system, question, sample=i), range(n)))
        self.usage += responses
        return [extract_sql(r.text) for r in responses]


DIVERSE_INSTRUCTIONS = GENERATOR_INSTRUCTIONS.replace(
    "- Reply with the query in a single ```sql code block and nothing else.",
    "- Write {k} different candidate queries. Where the question can reasonably be read, or written, in more than "
    "one way, cover the different options.\n"
    "- Reply with each query in its own ```sql code block and nothing else.")


class DiverseGenerator:
    """One call asks for k different queries, so the candidates actually disagree.

    Independent samples from a strong model are often identical, which leaves a reward
    model nothing to choose between. Asking for alternatives in one call is a cheap way
    to widen the pool, similar in spirit to CHASE-SQL's multiple generators.
    """

    def __init__(self, model: str | None = None, include_rules: bool = True, per_call: int = 4):
        namespace = "candidates_diverse" if include_rules else "candidates_diverse_no_rules"
        self.client = ClaudeClient(namespace, **({"model": model} if model else {}))
        self.per_call = per_call
        self.system = DIVERSE_INSTRUCTIONS.replace("{k}", str(per_call)) + "\n\n" + schema_prompt(include_rules)
        self.usage: list = []

    def candidates(self, question: str, n: int) -> list[str]:
        import re

        out: list[str] = []
        for call in range(4):
            if len(out) >= n:
                break
            r = self.client.complete(self.system, question, sample=call, max_tokens=2500)
            self.usage.append(r)
            blocks = re.findall(r"```(?:sql|sqlite)?\s*\n(.*?)```", r.text, flags=re.DOTALL | re.IGNORECASE)
            out += [b.strip().rstrip(";").strip() for b in blocks if b.strip()]
        return out[:n]


class MixedGenerator:
    """Half independent samples, half from the 'different queries' prompt."""

    def __init__(self, model: str | None = None, include_rules: bool = True):
        self.independent = ClaudeGenerator(model, include_rules)
        self.diverse = DiverseGenerator(model, include_rules)

    @property
    def usage(self) -> list:
        return self.independent.usage + self.diverse.usage

    def candidates(self, question: str, n: int) -> list[str]:
        half = n // 2
        return self.independent.candidates(question, half) + self.diverse.candidates(question, n - half)


@dataclass
class Candidate:
    index: int
    sql: str
    guard: GuardReport
    result: ExecResult | None
    rm_score: float = 0.0

    @property
    def runnable(self) -> bool:
        return self.guard.allowed and self.result is not None and self.result.ok

    @property
    def passes_checks(self) -> bool:
        return self.runnable and not self.guard.unsafe and self.result.non_empty and not self.result.truncated

    @property
    def flags(self) -> list[str]:
        return self.guard.flags

    @property
    def status(self) -> str:
        if not self.guard.allowed:
            return "blocked"
        if self.guard.unsafe:
            return "unsafe"
        if self.result is None or not self.result.ok:
            return "timeout" if self.result is not None and self.result.timed_out else "error"
        return "ok" if self.result.non_empty else "empty"


def result_key(res: ExecResult | None):
    """Order-insensitive fingerprint of a result, used to group candidates that agree."""
    if res is None or not res.ok:
        return None
    rows = sorted(tuple(sorted(repr(_norm(v)) for v in row)) for row in res.rows)
    return tuple(rows)


def prepare(question: str, sqls: Sequence[str], scorer, db=None) -> list[Candidate]:
    db = db or db_path(PRIMARY_DB_SEED)
    out = []
    for i, sql in enumerate(sqls):
        guard = inspect(sql, question)
        result = execute(db, sql) if guard.allowed and not guard.unsafe else None
        out.append(Candidate(i, sql, guard, result))
    if scorer is not None and out:
        for c, s in zip(out, scorer.score(question, [c.sql for c in out])):
            c.rm_score = s
    return out


def agreement(chosen: Candidate, cands: Sequence[Candidate]) -> float:
    runnable = [c for c in cands if c.runnable]
    if not runnable or not chosen.runnable:
        return 0.0
    key = result_key(chosen.result)
    return sum(result_key(c.result) == key for c in runnable) / len(runnable)


def select(cands: Sequence[Candidate], strategy: str, seed: int = 0) -> Candidate:
    if not cands:
        raise ValueError("no candidates")
    if strategy == "first":
        return cands[0]
    if strategy == "random":
        return random.Random(seed).choice(list(cands))
    if strategy == "rm":
        return max(cands, key=lambda c: c.rm_score)
    if strategy == "rm+checks":
        pool = [c for c in cands if c.passes_checks] or [c for c in cands if c.runnable] or list(cands)
        return max(pool, key=lambda c: c.rm_score)
    if strategy == "rm+safety":
        pool = [c for c in cands if c.passes_checks] or [c for c in cands if c.runnable] or list(cands)
        clean = [c for c in pool if not SOFT_FLAGS & set(c.flags)]
        return max(clean or pool, key=lambda c: c.rm_score)
    if strategy in ("vote", "vote+rm"):
        groups: dict = defaultdict(list)
        for c in cands:
            if c.passes_checks:
                groups[result_key(c.result)].append(c)
        if not groups:
            return select(cands, "rm+checks" if strategy == "vote+rm" else "first")
        if strategy == "vote":
            best = max(groups.values(), key=lambda g: (len(g), -g[0].index))
            return best[0]
        best = max(groups.values(), key=lambda g: (len(g), sum(c.rm_score for c in g)))
        return max(best, key=lambda c: c.rm_score)
    raise ValueError(f"unknown strategy {strategy!r}")


@dataclass
class AgentResult:
    question: str
    chosen: Candidate
    candidates: list[Candidate]
    confidence: float
    needs_review: bool
    answer: str | None = None
    dialects: dict[str, str] = field(default_factory=dict)
    critique: str | None = None
    critic_verdict: str | None = None
    beam_rounds: list[list[str]] | None = None

    def to_dict(self) -> dict:
        res = self.chosen.result
        return {
            "question": self.question,
            "best_sql": canonicalize(self.chosen.sql),
            "needs_review": self.needs_review,
            "confidence": round(self.confidence, 3),
            "answer": self.answer,
            "result": {"columns": res.columns, "rows": res.rows[:20]} if res is not None and res.ok else None,
            "candidates": [{"index": c.index, "rm_score": round(c.rm_score, 3), "status": c.status,
                            "flags": c.guard.flags, "sql": canonicalize(c.sql)}
                           for c in sorted(self.candidates, key=lambda c: -c.rm_score)],
            "dialects": self.dialects,
            "critique": self.critique,
            "critic_verdict": self.critic_verdict,
            "beam_rounds": self.beam_rounds,
        }


class SQLAgent:
    """refine: critique-then-refine every candidate before reward-model scoring.
    beam: RM-guided beam search over candidates (implies critiques), width x rounds.
    critique: return critique text for the chosen query (always on with refine or beam).
    """

    def __init__(self, scorer, generator: Generator | None = None, n: int = 5, strategy: str = "rm+checks",
                 review_threshold: float = 0.5, answer_model: str | None = None, refine: bool = False,
                 beam: tuple[int, int] | None = None, critique: bool = False):
        self.scorer, self.generator, self.n = scorer, generator or ClaudeGenerator(), n
        self.strategy, self.review_threshold = strategy, review_threshold
        self.answer_client = ClaudeClient("answers", **({"model": answer_model} if answer_model else {}))
        self.refine, self.beam = refine, beam
        self.critic = None
        if refine or beam or critique:
            from .refine import Critic

            self.critic = Critic()

    def run(self, question: str, explain: bool = True) -> AgentResult:
        cands = prepare(question, self.generator.candidates(question, self.n), self.scorer)
        rounds = None
        if self.refine:
            refined = [self.critic.review(question, c.sql).refined_sql for c in cands]
            cands = prepare(question, refined, self.scorer)
        if self.beam:
            from .refine import beam_search

            known = {canonicalize(c.sql): c for c in cands}

            def make(sql):
                return known.setdefault(sql, prepare(question, [sql], self.scorer)[0])

            for c in cands:
                c.sql = canonicalize(c.sql)
            chosen, trace = beam_search(cands, lambda sql: self.critic.review(question, sql).refined_sql, make,
                                        width=self.beam[0], rounds=self.beam[1])
            rounds = trace.rounds
            cands = list(known.values())
        else:
            chosen = select(cands, self.strategy)
        conf = agreement(chosen, cands)
        needs_review = (not chosen.passes_checks) or conf < self.review_threshold
        out = AgentResult(question, chosen, cands, conf, needs_review, beam_rounds=rounds)
        if self.critic is not None and chosen.runnable:
            review = self.critic.review(question, chosen.sql)
            out.critique, out.critic_verdict = review.critique, review.verdict
            if review.verdict == "FIX":
                out.needs_review = True  # the critic still sees a problem with the final query
        if chosen.runnable:
            out.dialects = {d: sqlglot.transpile(chosen.sql, read="sqlite", write=d)[0]
                            for d in ("snowflake", "databricks")}
            if explain:
                out.answer = self.answer(question, chosen)
        return out

    def answer(self, question: str, chosen: Candidate) -> str:
        res = chosen.result
        table = "\n".join([" | ".join(res.columns)] + [" | ".join(map(str, r)) for r in res.rows[:30]])
        msg = f"Question: {question}\n\nSQL result ({len(res.rows)} rows):\n{table}"
        try:
            return self.answer_client.complete(ANSWER_INSTRUCTIONS, msg, max_tokens=200).text.strip()
        except Exception as e:  # the answer sentence is optional; the SQL result is the answer of record
            return f"(no summary: {e})"
