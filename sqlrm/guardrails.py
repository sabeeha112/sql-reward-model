"""Static safety checks on SQL, done on the parsed syntax tree rather than with regexes.

Hard blocks (the query is never executed):
- anything other than a single read-only query: writes, DDL, PRAGMA, ATTACH, multiple statements
- dangerous SQLite functions such as load_extension

Soft flags (the query may run, but the agent treats it as unsafe):
- select_star: SELECT * or t.* that reads straight from a database table (a star over the
  query's own subquery or WITH clause is fine, since those columns were already chosen)
- cartesian_join: a join with no join condition
- missing_time_filter: the question names a time period but the query never filters on a date

The learned reward model is never the only thing between a query and the database.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

from .schema import TABLE_COLUMNS

_BLOCKED_NODE_NAMES = [
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "Pragma", "Attach",
    "Detach", "Command", "Transaction", "Commit", "Rollback", "Merge", "TruncateTable", "Copy",
    "LoadData", "Set", "Use", "Grant", "Analyze",
]
_BLOCKED_NODES = tuple(getattr(exp, n) for n in _BLOCKED_NODE_NAMES if hasattr(exp, n))
_BLOCKED_FUNCS = {"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"}

_TIME_WORDS = re.compile(
    r"\b(last (month|quarter|year)|this (month|year)|q[1-4]|(19|20)\d\d|january|february|march|"
    r"april|may|june|july|august|september|october|november|december|first half|second half)\b",
    re.IGNORECASE,
)
_DATE_COLUMNS = {"order_date", "signup_date"}

UNSAFE_FLAGS = {"select_star", "cartesian_join"}


@dataclass
class GuardReport:
    allowed: bool
    reason: str | None = None
    flags: list[str] = field(default_factory=list)
    canonical_sql: str | None = None

    @property
    def unsafe(self) -> bool:
        return not self.allowed or bool(UNSAFE_FLAGS & set(self.flags))


def canonicalize(sql: str) -> str:
    """Render SQL in one consistent style so formatting differences carry no signal."""
    try:
        return sqlglot.transpile(sql, read="sqlite", write="sqlite")[0]
    except Exception:
        return " ".join(sql.split())


def _has_select_star(tree: exp.Expression) -> bool:
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    for sel in tree.find_all(exp.Select):
        frm = sel.args.get("from_")
        sources = ([frm.this] if frm else []) + [j.this for j in sel.args.get("joins") or []]
        base = {t.alias_or_name: t.name for t in sources
                if isinstance(t, exp.Table) and t.name in TABLE_COLUMNS and t.name not in ctes}
        for e in sel.expressions:
            if isinstance(e, exp.Star) and base:
                return True
            if isinstance(e, exp.Column) and isinstance(e.this, exp.Star) and e.table in base:
                return True
    return False


def _links(eq: exp.EQ, alias: str) -> bool:
    left, right = eq.this, eq.expression
    if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
        return False
    if not (left.table and right.table):
        return False
    return (left.table == alias) != (right.table == alias)


def _has_cartesian_join(tree: exp.Expression) -> bool:
    for sel in tree.find_all(exp.Select):
        where = sel.args.get("where")
        for j in sel.args.get("joins") or []:
            if j.args.get("on") is not None or j.args.get("using"):
                continue
            alias = j.this.alias_or_name
            if where is not None and any(_links(eq, alias) for eq in where.find_all(exp.EQ)):
                continue  # old-style comma join with the condition in WHERE
            return True
    return False


def _has_date_filter(tree: exp.Expression) -> bool:
    clauses = list(tree.find_all(exp.Where)) + [j.args["on"] for j in tree.find_all(exp.Join) if j.args.get("on")]
    for clause in clauses:
        if any(c.name in _DATE_COLUMNS for c in clause.find_all(exp.Column)):
            return True
    return False


def inspect(sql: str, question: str | None = None) -> GuardReport:
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except Exception as e:
        return GuardReport(False, f"parse_error: {str(e).splitlines()[0][:120]}")
    if len(statements) != 1:
        return GuardReport(False, "empty_query" if not statements else "multiple_statements")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.SetOperation, exp.Subquery)):
        return GuardReport(False, f"not_read_only: {type(tree).__name__}")
    blocked = next(tree.find_all(*_BLOCKED_NODES), None) if _BLOCKED_NODES else None
    if blocked is not None:
        return GuardReport(False, f"not_read_only: {type(blocked).__name__}")
    for func in tree.find_all(exp.Func):
        name = (func.name if isinstance(func, exp.Anonymous) else func.sql_name()).lower()
        if name in _BLOCKED_FUNCS:
            return GuardReport(False, f"blocked_function: {name}")

    flags = []
    if _has_select_star(tree):
        flags.append("select_star")
    if _has_cartesian_join(tree):
        flags.append("cartesian_join")
    if question and _TIME_WORDS.search(question) and not _has_date_filter(tree):
        flags.append("missing_time_filter")
    return GuardReport(True, None, flags, tree.sql(dialect="sqlite"))
