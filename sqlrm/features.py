"""Hand-built features of a (question, SQL) pair, for the logistic-regression baseline.

The features mirror the failure patterns the dataset generator injects, so they should
do very well on the synthetic test set. Whether they carry over to Claude's real
mistakes is the more interesting question, and run_evals.py measures it.
"""
from __future__ import annotations

import re
from functools import lru_cache

import sqlglot
from sqlglot import exp

from .guardrails import _TIME_WORDS, _has_date_filter, inspect
from .schema import CATEGORIES, CHANNELS, CITIES, COUNTRIES, PRODUCTS, SEGMENTS, STATUSES

_DATE_COLS = {"order_date", "signup_date"}
_DATE_LIT = re.compile(r"^\d{4}-\d{2}(-\d{2})?$")
_VOCAB = sorted({v.lower() for v in [*CATEGORIES, *COUNTRIES, *CITIES, *CHANNELS, *SEGMENTS, *STATUSES,
                                     *(p[0] for p in PRODUCTS)]})

_REVENUE_Q = re.compile(r"\b(revenue|sales|spen[dt]|aov|order value|best-selling|worst-selling)\b")
_COMPLETED_Q = re.compile(r"\b(revenue|sales|spen[dt]|aov|order value|units?|quantity|sold|sell|discount|"
                          r"price paid|selling price|paying|best-selling|worst-selling|completed)\b")
_AVG_Q = re.compile(r"\b(average|avg|aov|on average)\b")
_PER_ENTITY_AVG_Q = re.compile(r"order value|aov|paying customer|units (are )?in a|per completed order|"
                               r"per unit|price paid|selling price|average spend")
_RATIO_Q = re.compile(r"\b(percentage|percent|share|rate)\b|%")
_ABSENCE_Q = re.compile(r"\b(never|no orders|with no|without|did not|didn't|not sell|no completed|zero|"
                        r"including|include)\b")
_TOP_Q = re.compile(r"\b(top|most|highest|best|priciest|most expensive)\b")
_BOTTOM_Q = re.compile(r"\b(lowest|worst|least|fewest|cheapest)\b")
_NUM_Q = re.compile(r"(?<![\w-])(\d+)(?![\w-])")
_SERIES_Q = re.compile(r"monthly|each month|for each month")
_ACTIVE_Q = re.compile(r"\b(active|discontinued|currently)\b")
_LIST_PRICE_Q = re.compile(r"list price|discount|priciest|expensive")

# What each GROUP BY target must be backed by in the question.
GROUP_KEYWORDS = {
    ("categories", "name"): r"categor",
    ("products", "name"): r"\bproducts?\b(?!\s+categor)",
    ("customers", "country"): r"countr",
    ("customers", "city"): r"\bcit(y|ies)\b",
    ("orders", "channel"): r"channel",
    ("customers", "segment"): r"segment|business and consumer",
    ("orders", "status"): r"status",
    ("customers", "name"): r"customer",
    ("customers", "customer_id"): r"customer",
    ("orders", "customer_id"): r"customer",
    ("orders", "order_id"): r"order",
    "month": r"month",
}
GROUP_CUES = {
    "category": ("categories", "name"), "country": ("customers", "country"), "city": ("customers", "city"),
    "channel": ("orders", "channel"), "segment": ("customers", "segment"), "status": ("orders", "status"),
}

FEATURE_NAMES = [
    "parse_error", "select_star", "cartesian_join", "n_joins", "n_left_joins", "has_group", "has_order",
    "has_limit", "has_distinct", "has_having", "has_subquery", "has_window", "n_chars",
    "time_q_no_date_filter", "date_filter_without_time_q", "date_gte", "date_gt", "date_lt", "date_lte",
    "date_between", "completed_filter", "completed_q_without_completed", "completed_without_q",
    "unrequested_literal", "missing_entity", "q_number_missing", "active_filter_without_q",
    "revenue_expr", "revenue_q_no_revenue_expr", "list_price_without_q", "avg_func",
    "avg_q_without_avg_or_div", "avg_func_for_per_entity_q", "count_distinct", "count_star_with_left_join",
    "ratio_q_without_div", "int_literal_factor", "float_literal_factor", "join_key_mismatch", "unused_join",
    "left_join_filtered_in_where", "absence_q_without_left_or_not_in", "group_mismatch", "group_cue_missing",
    "top_q_ascending", "bottom_q_descending", "limit_without_order", "series_q_no_order",
]


def _conjuncts(cond: exp.Expression | None) -> list[exp.Expression]:
    if cond is None:
        return []
    return list(cond.flatten()) if isinstance(cond, exp.And) else [cond]


def _group_key(e: exp.Expression, alias_map: dict[str, str]):
    if isinstance(e, exp.Column):
        if not e.table and e.name == "month":
            return "month"
        return alias_map.get(e.table), e.name
    if any(c.name in _DATE_COLS for c in e.find_all(exp.Column)):
        return "month"
    return None


def featurize(question: str, sql: str) -> dict[str, float]:
    q = question.lower()
    f = dict.fromkeys(FEATURE_NAMES, 0.0)
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        f["parse_error"] = 1.0
        return f
    if tree is None:
        f["parse_error"] = 1.0
        return f

    report = inspect(sql, question)
    if not report.allowed:
        f["parse_error"] = 1.0
    f["select_star"] = float("select_star" in report.flags)
    f["cartesian_join"] = float("cartesian_join" in report.flags)

    alias_map = {t.alias_or_name: t.name for t in tree.find_all(exp.Table)}
    joins = list(tree.find_all(exp.Join))
    columns = list(tree.find_all(exp.Column))
    literals = list(tree.find_all(exp.Literal))
    selects = list(tree.find_all(exp.Select))
    top = tree if isinstance(tree, exp.Select) else (selects[0] if selects else None)
    order = top.args.get("order") if top is not None else None
    has_limit = top is not None and top.args.get("limit") is not None

    f["n_joins"] = float(len(joins))
    f["n_left_joins"] = float(sum(j.args.get("side") == "LEFT" for j in joins))
    f["has_group"] = float(tree.find(exp.Group) is not None)
    f["has_order"] = float(order is not None)
    f["has_limit"] = float(has_limit)
    f["has_distinct"] = float(any(s.args.get("distinct") for s in selects))
    f["has_having"] = float(tree.find(exp.Having) is not None)
    f["has_subquery"] = float(len(selects) > 1)
    f["has_window"] = float(tree.find(exp.Window) is not None)
    f["n_chars"] = len(sql) / 100

    # time filters and date boundaries
    time_q = bool(_TIME_WORDS.search(question))
    date_filter = _has_date_filter(tree)
    f["time_q_no_date_filter"] = float(time_q and not date_filter)
    f["date_filter_without_time_q"] = float(date_filter and not time_q)
    for node in tree.find_all(exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between):
        if isinstance(node.this, exp.Column) and node.this.name in _DATE_COLS:
            f["date_" + {"GT": "gt", "GTE": "gte", "LT": "lt", "LTE": "lte", "Between": "between"}[type(node).__name__]] += 1

    # literals: statuses, entities, numbers
    strings = [l.this for l in literals if l.is_string]
    words = [s.lower() for s in strings if not _DATE_LIT.match(s)]
    numbers = {l.this.split(".")[0] for l in literals if l.is_number}
    completed = "completed" in words
    f["completed_filter"] = float(completed)
    f["completed_q_without_completed"] = float(bool(_COMPLETED_Q.search(q)) and not completed)
    f["completed_without_q"] = float(completed and not _COMPLETED_Q.search(q))
    f["unrequested_literal"] = float(sum(1 for w in words if w not in q and w != "completed"))
    f["missing_entity"] = float(sum(1 for v in _VOCAB if re.search(rf"\b{re.escape(v)}\b", q) and v not in words))
    q_numbers = {n for n in _NUM_Q.findall(q) if not 1900 <= int(n) <= 2100}
    f["q_number_missing"] = float(len(q_numbers - numbers))
    where_cols = {c.name for w in tree.find_all(exp.Where) for c in w.find_all(exp.Column)}
    f["active_filter_without_q"] = float("is_active" in where_cols and not _ACTIVE_Q.search(q))

    # aggregation
    sums = list(tree.find_all(exp.Sum))
    revenue_expr = any(isinstance(s.this, exp.Mul) and {"quantity", "unit_price"} <= {c.name for c in s.this.find_all(exp.Column)}
                       for s in sums)
    has_avg = tree.find(exp.Avg) is not None
    has_div = tree.find(exp.Div) is not None
    counts = list(tree.find_all(exp.Count))
    f["revenue_expr"] = float(revenue_expr)
    f["revenue_q_no_revenue_expr"] = float(bool(_REVENUE_Q.search(q)) and not revenue_expr)
    f["list_price_without_q"] = float(any(c.name == "list_price" for c in columns) and not _LIST_PRICE_Q.search(q))
    f["avg_func"] = float(has_avg)
    f["avg_q_without_avg_or_div"] = float(bool(_AVG_Q.search(q)) and not (has_avg or has_div))
    f["avg_func_for_per_entity_q"] = float(has_avg and bool(_PER_ENTITY_AVG_Q.search(q)))
    f["count_distinct"] = float(any(isinstance(c.this, exp.Distinct) for c in counts))
    has_left = f["n_left_joins"] > 0
    f["count_star_with_left_join"] = float(has_left and any(isinstance(c.this, exp.Star) for c in counts))
    f["ratio_q_without_div"] = float(bool(_RATIO_Q.search(q)) and not has_div)
    for l in literals:
        if l.is_number and isinstance(l.parent, exp.Mul):
            if l.this in ("100", "1"):
                f["int_literal_factor"] = 1.0
            elif l.this in ("100.0", "1.0"):
                f["float_literal_factor"] = 1.0

    # joins
    for j in joins:
        on = j.args.get("on")
        if on is not None:
            for eq in on.find_all(exp.EQ):
                if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Column) \
                        and eq.this.name != eq.expression.name:
                    f["join_key_mismatch"] += 1
        alias = j.this.alias_or_name
        if not any(c.table == alias and c.find_ancestor(exp.Join) is not j for c in columns):
            f["unused_join"] += 1
        if j.args.get("side") == "LEFT":
            for w in tree.find_all(exp.Where):
                for cond in _conjuncts(w.this):
                    if not isinstance(cond, exp.Is) and any(c.table == alias for c in cond.find_all(exp.Column)):
                        f["left_join_filtered_in_where"] += 1
    not_in = any(isinstance(n.this, exp.In) for n in tree.find_all(exp.Not)) or tree.find(exp.Exists) is not None
    f["absence_q_without_left_or_not_in"] = float(bool(_ABSENCE_Q.search(q)) and not (has_left or not_in))

    # grouping
    keys = {k for g in tree.find_all(exp.Group) for e in g.expressions if (k := _group_key(e, alias_map)) is not None}
    for k in keys:
        pattern = GROUP_KEYWORDS.get(k)
        if pattern and not re.search(pattern, q):
            f["group_mismatch"] += 1
    for cue, key in GROUP_CUES.items():
        if re.search(rf"\b(by|per|each|every)\s+((customer|sales|product)\s+)?{cue}", q) and key not in keys:
            f["group_cue_missing"] += 1
    if _SERIES_Q.search(q) and "month" not in keys:
        f["group_cue_missing"] += 1

    # ordering
    if order is not None and order.expressions:
        first_desc = bool(order.expressions[0].args.get("desc"))
        f["top_q_ascending"] = float(bool(_TOP_Q.search(q)) and has_limit and not first_desc)
        f["bottom_q_descending"] = float(bool(_BOTTOM_Q.search(q)) and first_desc)
    f["limit_without_order"] = float(has_limit and order is None)
    f["series_q_no_order"] = float(bool(_SERIES_Q.search(q)) and order is None)
    return f


@lru_cache(maxsize=200_000)
def vector(question: str, sql: str) -> tuple[float, ...]:
    f = featurize(question, sql)
    return tuple(f[k] for k in FEATURE_NAMES)
