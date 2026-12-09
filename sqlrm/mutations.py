"""Rule-based corruptions of a correct query, applied to the parsed syntax tree.

Every mutation returns zero or more corrupted copies. The dataset builder later runs
each copy against the databases and throws away any that still return the right
answer, so a mutation never has to be "always wrong" on its own.

Categories follow the assignment's failure patterns:
  filters      missing filters (plus wrong extra filters and off-by-one boundaries)
  aggregation  wrong aggregation (plus wrong column, grouping, DISTINCT, integer division)
  unsafe       unsafe patterns (SELECT *, cartesian joins)
  joins        misjoined tables (wrong key, INNER instead of LEFT, fan-out joins)
  ordering     wrong or missing ORDER BY on top-k questions

Several mutations make the query LONGER (extra_filter, fanout_join, wrong_column).
Without them nearly every broken query would be shorter than the correct one, and a
reward model could score well just by preferring longer SQL.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

import sqlglot
from sqlglot import exp

from .schema import ID_COLUMNS


@dataclass(frozen=True)
class Variant:
    failure_type: str
    category: str
    sql: str


def _own_tables(sel: exp.Select) -> dict[str, str]:
    """alias -> table name, for the tables in this SELECT's own FROM and JOINs."""
    out = {}
    frm = sel.args.get("from_")
    sources = ([frm.this] if frm else []) + [j.this for j in sel.args.get("joins") or []]
    for s in sources:
        if isinstance(s, exp.Table):
            out[s.alias_or_name] = s.name
    return out


def _owned(node: exp.Expression, sel: exp.Select) -> bool:
    return node.find_ancestor(exp.Select) is sel


def _conjuncts(cond: exp.Expression) -> list[exp.Expression]:
    return list(cond.flatten()) if isinstance(cond, exp.And) else [cond]


NATURAL_ALIAS = {"orders": "o", "order_items": "oi", "products": "p", "categories": "cat", "customers": "c"}


def _free_alias(table: str, sel: exp.Select) -> str:
    """The alias correct queries use for this table, so added joins don't look machine-made."""
    taken = set(_own_tables(sel))
    alias = NATURAL_ALIAS[table]
    while alias in taken:
        alias += "x"
    return alias


def _add_conditions(sel: exp.Select, extra: list[exp.Expression]) -> exp.Select:
    """AND extra conditions into WHERE as one flat list, with no wrapping parentheses."""
    new = sel.copy()
    where = new.args.get("where")
    conj = [c.copy() for c in _conjuncts(where.this)] if where is not None else []
    new.set("where", exp.Where(this=exp.and_(*conj, *[e.copy() for e in extra])))
    return new


def _aggs(sel: exp.Select) -> list[exp.AggFunc]:
    scope = list(sel.expressions) + ([sel.args["having"]] if sel.args.get("having") else [])
    return [a for e in scope for a in e.find_all(exp.AggFunc) if _owned(a, sel)]


# ---------------------------------------------------------------- filters

def missing_filter(sel: exp.Select) -> list[exp.Select]:
    where = sel.args.get("where")
    if where is None:
        return []
    conj = _conjuncts(where.this)
    groups: dict[str, list[int]] = {}
    for i, c in enumerate(conj):
        col = next(c.find_all(exp.Column), None)
        groups.setdefault(col.sql() if col else c.sql(), []).append(i)
    out = []
    for idxs in groups.values():
        new = sel.copy()
        rest = [c.copy() for i, c in enumerate(conj) if i not in idxs]
        new.set("where", exp.Where(this=exp.and_(*rest)) if rest else None)
        out.append(new)
    return out


EXTRA_FILTERS = {
    "orders": [("status", "'completed'"), ("channel", "'web'")],
    "products": [("is_active", "1")],
    "customers": [("segment", "'consumer'")],
}


def extra_filter(sel: exp.Select) -> list[exp.Select]:
    where = sel.args.get("where")
    used = {c.name for c in where.find_all(exp.Column)} if where is not None else set()
    used |= {c.name for c in sel.find_all(exp.Column) if c.find_ancestor(exp.Case)}
    out = []
    for alias, table in _own_tables(sel).items():
        for col, literal in EXTRA_FILTERS.get(table, []):
            if col not in used:
                pred = sqlglot.parse_one(f"{alias}.{col} = {literal}", read="sqlite")
                out.append(_add_conditions(sel, [pred]))
    return out


def boundary_off_by_one(sel: exp.Select) -> list[exp.Select]:
    swap = {exp.LT: exp.LTE, exp.LTE: exp.LT, exp.GT: exp.GTE, exp.GTE: exp.GT}
    out = []
    for clause_key in ("where", "having"):
        if sel.args.get(clause_key) is None:
            continue
        n = sum(1 for c in sel.args[clause_key].find_all(*swap) if isinstance(c.expression, exp.Literal))
        for k in range(n):
            new = sel.copy()
            comps = [c for c in new.args[clause_key].find_all(*swap) if isinstance(c.expression, exp.Literal)]
            c = comps[k]
            c.replace(swap[type(c)](this=c.this.copy(), expression=c.expression.copy()))
            out.append(new)
    return out


# ---------------------------------------------------------------- aggregation

def _swap_agg(agg: exp.AggFunc) -> exp.Expression | None:
    arg = agg.this
    if isinstance(agg, exp.Sum) and isinstance(arg, exp.Mul):
        return exp.Sum(this=arg.this.copy())          # SUM(qty * price) -> SUM(qty)
    if isinstance(agg, exp.Count) and isinstance(arg, exp.Distinct):
        return exp.Count(this=arg.expressions[0].copy())  # COUNT(DISTINCT x) -> COUNT(x)
    if isinstance(agg, exp.Avg):
        return exp.Sum(this=arg.copy())
    if isinstance(agg, exp.Sum):
        return exp.Avg(this=arg.copy())
    if isinstance(agg, exp.Max):
        return exp.Min(this=arg.copy())
    if isinstance(agg, exp.Min):
        return exp.Max(this=arg.copy())
    return None


def wrong_aggregation(sel: exp.Select) -> list[exp.Select]:
    out = []
    for k in range(len(_aggs(sel))):
        new = sel.copy()
        agg = _aggs(new)[k]
        repl = _swap_agg(agg)
        if repl is not None:
            agg.replace(repl)
            out.append(new)
    return out


def _strip_literal_factor(e: exp.Expression) -> exp.Expression:
    if isinstance(e, exp.Mul) and isinstance(e.expression, exp.Literal):
        return e.this
    if isinstance(e, exp.Mul) and isinstance(e.this, exp.Literal):
        return e.expression
    return e


def avg_of_rows(sel: exp.Select) -> list[exp.Select]:
    """A per-order or per-unit ratio replaced by a plain AVG over rows."""
    out = []
    divs = [d for e in sel.expressions for d in e.find_all(exp.Div) if _owned(d, sel)]
    for k in range(len(divs)):
        new = sel.copy()
        d = [d for e in new.expressions for d in e.find_all(exp.Div) if _owned(d, new)][k]
        num, den = _strip_literal_factor(d.this), d.expression
        if not isinstance(num, exp.Sum):
            continue
        if isinstance(den, exp.Count) and isinstance(den.this, exp.Distinct):
            d.replace(exp.Avg(this=num.this.copy()))       # SUM(x) / COUNT(DISTINCT id) -> AVG(x)
        elif isinstance(den, exp.Sum) and isinstance(num.this, exp.Mul):
            d.replace(exp.Avg(this=num.this.expression.copy()))  # SUM(q*p) / SUM(q) -> AVG(p)
        else:
            continue
        out.append(new)
    return out


def count_star_with_left_join(sel: exp.Select) -> list[exp.Select]:
    if not any(j.args.get("side") == "LEFT" for j in sel.args.get("joins") or []):
        return []
    new = sel.copy()
    counts = [c for c in _aggs(new) if isinstance(c, exp.Count) and isinstance(c.this, exp.Column)]
    if not counts:
        return []
    counts[0].replace(exp.Count(this=exp.Star()))
    return [new]


def integer_division(sel: exp.Select) -> list[exp.Select]:
    new = sel.copy()
    lits = [l for e in new.expressions for l in e.find_all(exp.Literal)
            if l.is_number and l.this in ("100.0", "1.0") and _owned(l, new)]
    if not lits:
        return []
    for l in lits:
        l.replace(exp.Literal.number(l.this.split(".")[0]))
    return [new]


def wrong_column(sel: exp.Select) -> list[exp.Select]:
    """Use the list price where the charged price is needed (joining products if necessary)."""
    new = sel.copy()
    targets = [c for c in new.find_all(exp.Column) if c.name == "unit_price" and _owned(c, new)]
    if not targets:
        return []
    tables = _own_tables(new)
    p_alias = next((a for a, t in tables.items() if t == "products"), None)
    if p_alias is None:
        oi_alias = next((a for a, t in tables.items() if t == "order_items"), None)
        if oi_alias is None:
            return []
        p_alias = _free_alias("products", new)
        new = new.join(f"products AS {p_alias}", on=f"{p_alias}.product_id = {oi_alias}.product_id",
                       dialect="sqlite", copy=False)
    for c in targets:
        c.replace(exp.column("list_price", table=p_alias))
    return [new]


SIBLINGS = {
    ("customers", "country"): ("customers", "city"),
    ("customers", "city"): ("customers", "country"),
    ("customers", "segment"): ("customers", "country"),
    ("orders", "channel"): ("orders", "status"),
    ("orders", "status"): ("orders", "channel"),
    ("categories", "name"): ("products", "name"),
}


def wrong_group_by(sel: exp.Select) -> list[exp.Select]:
    group = sel.args.get("group")
    if group is None:
        return []
    tables = _own_tables(sel)
    out = []
    for g in [g for g in group.expressions if isinstance(g, exp.Column)]:
        key = (tables.get(g.table), g.name)
        if key not in SIBLINGS:
            continue
        s_table, s_col = SIBLINGS[key]
        s_alias = next((a for a, t in tables.items() if t == s_table), None)
        if s_alias is None:
            continue
        new = sel.copy()
        for c in new.find_all(exp.Column):
            if c.table == g.table and c.name == g.name and _owned(c, new) and not c.find_ancestor(exp.Where):
                c.replace(exp.column(s_col, table=s_alias))
        out.append(new)
    return out


def missing_distinct(sel: exp.Select) -> list[exp.Select]:
    if not sel.args.get("distinct"):
        return []
    new = sel.copy()
    new.set("distinct", None)
    return [new]


# ---------------------------------------------------------------- unsafe

def select_star(sel: exp.Select) -> list[exp.Select]:
    new = sel.copy()
    new.set("expressions", [exp.Star()])
    for key in ("group", "having", "order", "distinct"):
        new.set(key, None)
    return [new]


def cross_join(sel: exp.Select) -> list[exp.Select]:
    out = []
    for i, j in enumerate(sel.args.get("joins") or []):
        if j.args.get("on") is None:
            continue
        new = sel.copy()
        nj = new.args["joins"][i]
        nj.set("on", None)
        nj.set("side", None)
        nj.set("kind", "CROSS")
        out.append(new)
    return out


# ---------------------------------------------------------------- joins

def _column_eqs(on: exp.Expression) -> list[exp.EQ]:
    return [e for e in on.find_all(exp.EQ)
            if isinstance(e.this, exp.Column) and isinstance(e.expression, exp.Column)]


def misjoin(sel: exp.Select) -> list[exp.Select]:
    """Join on the wrong key, e.g. oi.order_item_id = o.order_id."""
    tables = _own_tables(sel)
    out = []
    for i, j in enumerate(sel.args.get("joins") or []):
        on = j.args.get("on")
        eqs = _column_eqs(on) if on is not None else []
        if not eqs:
            continue
        joined = j.this.alias_or_name
        sides = sorted([eqs[0].this, eqs[0].expression], key=lambda c: c.table != joined)
        for col in sides:
            alts = [c for c in ID_COLUMNS.get(tables.get(col.table, ""), []) if c != col.name]
            for alt in alts:
                new = sel.copy()
                eq = _column_eqs(new.args["joins"][i].args["on"])[0]
                target = eq.this if eq.this.sql() == col.sql() else eq.expression
                target.replace(exp.column(alt, table=col.table))
                out.append(new)
            if alts:
                break
    return out


def inner_join_drops_rows(sel: exp.Select) -> list[exp.Select]:
    out = []
    for i, j in enumerate(sel.args.get("joins") or []):
        if j.args.get("side") == "LEFT":
            new = sel.copy()
            new.args["joins"][i].set("side", None)
            out.append(new)
    return out


def left_join_filter_in_where(sel: exp.Select) -> list[exp.Select]:
    """Move a LEFT JOIN's extra ON conditions into WHERE, which silently turns it into an INNER join."""
    out = []
    for i, j in enumerate(sel.args.get("joins") or []):
        on = j.args.get("on")
        if j.args.get("side") != "LEFT" or on is None:
            continue
        conj = _conjuncts(on)
        keep = [c for c in conj if isinstance(c, exp.EQ) and c in _column_eqs(on)]
        move = [c for c in conj if c not in keep]
        if not keep or not move:
            continue
        new = _add_conditions(sel, move)
        new.args["joins"][i].set("on", exp.and_(*[c.copy() for c in keep]))
        out.append(new)
    return out


FANOUT = {  # parent table -> (child table, join key)
    "customers": ("orders", "customer_id"),
    "orders": ("order_items", "order_id"),
    "products": ("order_items", "product_id"),
    "categories": ("products", "category_id"),
}


def fanout_join(sel: exp.Select) -> list[exp.Select]:
    """Join an unneeded one-to-many table, which duplicates rows and inflates counts and sums."""
    tables = _own_tables(sel)
    present = set(tables.values())
    out = []
    for alias, table in tables.items():
        if table not in FANOUT:
            continue
        child, key = FANOUT[table]
        if child in present:
            continue
        c_alias = _free_alias(child, sel)
        out.append(sel.join(f"{child} AS {c_alias}", on=f"{c_alias}.{key} = {alias}.{key}",
                            dialect="sqlite", copy=True))
    return out


# ---------------------------------------------------------------- ordering

def wrong_sort_direction(sel: exp.Select) -> list[exp.Select]:
    if sel.args.get("order") is None or sel.args.get("limit") is None:
        return []
    new = sel.copy()
    first = new.args["order"].expressions[0]
    if first.args.get("desc"):
        first.set("desc", None)          # plain "ORDER BY x", as a person would write it
        first.set("nulls_first", True)   # SQLite's default for ascending, so nothing extra renders
    else:
        first.set("desc", True)
        first.set("nulls_first", False)
    return [new]


def missing_order_by(sel: exp.Select) -> list[exp.Select]:
    if sel.args.get("order") is None or sel.args.get("limit") is None:
        return []
    new = sel.copy()
    new.set("order", None)
    return [new]


MUTATIONS: list[tuple[str, str, Callable[[exp.Select], list[exp.Select]]]] = [
    ("missing_filter", "filters", missing_filter),
    ("extra_filter", "filters", extra_filter),
    ("boundary_off_by_one", "filters", boundary_off_by_one),
    ("wrong_aggregation", "aggregation", wrong_aggregation),
    ("avg_of_rows", "aggregation", avg_of_rows),
    ("count_star_with_left_join", "aggregation", count_star_with_left_join),
    ("integer_division", "aggregation", integer_division),
    ("wrong_column", "aggregation", wrong_column),
    ("wrong_group_by", "aggregation", wrong_group_by),
    ("missing_distinct", "aggregation", missing_distinct),
    ("select_star", "unsafe", select_star),
    ("cross_join", "unsafe", cross_join),
    ("misjoin", "joins", misjoin),
    ("inner_join_drops_rows", "joins", inner_join_drops_rows),
    ("left_join_filter_in_where", "joins", left_join_filter_in_where),
    ("fanout_join", "joins", fanout_join),
    ("wrong_sort_direction", "ordering", wrong_sort_direction),
    ("missing_order_by", "ordering", missing_order_by),
]

CATEGORIES = sorted({c for _, c, _ in MUTATIONS})


def _apply_to_each_select(tree: exp.Expression, fn) -> Iterator[exp.Expression]:
    n = len(list(tree.find_all(exp.Select)))
    for i in range(n):
        target = list(tree.find_all(exp.Select))[i]
        for replacement in fn(target.copy()):
            if target is tree:
                yield replacement
                continue
            t = tree.copy()
            list(t.find_all(exp.Select))[i].replace(replacement)
            yield t


def generate_variants(gold_sql: str) -> list[Variant]:
    """All distinct corrupted versions of gold_sql, in canonical SQLite rendering."""
    tree = sqlglot.parse_one(gold_sql, read="sqlite")
    gold = tree.sql(dialect="sqlite")
    seen = {gold}
    out = []
    for failure_type, category, fn in MUTATIONS:
        for t in _apply_to_each_select(tree, fn):
            sql = t.sql(dialect="sqlite")
            if sql not in seen:
                seen.add(sql)
                out.append(Variant(failure_type, category, sql))
    return out
