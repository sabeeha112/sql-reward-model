"""Build the seeded toy shop databases and run SQL against them safely.

Safety comes from three layers, none of which trusts the query:
1. The connection is opened read-only (``mode=ro``) with ``PRAGMA query_only``.
2. A progress handler aborts any query that runs longer than the timeout.
3. At most ``max_rows`` rows are fetched.
"""
from __future__ import annotations

import random
import threading
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .config import DB_SEEDS, EXEC_TIMEOUT_S, MAX_ROWS, ORDERS_START, SIGNUPS_START, TODAY, db_path
from .schema import CATEGORIES, CHANNELS, LOCATIONS, PRODUCTS, SCHEMA_DDL

FIRST_NAMES = [
    "Aisha", "Ben", "Carla", "Dev", "Elena", "Farid", "Grace", "Hugo", "Ines", "Jonas",
    "Keiko", "Liam", "Maya", "Nikhil", "Olga", "Pablo", "Quinn", "Rosa", "Sam", "Tara",
    "Umar", "Vera", "Wes", "Ximena", "Yusuf", "Zoe", "Anil", "Bea", "Chen", "Dana",
    "Emil", "Fatima", "Gabe", "Hana", "Ivan", "Julia", "Kofi", "Lena", "Mateo", "Nora",
]
LAST_NAMES = [
    "Adams", "Brown", "Costa", "Dubois", "Evans", "Fischer", "Garcia", "Hughes", "Ito", "Jensen",
    "Khan", "Lopez", "Martin", "Nguyen", "Okafor", "Patel", "Quintero", "Rossi", "Schmidt", "Tanaka",
    "Usman", "Vargas", "Weber", "Xu", "Yilmaz", "Zimmer", "Alvarez", "Becker", "Clarke", "Diaz",
    "Eriksen", "Ferreira", "Gupta", "Hall", "Iqbal", "Jones", "Kim", "Larsen", "Moreau", "Novak",
]

N_CUSTOMERS = 300
SHARE_CUSTOMERS_WITHOUT_ORDERS = 0.12
N_NEVER_SOLD_PRODUCTS = 4
DISCONTINUED_SALES_END = date(2025, 1, 1)  # discontinued products stopped selling at this date


def _rand_date(rng: random.Random, start: date, end: date) -> date:
    """Uniform date in [start, end)."""
    return start + timedelta(days=rng.randrange((end - start).days))


def build_db(path: Path, seed: int) -> Path:
    """Create one copy of the shop database. Same seed, same data."""
    rng = random.Random(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA_DDL)

    conn.executemany(
        "INSERT INTO categories VALUES (?, ?)",
        [(i + 1, name) for i, name in enumerate(CATEGORIES)],
    )
    cat_id = {name: i + 1 for i, name in enumerate(CATEGORIES)}

    products = []
    for pid, (name, cat, base) in enumerate(PRODUCTS, start=1):
        price = round(base * rng.uniform(0.8, 1.2), 2)
        is_active = 0 if rng.random() < 0.15 else 1
        products.append((pid, name, cat_id[cat], price, is_active))
    conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products)
    never_sold = set(rng.sample([p[0] for p in products], N_NEVER_SOLD_PRODUCTS))
    price_of = {p[0]: p[3] for p in products}
    active = {p[0]: p[4] for p in products}

    names = rng.sample([f"{f} {l}" for f in FIRST_NAMES for l in LAST_NAMES], N_CUSTOMERS)
    customers = []
    for cid, name in enumerate(names, start=1):
        city, country = rng.choice(LOCATIONS)
        segment = "business" if rng.random() < 0.3 else "consumer"
        signup = _rand_date(rng, SIGNUPS_START, TODAY - timedelta(days=5))
        email = f"{name.lower().replace(' ', '.')}{cid}@example.com"
        customers.append((cid, name, email, city, country, segment, signup.isoformat()))
    conn.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?, ?)", customers)

    raw_orders = []
    for cid, *_rest, signup_iso in customers:
        if rng.random() < SHARE_CUSTOMERS_WITHOUT_ORDERS:
            continue
        start = max(date.fromisoformat(signup_iso), ORDERS_START)
        for _ in range(rng.randint(1, 25)):
            d = _rand_date(rng, start, TODAY)
            status = rng.choices(["completed", "cancelled", "returned", "pending"], [80, 8, 7, 5])[0]
            if status == "pending" and (TODAY - d).days > 14:
                status = "completed"
            channel = rng.choices(CHANNELS, [55, 30, 15])[0]
            raw_orders.append((d, cid, status, channel))
    raw_orders.sort()

    orders, items = [], []
    item_id = 1
    for oid, (d, cid, status, channel) in enumerate(raw_orders, start=1):
        orders.append((oid, cid, d.isoformat(), status, channel))
        sellable = [
            pid for pid in price_of
            if pid not in never_sold and (active[pid] or d < DISCONTINUED_SALES_END)
        ]
        n_items = rng.choices([1, 2, 3, 4], [45, 30, 15, 10])[0]
        for pid in rng.sample(sellable, n_items):
            qty = rng.choices([1, 2, 3, 4, 5], [50, 25, 12, 8, 5])[0]
            discount = rng.choices([1.0, 0.9, 0.75], [70, 20, 10])[0]
            items.append((item_id, oid, pid, qty, round(price_of[pid] * discount, 2)))
            item_id += 1
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", orders)
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", items)
    conn.commit()
    conn.close()
    return path


def ensure_dbs(rebuild: bool = False) -> list[Path]:
    """Build any missing database copies and return their paths in seed order."""
    paths = []
    for seed in DB_SEEDS:
        p = db_path(seed)
        if rebuild or not p.exists():
            build_db(p, seed)
        paths.append(p)
    return paths


_local = threading.local()


def connect_readonly(path: str) -> sqlite3.Connection:
    """One read-only connection per thread and database file.

    Connections are never shared across threads. A shared connection deadlocked: one
    thread held SQLite's lock waiting for Python's interpreter lock while another held
    the interpreter lock waiting for SQLite's. It also let one thread's timeout handler
    replace another's.
    """
    conns = getattr(_local, "conns", None)
    if conns is None:
        conns = _local.conns = {}
    conn = conns.get(path)
    if conn is None:
        uri = f"{Path(path).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.execute("PRAGMA query_only = ON")
        conns[path] = conn
    return conn


@dataclass
class ExecResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    error: str | None = None
    timed_out: bool = False
    truncated: bool = False
    elapsed_ms: float = 0.0

    @property
    def non_empty(self) -> bool:
        """True if at least one returned value is not NULL."""
        return any(v is not None for row in self.rows for v in row)


def execute(path: Path | str, sql: str, timeout_s: float = EXEC_TIMEOUT_S, max_rows: int = MAX_ROWS) -> ExecResult:
    conn = connect_readonly(str(path))
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    start = time.monotonic()
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(max_rows + 1)
        columns = [d[0] for d in cur.description or []]
        truncated = len(rows) > max_rows
        return ExecResult(True, columns, rows[:max_rows], truncated=truncated,
                          elapsed_ms=(time.monotonic() - start) * 1000)
    except sqlite3.Error as e:
        timed_out = "interrupted" in str(e).lower()
        return ExecResult(False, error=f"{type(e).__name__}: {e}", timed_out=timed_out,
                          elapsed_ms=(time.monotonic() - start) * 1000)
    except Exception as e:  # e.g. ProgrammingError for multiple statements, Warning
        return ExecResult(False, error=f"{type(e).__name__}: {e}",
                          elapsed_ms=(time.monotonic() - start) * 1000)
    finally:
        conn.set_progress_handler(None, 0)
