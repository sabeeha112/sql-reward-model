import sqlite3

from sqlrm.db import build_db, execute


def _fingerprint(path):
    conn = sqlite3.connect(path)
    out = conn.execute(
        "SELECT (SELECT COUNT(*) FROM orders), (SELECT COUNT(*) FROM order_items), "
        "(SELECT ROUND(SUM(quantity * unit_price), 2) FROM order_items)"
    ).fetchone()
    conn.close()
    return out


def test_same_seed_same_data(tmp_path):
    a = build_db(tmp_path / "a.sqlite", seed=0)
    b = build_db(tmp_path / "b.sqlite", seed=0)
    c = build_db(tmp_path / "c.sqlite", seed=1)
    assert _fingerprint(a) == _fingerprint(b)
    assert _fingerprint(a) != _fingerprint(c)


def test_connection_is_read_only(tmp_path):
    db = build_db(tmp_path / "shop.sqlite", seed=0)
    for sql in ["DELETE FROM orders", "DROP TABLE orders", "UPDATE products SET list_price = 0"]:
        result = execute(db, sql)
        assert not result.ok
    assert execute(db, "SELECT COUNT(*) FROM orders").rows[0][0] > 0


def test_runaway_query_times_out(tmp_path):
    db = build_db(tmp_path / "shop.sqlite", seed=0)
    result = execute(db, "SELECT COUNT(*) FROM order_items a CROSS JOIN order_items b", timeout_s=0.05)
    assert not result.ok and result.timed_out


def test_row_cap(tmp_path):
    db = build_db(tmp_path / "shop.sqlite", seed=0)
    result = execute(db, "SELECT * FROM order_items", max_rows=10)
    assert result.ok and result.truncated and len(result.rows) == 10


def test_multiple_statements_rejected(tmp_path):
    db = build_db(tmp_path / "shop.sqlite", seed=0)
    assert not execute(db, "SELECT 1; SELECT 2").ok


def test_parallel_queries_do_not_deadlock(tmp_path):
    """Many threads querying at once, each with its own timeout, must all finish."""
    from concurrent.futures import ThreadPoolExecutor

    db = build_db(tmp_path / "shop.sqlite", seed=0)
    slow = "SELECT COUNT(*) FROM order_items a CROSS JOIN order_items b"
    fast = "SELECT COUNT(*) FROM orders"
    jobs = [(slow, 0.2) if i % 3 == 0 else (fast, 2.0) for i in range(48)]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda j: execute(db, j[0], timeout_s=j[1]), jobs))
    assert all(r.timed_out for (sql, _), r in zip(jobs, results) if sql == slow)
    assert all(r.ok for (sql, _), r in zip(jobs, results) if sql == fast)
