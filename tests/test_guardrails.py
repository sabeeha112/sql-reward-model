import pytest

from sqlrm.guardrails import inspect


@pytest.mark.parametrize("sql", [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "UPDATE products SET list_price = 0",
    "INSERT INTO categories VALUES (99, 'x')",
    "PRAGMA table_info(orders)",
    "ATTACH 'other.db' AS other",
    "SELECT 1; DROP TABLE orders",
    "SELECT load_extension('evil')",
    "SELEC name FRM customers",
])
def test_blocked(sql):
    assert not inspect(sql).allowed


@pytest.mark.parametrize("sql", [
    "SELECT COUNT(*) FROM orders",
    "WITH t AS (SELECT customer_id FROM orders) SELECT COUNT(*) FROM t",
    "SELECT name FROM customers UNION SELECT name FROM products",
])
def test_allowed(sql):
    report = inspect(sql)
    assert report.allowed and not report.flags


def test_select_star_flagged_but_count_star_is_not():
    assert "select_star" in inspect("SELECT * FROM orders").flags
    assert "select_star" in inspect("SELECT o.* FROM orders o").flags
    assert "select_star" not in inspect("SELECT COUNT(*) FROM orders").flags
    cte = "WITH t AS (SELECT o.channel, COUNT(*) AS n FROM orders o GROUP BY o.channel) SELECT * FROM t"
    assert "select_star" not in inspect(cte).flags
    assert "select_star" not in inspect("SELECT * FROM (SELECT o.channel FROM orders o) AS x").flags


def test_cartesian_join():
    assert "cartesian_join" in inspect("SELECT COUNT(*) FROM orders o CROSS JOIN customers c").flags
    assert "cartesian_join" in inspect("SELECT COUNT(*) FROM orders o, customers c").flags
    linked = "SELECT COUNT(*) FROM orders o, customers c WHERE o.customer_id = c.customer_id"
    assert "cartesian_join" not in inspect(linked).flags


def test_missing_time_filter_uses_the_question():
    sql = "SELECT COUNT(*) FROM orders o"
    assert "missing_time_filter" in inspect(sql, "How many orders were placed last month?").flags
    assert "missing_time_filter" not in inspect(sql, "How many orders have we ever had?").flags
    dated = "SELECT COUNT(*) FROM orders o WHERE o.order_date >= '2025-05-01'"
    assert "missing_time_filter" not in inspect(dated, "How many orders were placed last month?").flags


def test_missing_value_filter():
    q = "How many cancelled orders were there in Germany last month?"
    base = "SELECT COUNT(*) FROM orders o JOIN customers c ON c.customer_id = o.customer_id"
    dates = " o.order_date >= '2025-05-01' AND o.order_date < '2025-06-01'"
    assert "missing_value_filter" in inspect(base + " WHERE" + dates, q).flags
    full = base + " WHERE o.status = 'cancelled' AND c.country = 'Germany' AND" + dates
    assert "missing_value_filter" not in inspect(full, q).flags
    # values used inside CASE or covered by GROUP BY count as handled
    case = ("SELECT 100.0 * SUM(CASE WHEN o.status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(*) "
            "FROM orders o WHERE" + dates)
    assert "missing_value_filter" not in inspect(case, "What share of orders last month were cancelled?").flags
    grouped = "SELECT c.segment, COUNT(*) FROM customers c GROUP BY c.segment"
    assert "missing_value_filter" not in inspect(grouped, "Compare business and consumer customers.").flags


def test_unbounded_read():
    assert "unbounded_read" in inspect("SELECT o.order_id, o.status FROM orders o").flags
    for ok in ["SELECT o.order_id FROM orders o LIMIT 10", "SELECT COUNT(*) FROM orders o",
               "SELECT o.order_id FROM orders o WHERE o.status = 'pending'",
               "SELECT p.name FROM products p WHERE p.product_id NOT IN (SELECT oi.product_id FROM order_items oi)"]:
        assert "unbounded_read" not in inspect(ok).flags, ok
