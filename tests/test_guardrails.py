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
