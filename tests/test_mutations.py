from sqlrm.mutations import generate_variants

REVENUE = (
    "SELECT cat.name AS category, SUM(oi.quantity * oi.unit_price) AS revenue FROM orders AS o "
    "JOIN order_items AS oi ON oi.order_id = o.order_id JOIN products AS p ON p.product_id = oi.product_id "
    "JOIN categories AS cat ON cat.category_id = p.category_id "
    "WHERE o.status = 'completed' AND o.order_date >= '2025-05-01' AND o.order_date < '2025-06-01' "
    "GROUP BY cat.name ORDER BY revenue DESC LIMIT 3"
)


def _by_type(sql):
    out = {}
    for v in generate_variants(sql):
        out.setdefault(v.failure_type, []).append(v.sql)
    return out


def test_every_category_is_produced():
    cats = {v.category for v in generate_variants(REVENUE)}
    assert cats == {"filters", "aggregation", "unsafe", "joins", "ordering"}


def test_revenue_becomes_units():
    assert any("SUM(oi.quantity) AS revenue" in s for s in _by_type(REVENUE)["wrong_aggregation"])


def test_list_price_used_instead_of_charged_price():
    assert all("p.list_price" in s for s in _by_type(REVENUE)["wrong_column"])


def test_misjoin_changes_a_join_key():
    assert any("oi.order_item_id = o.order_id" in s for s in _by_type(REVENUE)["misjoin"])


def test_added_filters_and_joins_look_hand_written():
    """No wrapping parentheses, no machine-made aliases: style must not reveal a broken query."""
    variants = _by_type("SELECT COUNT(*) AS orders FROM orders AS o WHERE o.order_date >= '2025-05-01'")
    assert "SELECT COUNT(*) AS orders FROM orders AS o WHERE o.order_date >= '2025-05-01' AND o.status = 'completed'" \
        in variants["extra_filter"]
    assert any("JOIN order_items AS oi ON oi.order_id = o.order_id" in s for s in variants["fanout_join"])


def test_sort_flip_renders_like_a_person_would():
    flipped = _by_type(REVENUE)["wrong_sort_direction"][0]
    assert flipped.endswith("ORDER BY revenue LIMIT 3")


def test_no_variant_equals_the_original():
    assert all(v.sql != REVENUE for v in generate_variants(REVENUE))
