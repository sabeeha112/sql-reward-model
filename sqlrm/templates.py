"""Question templates with their correct SQL.

Each template is a question pattern plus the correct query, instantiated with several
parameter sets (period, category, country, ...). Train and test are split by TEMPLATE,
so no rewording of a test question is ever seen during training.

Correct queries return only the columns the question asks for. The answer checker is
lenient about extra columns, so a candidate that also returns, say, an id still counts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PERIODS: dict[str, tuple[str, str]] = {
    "last month": ("2025-05-01", "2025-06-01"),
    "this month": ("2025-06-01", "2025-07-01"),
    "last quarter": ("2025-01-01", "2025-04-01"),
    "last year": ("2024-01-01", "2025-01-01"),
    "in January 2025": ("2025-01-01", "2025-02-01"),
    "in February 2025": ("2025-02-01", "2025-03-01"),
    "in March 2025": ("2025-03-01", "2025-04-01"),
    "in April 2025": ("2025-04-01", "2025-05-01"),
    "in October 2024": ("2024-10-01", "2024-11-01"),
    "in November 2024": ("2024-11-01", "2024-12-01"),
    "in December 2024": ("2024-12-01", "2025-01-01"),
    "in Q1 2024": ("2024-01-01", "2024-04-01"),
    "in Q2 2024": ("2024-04-01", "2024-07-01"),
    "in Q3 2024": ("2024-07-01", "2024-10-01"),
    "in Q4 2024": ("2024-10-01", "2025-01-01"),
    "in Q1 2025": ("2025-01-01", "2025-04-01"),
    "in 2023": ("2023-01-01", "2024-01-01"),
    "in 2024": ("2024-01-01", "2025-01-01"),
    "in the second half of 2024": ("2024-07-01", "2025-01-01"),
    "in the first half of 2025": ("2025-01-01", "2025-07-01"),
}


@dataclass
class Template:
    id: str
    family: str
    phrasings: list[str]
    sql: str
    params: list[dict]
    ordered: bool = False
    notes: str = ""

    def instances(self) -> list[dict]:
        out = []
        for i, p in enumerate(self.params):
            p = dict(p)
            if "period" in p:
                p["start"], p["end"] = PERIODS[p["period"]]
            question = self.phrasings[i % len(self.phrasings)].format(**p)
            out.append({
                "id": f"{self.id}-{i}",
                "template_id": self.id,
                "family": self.family,
                "ordered": self.ordered,
                "question": question[0].upper() + question[1:],
                "sql_good": self.sql.format(**p),
                "params": p,
            })
        return out


def _p(*periods: str, **fixed) -> list[dict]:
    return [{"period": per, **fixed} for per in periods]


def _zip(**columns) -> list[dict]:
    keys = list(columns)
    return [dict(zip(keys, vals)) for vals in zip(*columns.values())]


REV = "SUM(oi.quantity * oi.unit_price)"
COMPLETED_IN = "o.status = 'completed' AND o.order_date >= '{start}' AND o.order_date < '{end}'"
IN_PERIOD = "o.order_date >= '{start}' AND o.order_date < '{end}'"
J_ITEMS = "JOIN order_items oi ON oi.order_id = o.order_id"
J_PROD = "JOIN products p ON p.product_id = oi.product_id"
J_CAT = "JOIN categories cat ON cat.category_id = p.category_id"
J_CUST = "JOIN customers c ON c.customer_id = o.customer_id"

TEMPLATES: list[Template] = [
    # ------------------------------------------------------------------ revenue
    Template("T01", "revenue",
             ["what was total revenue by category {period}?", "show revenue for each product category {period}."],
             f"SELECT cat.name AS category, {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} {J_CAT} "
             f"WHERE {COMPLETED_IN} GROUP BY cat.name",
             _p("last month", "in March 2025", "in Q1 2025", "in 2024", "in Q4 2024", "in February 2025")),
    Template("T02", "revenue",
             ["what was our total revenue {period}?", "how much revenue did we make {period}?"],
             f"SELECT {REV} AS revenue FROM orders o {J_ITEMS} WHERE {COMPLETED_IN}",
             _p("last month", "in April 2025", "in Q4 2024", "last year", "in January 2025", "last quarter")),
    Template("T03", "revenue",
             ["what was revenue by customer country {period}?", "show total revenue per customer country {period}."],
             f"SELECT c.country, {REV} AS revenue FROM orders o {J_ITEMS} {J_CUST} WHERE {COMPLETED_IN} GROUP BY c.country",
             _p("last month", "in Q1 2025", "in 2024", "in December 2024", "in Q3 2024")),
    Template("T04", "revenue",
             ["what was revenue by sales channel {period}?", "how much revenue came from each channel {period}?"],
             f"SELECT o.channel, {REV} AS revenue FROM orders o {J_ITEMS} WHERE {COMPLETED_IN} GROUP BY o.channel",
             _p("last month", "in Q4 2024", "in 2024", "in March 2025", "last quarter")),
    Template("T05", "revenue",
             ["how much revenue did {category} generate {period}?", "what was total {category} revenue {period}?"],
             f"SELECT {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} {J_CAT} "
             f"WHERE {COMPLETED_IN} AND cat.name = '{{category}}'",
             _zip(category=["Electronics", "Books", "Clothing", "Beauty", "Sports & Outdoors", "Grocery"],
                  period=["last month", "in Q1 2025", "in 2024", "in March 2025", "in Q4 2024", "in April 2025"])),
    Template("T06", "revenue",
             ["show monthly revenue {period}.", "what was revenue for each month {period}?"],
             f"SELECT SUBSTR(o.order_date, 1, 7) AS month, {REV} AS revenue FROM orders o {J_ITEMS} "
             f"WHERE {COMPLETED_IN} GROUP BY month ORDER BY month",
             _p("in 2024", "in Q1 2025", "in the first half of 2025", "in Q4 2024", "in the second half of 2024"),
             ordered=True),
    Template("T07", "revenue",
             ["what was revenue by customer segment {period}?", "compare revenue from business and consumer customers {period}."],
             f"SELECT c.segment, {REV} AS revenue FROM orders o {J_ITEMS} {J_CUST} WHERE {COMPLETED_IN} GROUP BY c.segment",
             _p("last month", "in 2024", "in Q1 2025", "in November 2024", "in Q2 2024")),
    Template("T08", "revenue",
             ["what were the top {k} products by revenue {period}?", "list the {k} best-selling products by revenue {period}."],
             f"SELECT p.name, {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} WHERE {COMPLETED_IN} "
             "GROUP BY p.name ORDER BY revenue DESC LIMIT {k}",
             _zip(k=[3, 5, 5, 10, 3, 5],
                  period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in April 2025", "last quarter"]),
             ordered=True),
    Template("T09", "revenue",
             ["who were our top {k} customers by spend {period}?", "which {k} customers spent the most {period}?"],
             f"SELECT c.name, {REV} AS total_spent FROM orders o {J_ITEMS} {J_CUST} WHERE {COMPLETED_IN} "
             "GROUP BY c.customer_id, c.name ORDER BY total_spent DESC LIMIT {k}",
             _zip(k=[5, 3, 10, 5, 3], period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in March 2025"]),
             ordered=True),
    Template("T10", "revenue",
             ["what was the average order value {period}?", "what was our average order value (AOV) {period}?"],
             f"SELECT {REV} / COUNT(DISTINCT o.order_id) AS avg_order_value FROM orders o {J_ITEMS} WHERE {COMPLETED_IN}",
             _p("last month", "in Q1 2025", "in 2024", "in December 2024", "in Q3 2024")),
    Template("T11", "revenue",
             ["what was the average order value by channel {period}?", "show average order value for each sales channel {period}."],
             f"SELECT o.channel, {REV} / COUNT(DISTINCT o.order_id) AS avg_order_value FROM orders o {J_ITEMS} "
             f"WHERE {COMPLETED_IN} GROUP BY o.channel",
             _p("last month", "in 2024", "in Q4 2024", "in Q1 2025", "in April 2025")),
    Template("T12", "revenue",
             ["what was revenue by category from customers in {country} {period}?",
              "show {country} revenue for each category {period}."],
             f"SELECT cat.name AS category, {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} {J_CAT} {J_CUST} "
             f"WHERE {COMPLETED_IN} AND c.country = '{{country}}' GROUP BY cat.name",
             _zip(country=["Germany", "France", "United States", "Canada", "Spain"],
                  period=["last quarter", "in Q1 2025", "in 2024", "in Q4 2024", "in the first half of 2025"])),
    Template("T13", "revenue",
             ["which category had the highest revenue {period}, and how much was it?",
              "what was our best category by revenue {period}, and what was its revenue?"],
             f"SELECT cat.name AS category, {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} {J_CAT} "
             f"WHERE {COMPLETED_IN} GROUP BY cat.name ORDER BY revenue DESC LIMIT 1",
             _p("last month", "in 2024", "in Q4 2024", "in February 2025", "in Q2 2024"), ordered=True),
    Template("T14", "revenue",
             ["what was the average revenue per paying customer {period}?",
              "how much did each paying customer spend on average {period}?"],
             f"SELECT {REV} / COUNT(DISTINCT o.customer_id) AS revenue_per_customer FROM orders o {J_ITEMS} "
             f"WHERE {COMPLETED_IN}",
             _p("last month", "in Q1 2025", "in 2024", "in November 2024", "last quarter")),
    Template("T15", "revenue",
             ["how much discount did we give by category {period}?",
              "what was the total discount amount per category {period}?"],
             "SELECT cat.name AS category, SUM(oi.quantity * (p.list_price - oi.unit_price)) AS discount "
             f"FROM orders o {J_ITEMS} {J_PROD} {J_CAT} WHERE {COMPLETED_IN} GROUP BY cat.name",
             _p("last month", "in Q1 2025", "in 2024", "in Q4 2024", "in March 2025")),
    Template("T16", "revenue",
             ["which {k} cities generated the most revenue {period}?", "list the top {k} cities by revenue {period}."],
             f"SELECT c.city, {REV} AS revenue FROM orders o {J_ITEMS} {J_CUST} WHERE {COMPLETED_IN} "
             "GROUP BY c.city ORDER BY revenue DESC LIMIT {k}",
             _zip(k=[3, 5, 3, 5, 3], period=["last month", "in 2024", "in Q1 2025", "in Q4 2024", "in April 2025"]),
             ordered=True),
    Template("T17", "revenue",
             ["how much revenue did the {product} make {period}?", "what were total sales of the {product} {period}?"],
             f"SELECT {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} WHERE {COMPLETED_IN} AND p.name = '{{product}}'",
             _zip(product=["Wireless Earbuds", "Air Fryer", "Running Shoes", "Yoga Mat", "Face Serum",
                           "Strategy Board Game"],
                  period=["in 2024", "in Q2 2024", "in Q4 2024", "in the first half of 2025", "in 2024", "in Q3 2024"])),
    Template("T18", "revenue",
             ["what was the average spend per customer in each segment {period}?",
              "for each customer segment, how much did the average paying customer spend {period}?"],
             f"SELECT c.segment, {REV} / COUNT(DISTINCT o.customer_id) AS avg_spend FROM orders o {J_ITEMS} {J_CUST} "
             f"WHERE {COMPLETED_IN} GROUP BY c.segment",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in March 2025")),
    Template("T19", "revenue",
             ["what was the average selling price per unit in each category {period}?",
              "show the average price paid per unit for each category {period}."],
             f"SELECT cat.name AS category, {REV} / SUM(oi.quantity) AS avg_unit_price FROM orders o {J_ITEMS} {J_PROD} {J_CAT} "
             f"WHERE {COMPLETED_IN} GROUP BY cat.name",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in April 2025")),

    # ------------------------------------------------------------------ counts
    Template("T20", "counts",
             ["how many orders were placed {period}?", "what was the total number of orders {period}?"],
             f"SELECT COUNT(*) AS orders FROM orders o WHERE {IN_PERIOD}",
             _p("last month", "in March 2025", "in Q4 2024", "in 2024", "this month", "last quarter")),
    Template("T21", "counts",
             ["how many orders were {status} {period}?", "how many {status} orders were there {period}?"],
             f"SELECT COUNT(*) AS orders FROM orders o WHERE o.status = '{{status}}' AND {IN_PERIOD}",
             _zip(status=["cancelled", "returned", "completed", "pending", "cancelled", "returned"],
                  period=["last month", "in Q1 2025", "in 2024", "this month", "in Q4 2024", "in March 2025"])),
    Template("T22", "counts",
             ["how many orders were in each status {period}?", "break down orders by status {period}."],
             f"SELECT o.status, COUNT(*) AS orders FROM orders o WHERE {IN_PERIOD} GROUP BY o.status",
             _p("last month", "in Q1 2025", "in 2024", "in December 2024", "this month")),
    Template("T23", "counts",
             ["how many orders came through each channel {period}?", "show the number of orders per channel {period}."],
             f"SELECT o.channel, COUNT(*) AS orders FROM orders o WHERE {IN_PERIOD} GROUP BY o.channel",
             _p("last month", "in 2024", "in Q4 2024", "in February 2025", "last quarter")),
    Template("T24", "counts",
             ["how many customers signed up {period}?", "how many new customers joined {period}?"],
             "SELECT COUNT(*) AS new_customers FROM customers c "
             "WHERE c.signup_date >= '{start}' AND c.signup_date < '{end}'",
             _p("last month", "in 2024", "in Q1 2025", "in 2023", "in Q3 2024")),
    Template("T25", "counts",
             ["how many customers do we have in each city in {country}?", "count customers by city for {country}."],
             "SELECT c.city, COUNT(*) AS customers FROM customers c WHERE c.country = '{country}' GROUP BY c.city",
             [{"country": c} for c in ["Germany", "France", "United Kingdom", "United States", "Canada", "Spain"]]),
    Template("T26", "counts",
             ["how many {segment} customers are there in each country?", "count {segment} customers per country."],
             "SELECT c.country, COUNT(*) AS customers FROM customers c WHERE c.segment = '{segment}' GROUP BY c.country",
             [{"segment": "business"}, {"segment": "consumer"}]),
    Template("T27", "counts",
             ["how many distinct customers placed an order {period}?", "how many unique customers ordered from us {period}?"],
             f"SELECT COUNT(DISTINCT o.customer_id) AS customers FROM orders o WHERE {IN_PERIOD}",
             _p("last month", "in Q1 2025", "in 2024", "in Q4 2024", "in April 2025")),
    Template("T28", "counts",
             ["how many units of {category} products were sold {period}?",
              "what was the total quantity sold in {category} {period}?"],
             f"SELECT SUM(oi.quantity) AS units FROM orders o {J_ITEMS} {J_PROD} {J_CAT} "
             f"WHERE {COMPLETED_IN} AND cat.name = '{{category}}'",
             _zip(category=["Toys & Games", "Electronics", "Home & Kitchen", "Grocery", "Clothing", "Books"],
                  period=["last month", "in 2024", "in Q1 2025", "in Q4 2024", "last quarter", "in March 2025"])),
    Template("T29", "counts",
             ["on average, how many units are in a completed order {period}?",
              "what is the average number of units per completed order {period}?"],
             f"SELECT SUM(oi.quantity) * 1.0 / COUNT(DISTINCT o.order_id) AS avg_units FROM orders o {J_ITEMS} "
             f"WHERE {COMPLETED_IN}",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in March 2025")),
    # Says explicitly that categories with none are included (the first version left it open).
    Template("T30", "counts",
             ["how many {state} products does each category have, including categories with none?",
              "count the {state} products in every category, showing 0 where there are none."],
             "SELECT cat.name AS category, COUNT(p.product_id) AS products FROM categories cat "
             "LEFT JOIN products p ON p.category_id = cat.category_id AND p.is_active = {flag} GROUP BY cat.name",
             [{"state": "active", "flag": 1}, {"state": "discontinued", "flag": 0}]),
    Template("T31", "counts",
             ["how many orders did customers in each country place {period}?", "show order counts by customer country {period}."],
             f"SELECT c.country, COUNT(*) AS orders FROM orders o {J_CUST} WHERE {IN_PERIOD} GROUP BY c.country",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in November 2024")),
    Template("T32", "counts",
             ["how many orders did {segment} customers place {period}?",
              "what was the number of orders from {segment} customers {period}?"],
             f"SELECT COUNT(*) AS orders FROM orders o {J_CUST} WHERE c.segment = '{{segment}}' AND {IN_PERIOD}",
             _zip(segment=["business", "consumer", "business", "consumer", "business"],
                  period=["last month", "in 2024", "in Q1 2025", "in Q4 2024", "in March 2025"])),
    Template("T33", "counts",
             ["how many orders were placed each month {period}?", "show the monthly order count {period}."],
             f"SELECT SUBSTR(o.order_date, 1, 7) AS month, COUNT(*) AS orders FROM orders o WHERE {IN_PERIOD} "
             "GROUP BY month ORDER BY month",
             _p("in 2024", "in Q1 2025", "in the second half of 2024", "in the first half of 2025"), ordered=True),

    # ------------------------------------------------------------------ zero rows / LEFT JOIN
    Template("T34", "left_join",
             ["which customers in {country} have never placed an order?", "list customers from {country} with no orders."],
             "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id "
             "WHERE c.country = '{country}' AND o.order_id IS NULL",
             [{"country": c} for c in ["Germany", "France", "United Kingdom", "United States", "Canada", "Spain"]]),
    Template("T35", "left_join",
             ["which products had no completed sales {period}?", "list the products that did not sell {period}."],
             "SELECT p.name FROM products p WHERE p.product_id NOT IN (SELECT oi.product_id FROM order_items oi "
             f"JOIN orders o ON o.order_id = oi.order_id WHERE {COMPLETED_IN})",
             _p("last month", "in Q1 2025", "in March 2025", "this month", "in April 2025")),
    Template("T36", "left_join",
             ["how many orders has each customer in {city} placed? Include customers with no orders.",
              "show the order count for every customer in {city}, including those with zero orders."],
             "SELECT c.name, COUNT(o.order_id) AS orders FROM customers c LEFT JOIN orders o "
             "ON o.customer_id = c.customer_id WHERE c.city = '{city}' GROUP BY c.customer_id, c.name",
             [{"city": c} for c in ["Berlin", "Paris", "London", "Chicago", "Toronto", "Madrid"]]),
    Template("T37", "left_join",
             ["which {segment} customers did not place any orders {period}?",
              "list {segment} customers with no orders {period}."],
             "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.customer_id "
             "AND o.order_date >= '{start}' AND o.order_date < '{end}' "
             "WHERE c.segment = '{segment}' AND o.order_id IS NULL",
             _zip(segment=["business", "business", "consumer", "business", "consumer"],
                  period=["last month", "in Q1 2025", "in March 2025", "in Q4 2024", "in April 2025"])),

    # ------------------------------------------------------------------ thresholds / HAVING / subqueries
    Template("T38", "having",
             ["which customers placed more than {n} completed orders {period}?",
              "list customers with over {n} completed orders {period}."],
             f"SELECT c.name FROM orders o {J_CUST} WHERE {COMPLETED_IN} "
             "GROUP BY c.customer_id, c.name HAVING COUNT(*) > {n}",
             _zip(n=[2, 4, 10, 5, 2], period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in April 2025"])),
    Template("T39", "having",
             ["which categories had more than {x} in revenue {period}?", "list categories with revenue above {x} {period}."],
             f"SELECT cat.name AS category FROM orders o {J_ITEMS} {J_PROD} {J_CAT} WHERE {COMPLETED_IN} "
             f"GROUP BY cat.name HAVING {REV} > {{x}}",
             _zip(x=[6000, 20000, 80000, 22000, 6000],
                  period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in March 2025"])),
    Template("T40", "having",
             ["which products sold more than {n} units {period}?", "list products with over {n} units sold {period}."],
             f"SELECT p.name FROM orders o {J_ITEMS} {J_PROD} WHERE {COMPLETED_IN} "
             "GROUP BY p.name HAVING SUM(oi.quantity) > {n}",
             _zip(n=[40, 70, 130, 50, 30], period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in April 2025"])),
    Template("T41", "having",
             ["how many completed orders {period} were worth more than {x}?",
              "count the completed orders over {x} {period}."],
             "SELECT COUNT(*) AS orders FROM (SELECT o.order_id FROM orders o "
             f"{J_ITEMS} WHERE {COMPLETED_IN} GROUP BY o.order_id HAVING {REV} > {{x}}) AS big",
             _zip(x=[300, 500, 400, 250, 600], period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in March 2025"])),
    Template("T42", "having",
             ["how many customers placed more than one completed order {period}?",
              "how many customers made at least two completed orders {period}?"],
             "SELECT COUNT(*) AS customers FROM (SELECT o.customer_id FROM orders o "
             f"WHERE {COMPLETED_IN} GROUP BY o.customer_id HAVING COUNT(*) > 1) AS t",
             _p("last month", "in Q1 2025", "in 2024", "in Q4 2024", "in March 2025")),

    # ------------------------------------------------------------------ ratios
    Template("T43", "ratio",
             ["what percentage of orders {period} were {status}?", "what share of orders {period} were {status}?"],
             "SELECT 100.0 * SUM(CASE WHEN o.status = '{status}' THEN 1 ELSE 0 END) / COUNT(*) AS pct "
             f"FROM orders o WHERE {IN_PERIOD}",
             _zip(status=["cancelled", "returned", "cancelled", "returned", "cancelled", "completed"],
                  period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in March 2025", "in April 2025"])),
    Template("T44", "ratio",
             ["what share of revenue came from each channel {period}? Give percentages.",
              "what percentage of revenue did each sales channel contribute {period}?"],
             f"SELECT o.channel, 100.0 * {REV} / SUM({REV}) OVER () AS pct_revenue FROM orders o {J_ITEMS} "
             f"WHERE {COMPLETED_IN} GROUP BY o.channel",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in April 2025")),
    Template("T45", "ratio",
             ["what was the return rate by channel {period}, as a percentage?",  # was ambiguous: fraction or %
              "for each channel, what percentage of orders were returned {period}?"],
             "SELECT o.channel, 100.0 * SUM(CASE WHEN o.status = 'returned' THEN 1 ELSE 0 END) / COUNT(*) AS return_rate "
             f"FROM orders o WHERE {IN_PERIOD} GROUP BY o.channel",
             _p("in Q1 2025", "in 2024", "in Q4 2024", "last quarter", "in the second half of 2024")),

    # ------------------------------------------------------------------ lists / lookups
    Template("T46", "lookup",
             ["list the {k} most expensive active products in {category}, with their prices.",
              "what are the {k} priciest products currently sold in {category}, and their list prices?"],
             "SELECT p.name, p.list_price FROM products p JOIN categories cat ON cat.category_id = p.category_id "
             "WHERE p.is_active = 1 AND cat.name = '{category}' ORDER BY p.list_price DESC LIMIT {k}",
             _zip(k=[3, 3, 2, 3, 2, 3],
                  category=["Electronics", "Home & Kitchen", "Books", "Clothing", "Beauty", "Sports & Outdoors"]),
             ordered=True),
    Template("T47", "lookup",
             ["list the customers in {city} who signed up {period}.", "which customers from {city} joined {period}?"],
             "SELECT c.name FROM customers c WHERE c.city = '{city}' "
             "AND c.signup_date >= '{start}' AND c.signup_date < '{end}'",
             _zip(city=["Berlin", "London", "Chicago", "Paris", "Toronto"],
                  period=["in 2024", "in 2023", "in 2024", "in the first half of 2025", "in 2023"])),
    Template("T48", "lookup",
             # Asks for IDs: two customers can share a name, and a name-only answer merged them.
             ["which customers in {country} bought {category} products {period}? Give their customer IDs and names.",
              "list the customer ID and name of {country} customers who purchased from {category} {period}."],
             f"SELECT DISTINCT c.customer_id, c.name FROM orders o {J_ITEMS} {J_PROD} {J_CAT} {J_CUST} "
             f"WHERE {COMPLETED_IN} AND cat.name = '{{category}}' AND c.country = '{{country}}'",
             _zip(country=["Germany", "France", "United States", "Canada", "Spain"],
                  category=["Electronics", "Books", "Clothing", "Beauty", "Grocery"],
                  period=["last quarter", "in Q4 2024", "in March 2025", "in Q1 2025", "in Q4 2024"])),

    # ------------------------------------------------------------------ added so that no SQL
    # token appears only in broken queries (see the leak audit in tests/test_dataset.py)
    Template("T49", "revenue",
             ["what was revenue from {channel} orders {period}?", "how much revenue did the {channel} channel bring in {period}?"],
             f"SELECT {REV} AS revenue FROM orders o {J_ITEMS} WHERE {COMPLETED_IN} AND o.channel = '{{channel}}'",
             _zip(channel=["web", "mobile", "store", "web", "web"],
                  period=["last month", "in Q1 2025", "in 2024", "in Q4 2024", "in April 2025"])),
    Template("T50", "counts",
             ["how many order lines were in completed orders {period}?",
              "count the order lines (order items) in completed orders {period}."],
             f"SELECT COUNT(oi.order_item_id) AS order_lines FROM orders o {J_ITEMS} WHERE {COMPLETED_IN}",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in March 2025")),
    Template("T51", "lookup",
             ["what is the average list price of {state} products in each category?",
              "show the average list price per category for {state} products."],
             "SELECT cat.name AS category, AVG(p.list_price) AS avg_list_price FROM products p "
             "JOIN categories cat ON cat.category_id = p.category_id WHERE p.is_active = {flag} GROUP BY cat.name",
             [{"state": "active", "flag": 1}, {"state": "discontinued", "flag": 0}]),
    Template("T52", "counts",
             ["what was the average quantity per order line {period}?",
              "on average, how many units were on each order line in completed orders {period}?"],
             f"SELECT AVG(oi.quantity) AS avg_quantity FROM orders o {J_ITEMS} WHERE {COMPLETED_IN}",
             _p("last month", "in 2024", "in Q1 2025", "in Q4 2024", "in April 2025")),
    Template("T53", "revenue",
             ["which {k} products had the lowest revenue {period}?", "list the {k} worst-selling products by revenue {period}."],
             f"SELECT p.name, {REV} AS revenue FROM orders o {J_ITEMS} {J_PROD} WHERE {COMPLETED_IN} "
             "GROUP BY p.name ORDER BY revenue LIMIT {k}",
             _zip(k=[3, 5, 3, 5, 3], period=["last month", "in 2024", "in Q1 2025", "in Q4 2024", "in March 2025"]),
             ordered=True),
]
