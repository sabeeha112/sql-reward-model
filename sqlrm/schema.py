"""Schema of the toy shop database, fixed value sets, and the notes given to the LLM."""
from __future__ import annotations

from .config import TODAY

SCHEMA_DDL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    city        TEXT NOT NULL,
    country     TEXT NOT NULL,
    segment     TEXT NOT NULL,
    signup_date TEXT NOT NULL
);
CREATE TABLE categories (
    category_id INTEGER PRIMARY KEY,
    name        TEXT NOT NULL
);
CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    category_id INTEGER NOT NULL REFERENCES categories(category_id),
    list_price  REAL NOT NULL,
    is_active   INTEGER NOT NULL
);
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date  TEXT NOT NULL,
    status      TEXT NOT NULL,
    channel     TEXT NOT NULL
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL
);
CREATE INDEX idx_orders_customer ON orders(customer_id);
CREATE INDEX idx_orders_date ON orders(order_date);
CREATE INDEX idx_items_order ON order_items(order_id);
CREATE INDEX idx_items_product ON order_items(product_id);
"""

TABLE_COLUMNS: dict[str, list[str]] = {
    "customers": ["customer_id", "name", "email", "city", "country", "segment", "signup_date"],
    "categories": ["category_id", "name"],
    "products": ["product_id", "name", "category_id", "list_price", "is_active"],
    "orders": ["order_id", "customer_id", "order_date", "status", "channel"],
    "order_items": ["order_item_id", "order_id", "product_id", "quantity", "unit_price"],
}

ID_COLUMNS: dict[str, list[str]] = {
    t: [c for c in cols if c.endswith("_id")] for t, cols in TABLE_COLUMNS.items()
}

CATEGORIES = [
    "Electronics", "Home & Kitchen", "Books", "Clothing",
    "Sports & Outdoors", "Toys & Games", "Beauty", "Grocery",
]

# (product name, category, base price). Names and categories are the same in every
# database copy; prices and sales vary by seed.
PRODUCTS: list[tuple[str, str, float]] = [
    ("Wireless Earbuds", "Electronics", 79), ("Bluetooth Speaker", "Electronics", 59),
    ("4K Monitor", "Electronics", 329), ("Mechanical Keyboard", "Electronics", 119),
    ("USB-C Hub", "Electronics", 39), ("Smartwatch", "Electronics", 199),
    ("Espresso Machine", "Home & Kitchen", 249), ("Chef Knife", "Home & Kitchen", 89),
    ("Air Fryer", "Home & Kitchen", 129), ("Cast Iron Skillet", "Home & Kitchen", 45),
    ("Blender", "Home & Kitchen", 99), ("Cookware Set", "Home & Kitchen", 179),
    ("Data Science Handbook", "Books", 49), ("Mystery Novel", "Books", 15),
    ("Vegetarian Cookbook", "Books", 29), ("Travel Guide", "Books", 22),
    ("Sci-Fi Anthology", "Books", 18), ("History of Rome", "Books", 35),
    ("Rain Jacket", "Clothing", 119), ("Running Shoes", "Clothing", 99),
    ("Wool Sweater", "Clothing", 79), ("Denim Jeans", "Clothing", 69),
    ("Cotton T-Shirt", "Clothing", 19), ("Winter Gloves", "Clothing", 25),
    ("Yoga Mat", "Sports & Outdoors", 35), ("Camping Tent", "Sports & Outdoors", 189),
    ("Bike Helmet", "Sports & Outdoors", 75), ("Dumbbell Set", "Sports & Outdoors", 129),
    ("Hiking Backpack", "Sports & Outdoors", 89), ("Water Bottle", "Sports & Outdoors", 19),
    ("Building Blocks Set", "Toys & Games", 49), ("Strategy Board Game", "Toys & Games", 39),
    ("Jigsaw Puzzle", "Toys & Games", 19), ("RC Car", "Toys & Games", 69),
    ("Plush Bear", "Toys & Games", 15), ("Science Kit", "Toys & Games", 45),
    ("Face Serum", "Beauty", 39), ("Hair Dryer", "Beauty", 89),
    ("Perfume", "Beauty", 79), ("Lipstick Set", "Beauty", 29),
    ("Sunscreen", "Beauty", 15), ("Electric Toothbrush", "Beauty", 59),
    ("Organic Coffee Beans", "Grocery", 18), ("Green Tea", "Grocery", 9),
    ("Olive Oil", "Grocery", 14), ("Dark Chocolate", "Grocery", 6),
    ("Protein Bars", "Grocery", 24), ("Wildflower Honey", "Grocery", 11),
]

LOCATIONS: list[tuple[str, str]] = [
    ("Berlin", "Germany"), ("Munich", "Germany"), ("Hamburg", "Germany"),
    ("Paris", "France"), ("Lyon", "France"),
    ("London", "United Kingdom"), ("Manchester", "United Kingdom"),
    ("New York", "United States"), ("Chicago", "United States"),
    ("Austin", "United States"), ("Seattle", "United States"),
    ("Toronto", "Canada"), ("Vancouver", "Canada"),
    ("Madrid", "Spain"), ("Barcelona", "Spain"),
]
COUNTRIES = sorted({country for _, country in LOCATIONS})
CITIES = [city for city, _ in LOCATIONS]

SEGMENTS = ["consumer", "business"]
CHANNELS = ["web", "mobile", "store"]
STATUSES = ["completed", "cancelled", "returned", "pending"]


DATA_FACTS = [
    "Dates are TEXT in 'YYYY-MM-DD' format.",
    f"orders.status is one of {', '.join(repr(s) for s in STATUSES)}.",
    f"orders.channel is one of {', '.join(repr(c) for c in CHANNELS)}.",
    f"customers.segment is 'consumer' or 'business'. Countries: {', '.join(COUNTRIES)}.",
    f"categories.name values: {', '.join(CATEGORIES)}.",
]

# Business definitions: the "context layer". The context ablation in run_evals.py drops
# exactly these lines and keeps the schema and the data facts above.
BUSINESS_RULES = [
    "products.is_active is 1 for products currently for sale and 0 for discontinued products.",
    "order_items.unit_price is the price actually charged per unit, after any discount. "
    "products.list_price is the undiscounted list price.",
    "Revenue, sales, spend and units sold count only orders with status 'completed'. "
    "Revenue = SUM(order_items.quantity * order_items.unit_price).",
    "Order counts include every status unless the question names one.",
    "Average order value = revenue / number of completed orders.",
    "Discount amount = (products.list_price - order_items.unit_price) * order_items.quantity.",
    '"Last month" means the previous calendar month and "last quarter" the previous calendar quarter.',
]


def schema_prompt(include_rules: bool = True) -> str:
    """Schema, data facts and (optionally) business rules, as given to the LLM that writes SQL."""
    notes = DATA_FACTS + (BUSINESS_RULES if include_rules else [])
    bullet_list = "\n".join(f"- {n}" for n in notes)
    return (f"Today is {TODAY.isoformat()}. You are querying a SQLite database for an online shop.\n\n"
            f"{SCHEMA_DDL.strip()}\n\nNotes:\n{bullet_list}\n")
