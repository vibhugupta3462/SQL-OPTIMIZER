"""Create a skewed synthetic e-commerce schema in PostgreSQL.

Skew (power-law distributions) matters: uniform data makes every planner choice look
alike. With skew, estimates and real cardinalities diverge, which is where learned
optimizers can help. Use the JOB/IMDb dataset later for a publishable benchmark.
"""
from __future__ import annotations

SCHEMA_DDL = """
DROP TABLE IF EXISTS lineitem, orders, customers, products CASCADE;
CREATE TABLE customers (id int PRIMARY KEY, region int, segment int, balance numeric);
CREATE TABLE products  (id int PRIMARY KEY, category int, price numeric);
CREATE TABLE orders    (id int PRIMARY KEY, customer_id int REFERENCES customers(id),
                        status int, amount numeric, ordered_at date);
CREATE TABLE lineitem  (id bigint PRIMARY KEY, order_id int REFERENCES orders(id),
                        product_id int REFERENCES products(id), qty int, discount numeric);
"""

INDEX_DDL = """
CREATE INDEX ON orders (customer_id);
CREATE INDEX ON orders (status);
CREATE INDEX ON orders (ordered_at);
CREATE INDEX ON lineitem (order_id);
CREATE INDEX ON lineitem (product_id);
CREATE INDEX ON customers (region);
CREATE INDEX ON products (category);
CREATE INDEX ON products (price);
"""


def table_sizes(scale: float) -> dict[str, int]:
    return {
        "customers": max(1_000, int(50_000 * scale)),
        "products": max(200, int(5_000 * scale)),
        "orders": max(5_000, int(300_000 * scale)),
        "lineitem": max(20_000, int(1_200_000 * scale)),
    }


def generate(conn, scale: float = 1.0, seed: int = 42) -> dict[str, int]:
    s = table_sizes(scale)
    with conn.cursor() as cur:
        cur.execute(SCHEMA_DDL)
        cur.execute("SELECT setseed(%s)", [(seed % 1000) / 1000.0])
        cur.execute("SET LOCAL max_parallel_workers_per_gather = 0")  # deterministic order
        cur.execute(f"""
            INSERT INTO customers
            SELECT g, floor(power(random(), 3) * 20)::int, floor(random() * 5)::int,
                   round((random() * 10000)::numeric, 2)
            FROM generate_series(1, {s['customers']}) g;
        """)
        cur.execute(f"""
            INSERT INTO products
            SELECT g, floor(power(random(), 2) * 50)::int, round((1 + random() * 499)::numeric, 2)
            FROM generate_series(1, {s['products']}) g;
        """)
        cur.execute(f"""
            INSERT INTO orders
            SELECT g,
                   1 + floor(power(random(), 2) * {s['customers']})::int,
                   floor(random() * 5)::int,
                   round((random() * 5000)::numeric, 2),
                   DATE '2020-01-01' + floor(random() * 2373)::int
            FROM generate_series(1, {s['orders']}) g;
        """)
        cur.execute(f"""
            INSERT INTO lineitem
            SELECT g,
                   1 + floor(random() * {s['orders']})::int,
                   1 + floor(power(random(), 2) * {s['products']})::int,
                   1 + floor(random() * 10)::int,
                   round((random() * 0.3)::numeric, 2)
            FROM generate_series(1, {s['lineitem']}) g;
        """)
        cur.execute(INDEX_DDL)
        cur.execute("ANALYZE")
    conn.commit()
    return s
