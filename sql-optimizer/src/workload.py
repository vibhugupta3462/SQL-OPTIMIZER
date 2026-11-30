"""Query workload: parameterised templates, so train and test share query shapes
only through the held-out split (evaluation holds out whole templates)."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np

TEMPLATES = {
    "customer_orders":
        "SELECT c.id, SUM(o.amount) AS total FROM customers c "
        "JOIN orders o ON o.customer_id = c.id "
        "WHERE c.region = {region} AND o.ordered_at >= DATE '{since}' GROUP BY c.id",
    "category_lines":
        "SELECT COUNT(*) FROM orders o JOIN lineitem l ON l.order_id = o.id "
        "JOIN products p ON p.id = l.product_id "
        "WHERE p.category = {cat} AND o.status = {status}",
    "price_band":
        "SELECT p.id, SUM(l.qty * l.discount) FROM lineitem l "
        "JOIN products p ON p.id = l.product_id "
        "WHERE p.price BETWEEN {lo} AND {hi} GROUP BY p.id",
    "segment_big_orders":
        "SELECT c.segment, COUNT(*) FROM customers c "
        "JOIN orders o ON o.customer_id = c.id JOIN lineitem l ON l.order_id = o.id "
        "WHERE o.amount > {amt} AND c.balance < {bal} GROUP BY c.segment",
    "customer_lookup":
        "SELECT o.id FROM orders o JOIN customers c ON c.id = o.customer_id "
        "WHERE c.id = {cid} ORDER BY o.ordered_at DESC LIMIT 10",
    "two_categories_qty":
        "SELECT o.status, COUNT(*) FROM orders o JOIN lineitem l ON l.order_id = o.id "
        "JOIN products p ON p.id = l.product_id "
        "WHERE p.category IN ({cat}, {cat2}) AND l.qty > {q} GROUP BY o.status",
}


def _params(rng: np.random.Generator, n_customers: int) -> dict:
    lo = round(float(rng.uniform(1, 400)), 2)
    return {
        "region": int(rng.integers(0, 20)),
        "since": (date(2020, 1, 1) + timedelta(days=int(rng.integers(0, 2373)))).isoformat(),
        "cat": int(rng.integers(0, 50)),
        "cat2": int(rng.integers(0, 50)),
        "status": int(rng.integers(0, 5)),
        "lo": lo,
        "hi": round(lo + float(rng.uniform(5, 100)), 2),
        "amt": round(float(rng.uniform(100, 4900)), 2),
        "bal": round(float(rng.uniform(100, 9000)), 2),
        "cid": int(rng.integers(1, n_customers + 1)),
        "q": int(rng.integers(1, 10)),
    }


def build_workload(n_customers: int, per_template: int = 40, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    queries, qid = [], 0
    for name, template in TEMPLATES.items():
        for _ in range(per_template):
            sql = template.format(**_params(rng, n_customers))
            queries.append({"qid": qid, "template": name, "sql": sql})
            qid += 1
    return queries


def save_workload(queries: list[dict], path: str) -> None:
    with open(path, "w") as f:
        json.dump(queries, f, indent=2)


def load_workload(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)
