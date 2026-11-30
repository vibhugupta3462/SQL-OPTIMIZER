"""Integration tests. Skipped automatically when PostgreSQL is not reachable."""
import pytest

from db import connect, get_plan, measure, run_query

try:
    _conn = connect()
except Exception:  # noqa: BLE001
    _conn = None

pytestmark = pytest.mark.skipif(_conn is None, reason="PostgreSQL not reachable")


def test_get_plan_returns_plan_tree():
    plan = get_plan(_conn, "SELECT * FROM products WHERE id = 1")
    assert "Plan" in plan and "Total Cost" in plan["Plan"]


def test_hint_changes_the_plan_when_it_can():
    sql = ("SELECT COUNT(*) FROM orders o JOIN lineitem l ON l.order_id = o.id "
           "JOIN products p ON p.id = l.product_id WHERE p.category = 3")
    default = get_plan(_conn, sql, {})
    no_hash = get_plan(_conn, sql, {"enable_hashjoin": "off"})
    assert default != no_hash


def test_measure_reports_execution_time():
    res = measure(_conn, "SELECT COUNT(*) FROM products", repeat=2, timeout_ms=5000)
    assert res["timeout"] is False
    assert res["latency_ms"] >= 0 and len(res["samples"]) == 2


def test_timeout_gets_penalty_latency():
    res = measure(_conn, "SELECT pg_sleep(2)", repeat=3, timeout_ms=200)
    assert res["timeout"] is True
    assert res["latency_ms"] == 400.0  # 2 x 200 ms penalty


def test_run_query_returns_rows():
    cols, rows = run_query(_conn, "SELECT 1 AS x")
    assert cols == ["x"] and rows == [(1,)]
