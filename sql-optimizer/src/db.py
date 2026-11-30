"""PostgreSQL access: connections, planner hints, plans, timed execution."""
from __future__ import annotations

import statistics

import psycopg2
from psycopg2 import errors as pg_errors

from config import ALLOWED_GUCS, DBConfig, DEFAULT_TIMEOUT_MS, TIMEOUT_PENALTY_FACTOR


def connect(cfg: DBConfig | None = None):
    cfg = cfg or DBConfig()
    return psycopg2.connect(
        host=cfg.host, port=cfg.port, dbname=cfg.dbname,
        user=cfg.user, password=cfg.password,
    )


def check_select(sql: str) -> str:
    """Accept a single read-only query. Returns the cleaned SQL text."""
    s = sql.strip().rstrip(";").strip()
    if ";" in s:
        raise ValueError("Only one SQL statement is allowed")
    if not s.lower().startswith(("select", "with")):
        raise ValueError("Only SELECT queries are supported")
    return s


def apply_hints(cur, hints: dict) -> None:
    """Apply planner switches for the current transaction only (SET LOCAL)."""
    for guc, value in hints.items():
        if guc not in ALLOWED_GUCS:
            raise ValueError(f"Planner switch not allowed: {guc}")
        if value not in ("on", "off"):
            raise ValueError(f"Invalid value for {guc}: {value}")
        cur.execute(f"SET LOCAL {guc} = {value}")


def get_plan(conn, sql: str, hints: dict | None = None) -> dict:
    """Estimated plan as EXPLAIN (FORMAT JSON) returns it. The query is NOT executed."""
    sql = check_select(sql)
    with conn.cursor() as cur:
        apply_hints(cur, hints or {})
        cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
        plan = cur.fetchone()[0][0]
    conn.rollback()
    return plan


def measure(conn, sql: str, hints: dict | None = None, repeat: int = 3,
            timeout_ms: int = DEFAULT_TIMEOUT_MS) -> dict:
    """Median execution time in ms, from EXPLAIN ANALYZE. Timeouts get a penalty latency."""
    sql = check_select(sql)
    samples: list[float] = []
    for _ in range(repeat):
        try:
            with conn.cursor() as cur:
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                apply_hints(cur, hints or {})
                cur.execute(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
                samples.append(float(cur.fetchone()[0][0]["Execution Time"]))
            conn.rollback()
        except pg_errors.QueryCanceled:
            conn.rollback()
            return {"latency_ms": timeout_ms * TIMEOUT_PENALTY_FACTOR,
                    "timeout": True, "samples": samples}
    return {"latency_ms": statistics.median(samples), "timeout": False, "samples": samples}


def run_query(conn, sql: str, hints: dict | None = None):
    """Execute a query under the given hints and return (column_names, rows)."""
    sql = check_select(sql)
    with conn.cursor() as cur:
        apply_hints(cur, hints or {})
        cur.execute(sql)
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
    conn.rollback()
    return cols, rows
