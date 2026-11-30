"""The optimizer (week 6): choose a hint set for a query, then run it with that hint set."""
from __future__ import annotations

from config import HINT_NAMES, HINT_SETS
from db import check_select, get_plan, run_query
from model import choose_index


class SQLOptimizer:
    def __init__(self, conn, model=None, margin: float = 0.05, hint_sets=HINT_SETS):
        self.conn = conn
        self.model = model          # None -> always use the PostgreSQL default plan
        self.margin = margin
        self.hint_sets = hint_sets

    def choose(self, sql: str) -> dict:
        sql = check_select(sql)
        if self.model is None:
            return {"hint_id": 0, "hint_name": HINT_NAMES[0], "hints": {},
                    "predicted_ms": None, "reason": "no model loaded: PostgreSQL default"}

        # EXPLAIN without ANALYZE: planning only, the query is not executed.
        plans = [get_plan(self.conn, sql, h) for h in self.hint_sets]
        preds = self.model.predict_plans(plans)
        idx = choose_index(preds, self.margin)
        reason = ("model prediction" if idx != 0 else
                  "default kept (no candidate predicted faster by the margin)")
        return {
            "hint_id": idx,
            "hint_name": HINT_NAMES[idx],
            "hints": self.hint_sets[idx],
            "predicted_ms": [float(x) for x in preds],
            "default_predicted_ms": float(preds[0]),
            "chosen_predicted_ms": float(preds[idx]),
            "reason": reason,
        }

    def run(self, sql: str):
        """Choose hints, execute the query under them, return (choice, columns, rows)."""
        choice = self.choose(sql)
        cols, rows = run_query(self.conn, sql, choice["hints"])
        return choice, cols, rows
