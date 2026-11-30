"""Plan collection (week 3): for every (query, hint set) record the plan and the latency.

Output is JSON Lines, one record per line:
  {qid, template, hint_id, hints, plan, latency_ms, timeout}
Collection is resumable: rerunning skips (qid, hint_id) pairs already in the file.
"""
from __future__ import annotations

import json
import os

import psycopg2

from config import DEFAULT_REPEAT, DEFAULT_TIMEOUT_MS, HINT_SETS
from db import get_plan, measure


def _done_pairs(path: str) -> set[tuple[int, int]]:
    if not os.path.exists(path):
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                done.add((r["qid"], r["hint_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def collect(conn, workload: list[dict], out_path: str, repeat: int = DEFAULT_REPEAT,
            timeout_ms: int = DEFAULT_TIMEOUT_MS, hint_sets=HINT_SETS, log=print) -> int:
    done = _done_pairs(out_path)
    written = 0
    with open(out_path, "a") as f:
        for q in workload:
            for hid, hints in enumerate(hint_sets):
                if (q["qid"], hid) in done:
                    continue
                try:
                    plan = get_plan(conn, q["sql"], hints)
                    res = measure(conn, q["sql"], hints, repeat=repeat, timeout_ms=timeout_ms)
                    rec = {"qid": q["qid"], "template": q["template"], "hint_id": hid,
                           "hints": hints, "plan": plan,
                           "latency_ms": res["latency_ms"], "timeout": res["timeout"]}
                except psycopg2.Error as e:
                    conn.rollback()
                    rec = {"qid": q["qid"], "template": q["template"], "hint_id": hid,
                           "hints": hints, "error": str(e).strip()}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                written += 1
            log(f"query {q['qid']} ({q['template']}) done")
    return written
