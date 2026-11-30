#!/usr/bin/env python3
"""Command-line interface for the AI SQL optimizer.

  python cli.py generate            # build the synthetic schema in PostgreSQL
  python cli.py workload            # write the query workload (data/workload.json)
  python cli.py collect             # record plans and latencies (data/plans.jsonl)
  python cli.py train               # train a model (models/gbm.joblib)
  python cli.py evaluate            # leave-one-template-out report (experiments/)
  python cli.py optimize "SELECT ..." [--run]
  python cli.py hints               # list candidate hint sets
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from config import HINT_NAMES, HINT_SETS, DEFAULT_REPEAT, DEFAULT_TIMEOUT_MS, ROOT_DIR  # noqa: E402

DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
EXPERIMENTS = os.path.join(ROOT, "experiments")


def _conn():
    from db import connect
    return connect()


def cmd_generate(a):
    from data_gen import generate
    conn = _conn()
    sizes = generate(conn, a.scale, a.seed)
    conn.close()
    print("Generated tables:", json.dumps(sizes))


def cmd_workload(a):
    from workload import build_workload, save_workload
    conn = _conn()
    with conn.cursor() as cur:
        cur.execute("SELECT max(id) FROM customers")
        n_customers = cur.fetchone()[0]
    conn.close()
    queries = build_workload(n_customers, a.per_template, a.seed)
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, "workload.json")
    save_workload(queries, path)
    print(f"Wrote {len(queries)} queries to {path}")


def cmd_collect(a):
    from collect import collect
    from workload import load_workload
    queries = load_workload(a.workload)
    if a.limit:
        queries = queries[: a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    conn = _conn()
    n = collect(conn, queries, a.out, repeat=a.repeat, timeout_ms=a.timeout_ms)
    conn.close()
    print(f"Wrote {n} new records to {a.out}")


def cmd_train(a):
    from train import main as train_main
    argv = ["--data", a.data, "--model", a.model, "--seed", str(a.seed)]
    if a.out:
        argv += ["--out", a.out]
    train_main(argv)


def cmd_evaluate(a):
    from evaluate import main_from_file
    out_dir = a.out or os.path.join(EXPERIMENTS, f"{a.model}_seed{a.seed}")
    result = main_from_file(a.data, a.model, out_dir, seed=a.seed, margin=a.margin)
    print(f"Report written to {out_dir}/report.md")
    print(json.dumps(result["summary_across_folds"], indent=2))


def cmd_optimize(a):
    from model import load_model
    from optimizer import SQLOptimizer
    model = load_model(a.model) if a.model else None
    conn = _conn()
    opt = SQLOptimizer(conn, model=model, margin=a.margin)
    try:
        if a.run:
            choice, cols, rows = opt.run(a.sql)
            print(f"Hint set used: {choice['hint_name']}  ({choice['reason']})")
            print(" | ".join(cols))
            for row in rows[: a.max_rows]:
                print(" | ".join(str(v) for v in row))
            if len(rows) > a.max_rows:
                print(f"... {len(rows) - a.max_rows} more rows")
        else:
            choice = opt.choose(a.sql)
            print(f"Chosen hint set: {choice['hint_name']}")
            print(f"Reason: {choice['reason']}")
            if choice.get("predicted_ms"):
                for name, p in zip(HINT_NAMES, choice["predicted_ms"]):
                    print(f"  {name:<22} predicted {p:10.2f} ms")
    finally:
        conn.close()


def cmd_hints(a):
    for i, (name, h) in enumerate(zip(HINT_NAMES, HINT_SETS)):
        print(f"{i}  {name:<22} {h if h else '(PostgreSQL default)'}")


def build_parser():
    p = argparse.ArgumentParser(prog="cli.py", description="AI SQL optimizer")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Create and fill the synthetic schema")
    g.add_argument("--scale", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=42)
    g.set_defaults(fn=cmd_generate)

    w = sub.add_parser("workload", help="Generate the query workload")
    w.add_argument("--per-template", type=int, default=40)
    w.add_argument("--seed", type=int, default=7)
    w.set_defaults(fn=cmd_workload)

    c = sub.add_parser("collect", help="Collect plans and latencies")
    c.add_argument("--workload", default=os.path.join(DATA, "workload.json"))
    c.add_argument("--out", default=os.path.join(DATA, "plans.jsonl"))
    c.add_argument("--repeat", type=int, default=DEFAULT_REPEAT)
    c.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    c.add_argument("--limit", type=int, default=0, help="Only the first N queries (0 = all)")
    c.set_defaults(fn=cmd_collect)

    t = sub.add_parser("train", help="Train a latency model")
    t.add_argument("--data", default=os.path.join(DATA, "plans.jsonl"))
    t.add_argument("--model", choices=["gbm", "treecnn"], default="gbm")
    t.add_argument("--out", default=None)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="Leave-one-template-out evaluation")
    e.add_argument("--data", default=os.path.join(DATA, "plans.jsonl"))
    e.add_argument("--model", choices=["gbm", "treecnn"], default="gbm")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--margin", type=float, default=0.05)
    e.add_argument("--out", default=None)
    e.set_defaults(fn=cmd_evaluate)

    o = sub.add_parser("optimize", help="Pick hints for a query (and optionally run it)")
    o.add_argument("sql")
    o.add_argument("--model", default=os.path.join(MODELS, "gbm.joblib"),
                   help="Model file. Pass an empty string to use the PostgreSQL default.")
    o.add_argument("--margin", type=float, default=0.05)
    o.add_argument("--run", action="store_true", help="Execute the query with the chosen hints")
    o.add_argument("--max-rows", type=int, default=20)
    o.set_defaults(fn=cmd_optimize)

    h = sub.add_parser("hints", help="List candidate hint sets")
    h.set_defaults(fn=cmd_hints)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if getattr(a, "model", None) == "":
        a.model = None
    a.fn(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
