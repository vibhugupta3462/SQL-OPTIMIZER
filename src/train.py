"""Train a latency model from collected records (week 4-5 of the plan)."""
from __future__ import annotations

import argparse
import json
import os
import sys

from model import GBMModel
from config import ROOT_DIR


def load_records(path: str) -> list[dict]:
    with open(path) as f:
        recs = [json.loads(line) for line in f]
    return [r for r in recs if "plan" in r]  # drop rows that failed during collection


def make_model(kind: str, seed: int = 0):
    if kind == "gbm":
        return GBMModel(seed=seed)
    if kind == "treecnn":
        from model_treecnn import TreeCNNModel
        return TreeCNNModel(seed=seed)
    raise ValueError(f"Unknown model kind: {kind}")


def train_on(records: list[dict], kind: str = "gbm", seed: int = 0):
    plans = [r["plan"] for r in records]
    latencies = [r["latency_ms"] for r in records]
    return make_model(kind, seed).fit(plans, latencies)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Train a latency model")
    p.add_argument("--data", default=os.path.join(ROOT_DIR, "data", "plans.jsonl"))
    p.add_argument("--model", choices=["gbm", "treecnn"], default="gbm")
    p.add_argument("--out", default=None, help="Output path (.joblib for gbm, .pt for treecnn)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    out = a.out or os.path.join(ROOT_DIR, "models",
                                "gbm.joblib" if a.model == "gbm" else "treecnn.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    records = load_records(a.data)
    print(f"Training {a.model} on {len(records)} plan records")
    model = train_on(records, a.model, a.seed)
    model.save(out)
    print(f"Saved model to {out}")


if __name__ == "__main__":
    sys.exit(main())
