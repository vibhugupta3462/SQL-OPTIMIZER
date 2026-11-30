"""Evaluation (week 6): leave-one-template-out.

For each query template, train on the other templates, then on the held-out template
choose a hint set per query and compare the real latency with three references:
  default  - PostgreSQL's own plan (hint set 0)
  oracle   - the best hint set in hindsight (upper bound on what selection can gain)
  chosen   - the hint set the model picked
Held-out templates are unseen shapes, so this is stricter than a random split.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from collections import defaultdict

import numpy as np

from config import HINT_NAMES, ROOT_DIR
from model import choose_index
from train import load_records, train_on


def group_by_query(records: list[dict]) -> dict:
    groups = defaultdict(lambda: {"template": None, "by_hint": {}})
    for r in records:
        g = groups[r["qid"]]
        g["template"] = r["template"]
        g["by_hint"][r["hint_id"]] = r
    return {q: g for q, g in groups.items() if 0 in g["by_hint"]}


def _fold_metrics(rows: list[dict], tol: float) -> dict:
    default = np.array([r["default_ms"] for r in rows])
    chosen = np.array([r["chosen_ms"] for r in rows])
    oracle = np.array([r["oracle_ms"] for r in rows])
    ratio = default / chosen
    return {
        "queries": len(rows),
        "total_default_ms": float(default.sum()),
        "total_chosen_ms": float(chosen.sum()),
        "total_speedup": float(default.sum() / chosen.sum()),
        "geo_mean_speedup": float(math.exp(np.mean(np.log(ratio)))),
        "selection_accuracy": float(np.mean(chosen <= (1 + tol) * oracle)),
        "regression_rate": float(np.mean(chosen > (1 + tol) * default)),
        "oracle_total_speedup": float(default.sum() / oracle.sum()),
    }


def best_fixed_hint(train_recs: list[dict]) -> int:
    """Baseline: the single hint set with the lowest total latency on the training templates."""
    totals = defaultdict(float)
    for r in train_recs:
        totals[r["hint_id"]] += r["latency_ms"]
    return min(totals, key=totals.get)


def _mean_std(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)),
            "std": float(statistics.pstdev(values)) if len(values) > 1 else 0.0}


def evaluate(records: list[dict], kind: str = "gbm", seed: int = 0,
             margin: float = 0.05, tol: float = 0.10) -> dict:
    groups = group_by_query(records)
    templates = sorted({g["template"] for g in groups.values()})
    folds, base_folds, all_rows = {}, {}, []

    for held in templates:
        train_recs = [r for r in records if r["template"] != held]
        model = train_on(train_recs, kind, seed)
        fixed = best_fixed_hint(train_recs)
        rows, base_rows = [], []
        for qid, g in groups.items():
            if g["template"] != held:
                continue
            by = g["by_hint"]
            hids = sorted(by)                       # hint 0 comes first
            preds = model.predict_plans([by[h]["plan"] for h in hids])
            pick = hids[choose_index(preds, margin)]
            default = by[0]["latency_ms"]
            oracle = min(by[h]["latency_ms"] for h in hids)
            rows.append({
                "qid": qid, "chosen_hint": HINT_NAMES[pick],
                "default_ms": default, "chosen_ms": by[pick]["latency_ms"], "oracle_ms": oracle,
            })
            fx = fixed if fixed in by else 0
            base_rows.append({
                "qid": qid, "chosen_hint": HINT_NAMES[fx],
                "default_ms": default, "chosen_ms": by[fx]["latency_ms"], "oracle_ms": oracle,
            })
        folds[held] = _fold_metrics(rows, tol)
        base_folds[held] = dict(_fold_metrics(base_rows, tol), fixed_hint=HINT_NAMES[fixed])
        all_rows.extend(rows)

    metrics = ["total_speedup", "geo_mean_speedup", "selection_accuracy", "regression_rate"]
    summary = {m: _mean_std([folds[t][m] for t in folds]) for m in metrics}
    baseline = {m: _mean_std([base_folds[t][m] for t in base_folds]) for m in metrics}
    return {
        "model": kind, "seed": seed, "margin": margin, "accuracy_tolerance": tol,
        "held_out_templates": templates,
        "summary_across_folds": summary,
        "baseline_best_fixed_hint": baseline,
        "per_fold": folds,
        "baseline_per_fold": base_folds,
        "pooled": _fold_metrics(all_rows, tol) if all_rows else {},
        "per_query": all_rows,
    }


def write_report(result: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    s = result["summary_across_folds"]
    lines = [
        f"# Evaluation: {result['model']} (seed {result['seed']}, margin {result['margin']})",
        "",
        "Leave-one-template-out. Mean and standard deviation across the held-out templates.",
        "",
        "| Metric | Mean | Std |",
        "|---|---|---|",
    ]
    for m, v in s.items():
        lines.append(f"| {m} | {v['mean']:.3f} | {v['std']:.3f} |")
    lines += ["", "Baseline: one fixed hint set chosen on the training templates.", "",
              "| Metric | Mean | Std |", "|---|---|---|"]
    for m, v in result["baseline_best_fixed_hint"].items():
        lines.append(f"| {m} | {v['mean']:.3f} | {v['std']:.3f} |")
    lines += ["", "| Held-out template | Queries | Total speedup | Geo-mean speedup | Accuracy | Regressions | Baseline total speedup |",
              "|---|---|---|---|---|---|---|"]
    for t, f_ in result["per_fold"].items():
        b = result["baseline_per_fold"][t]
        lines.append(f"| {t} | {f_['queries']} | {f_['total_speedup']:.3f} | "
                     f"{f_['geo_mean_speedup']:.3f} | {f_['selection_accuracy']:.3f} | "
                     f"{f_['regression_rate']:.3f} | {b['total_speedup']:.3f} |")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def main_from_file(data_path: str, kind: str, out_dir: str, seed: int = 0,
                   margin: float = 0.05) -> dict:
    records = load_records(data_path)
    result = evaluate(records, kind=kind, seed=seed, margin=margin)
    write_report(result, out_dir)
    return result
