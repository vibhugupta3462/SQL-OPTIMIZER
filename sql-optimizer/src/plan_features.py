"""Turn EXPLAIN (FORMAT JSON) plans into numeric features.

Two representations:
  flat_features(plan)  -> fixed-length vector (used by the gradient-boosting model)
  encode_tree(plan)    -> per-node vectors plus left-child / right-sibling links
                          (used by the tree-convolution model)
"""
from __future__ import annotations

import math

import numpy as np

NODE_TYPES = [
    "Seq Scan", "Index Scan", "Index Only Scan", "Bitmap Heap Scan", "Bitmap Index Scan",
    "Hash Join", "Merge Join", "Nested Loop", "Hash", "Sort", "Incremental Sort",
    "Aggregate", "GroupAggregate", "HashAggregate", "Materialize", "Limit", "Gather",
    "Gather Merge", "Result", "Unique", "Subquery Scan", "CTE Scan", "Append", "Other",
]
_TYPE_INDEX = {t: i for i, t in enumerate(NODE_TYPES)}
_NUMERIC_KEYS = ("Startup Cost", "Total Cost", "Plan Rows", "Plan Width")

NODE_DIM = len(NODE_TYPES) + len(_NUMERIC_KEYS)
FLAT_DIM = len(NODE_TYPES) + 4 + len(_NUMERIC_KEYS)


def _log(x) -> float:
    return math.log1p(max(float(x or 0.0), 0.0))


def _type_idx(node: dict) -> int:
    return _TYPE_INDEX.get(node.get("Node Type"), _TYPE_INDEX["Other"])


def node_vector(node: dict) -> list[float]:
    vec = [0.0] * NODE_DIM
    vec[_type_idx(node)] = 1.0
    for j, key in enumerate(_NUMERIC_KEYS):
        vec[len(NODE_TYPES) + j] = _log(node.get(key))
    return vec


def _walk(node: dict, depth: int = 0):
    yield node, depth
    for child in node.get("Plans", []):
        yield from _walk(child, depth + 1)


def flat_features(plan: dict) -> np.ndarray:
    """Plan-level summary: node counts per type, size, depth, scan volume, root estimates."""
    root = plan["Plan"]
    counts = np.zeros(len(NODE_TYPES))
    n_nodes = 0
    max_depth = 0
    scan_rows = 0.0
    scan_cost = 0.0
    for node, depth in _walk(root):
        n_nodes += 1
        counts[_type_idx(node)] += 1
        max_depth = max(max_depth, depth)
        if "Scan" in node.get("Node Type", ""):
            scan_rows += _log(node.get("Plan Rows"))
            scan_cost += _log(node.get("Total Cost"))
    root_vec = node_vector(root)[len(NODE_TYPES):]
    return np.concatenate([counts, [n_nodes, max_depth, scan_rows, scan_cost], root_vec])


def encode_tree(plan: dict):
    """Binarised tree: left = first child, right = next sibling. -1 means 'none'."""
    feats: list[list[float]] = []
    left: list[int] = []
    right: list[int] = []

    def visit(node: dict) -> int:
        idx = len(feats)
        feats.append(node_vector(node))
        left.append(-1)
        right.append(-1)
        child_ids = [visit(c) for c in node.get("Plans", [])]
        if child_ids:
            left[idx] = child_ids[0]
        for a, b in zip(child_ids, child_ids[1:]):
            right[a] = b
        return idx

    visit(plan["Plan"])
    return (np.asarray(feats, dtype=np.float32),
            np.asarray(left, dtype=np.int64),
            np.asarray(right, dtype=np.int64))
