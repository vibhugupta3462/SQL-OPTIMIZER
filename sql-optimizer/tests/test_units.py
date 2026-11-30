"""Unit tests that need no database."""
import numpy as np
import pytest

from config import ALLOWED_GUCS, HINT_NAMES, HINT_SETS
from db import apply_hints, check_select
from model import choose_index
from plan_features import FLAT_DIM, NODE_DIM, encode_tree, flat_features
from workload import TEMPLATES, build_workload


def _plan():
    # Hand-written plan in the shape EXPLAIN (FORMAT JSON) returns.
    return {"Plan": {
        "Node Type": "Hash Join", "Startup Cost": 1.0, "Total Cost": 100.0,
        "Plan Rows": 50, "Plan Width": 8,
        "Plans": [
            {"Node Type": "Seq Scan", "Startup Cost": 0, "Total Cost": 40,
             "Plan Rows": 1000, "Plan Width": 4},
            {"Node Type": "Hash", "Startup Cost": 2, "Total Cost": 30,
             "Plan Rows": 200, "Plan Width": 4,
             "Plans": [{"Node Type": "Index Scan", "Startup Cost": 0, "Total Cost": 8,
                        "Plan Rows": 200, "Plan Width": 4}]},
        ],
    }}


def test_check_select_accepts_single_select():
    assert check_select("  SELECT 1;  ") == "SELECT 1"
    assert check_select("with x as (select 1) select * from x") .startswith("with")


@pytest.mark.parametrize("bad", ["DROP TABLE t", "SELECT 1; DROP TABLE t", "DELETE FROM t"])
def test_check_select_rejects_writes_and_multi_statements(bad):
    with pytest.raises(ValueError):
        check_select(bad)


def test_hint_sets_are_valid_and_default_first():
    assert HINT_SETS[0] == {}
    assert len(HINT_NAMES) == len(HINT_SETS)
    for h in HINT_SETS:
        assert set(h) <= ALLOWED_GUCS
        assert set(h.values()) <= {"on", "off"}


def test_apply_hints_rejects_unknown_switch():
    class FakeCur:
        def execute(self, sql):
            pass
    with pytest.raises(ValueError):
        apply_hints(FakeCur(), {"work_mem": "off"})


def test_flat_features_has_fixed_length():
    v = flat_features(_plan())
    assert v.shape == (FLAT_DIM,)
    assert np.all(np.isfinite(v))


def test_encode_tree_links_children_and_siblings():
    feats, left, right = encode_tree(_plan())
    assert feats.shape == (4, NODE_DIM)
    # node 0 = Hash Join: first child is node 1 (Seq Scan), which has sibling node 2 (Hash)
    assert left[0] == 1
    assert right[1] == 2
    assert right[2] == -1
    # node 2 = Hash has child node 3 (Index Scan)
    assert left[2] == 3


def test_choose_index_keeps_default_within_margin():
    # best candidate is only 2% faster than default: keep default at 5% margin
    assert choose_index([100.0, 98.0, 120.0], margin=0.05) == 0
    # 20% faster: take it
    assert choose_index([100.0, 80.0, 120.0], margin=0.05) == 1
    # no margin: take the argmin
    assert choose_index([100.0, 98.0, 120.0], margin=0.0) == 1


def test_workload_is_deterministic_and_covers_templates():
    a = build_workload(n_customers=1000, per_template=3, seed=1)
    b = build_workload(n_customers=1000, per_template=3, seed=1)
    assert a == b
    assert {q["template"] for q in a} == set(TEMPLATES)
    assert len(a) == 3 * len(TEMPLATES)
    assert all(q["sql"].lstrip().upper().startswith("SELECT") for q in a)
