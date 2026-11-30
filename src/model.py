"""Latency models (week 4 of the plan).

Every model implements the same interface:
    fit(plans, latencies_ms) -> self
    predict_plans(plans)     -> np.ndarray of predicted latencies in ms
    save(path) / load(path)
"""
from __future__ import annotations

import numpy as np

from plan_features import flat_features


class GBMModel:
    """Gradient-boosted trees on flat plan features. Target: log(1 + latency)."""

    kind = "gbm"

    def __init__(self, seed: int = 0):
        from sklearn.ensemble import HistGradientBoostingRegressor

        self.seed = seed
        self.reg = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
            min_samples_leaf=10, l2_regularization=1.0, random_state=seed,
        )

    def featurize(self, plans: list[dict]) -> np.ndarray:
        return np.vstack([flat_features(p) for p in plans])

    def fit(self, plans, latencies_ms):
        X = self.featurize(plans)
        y = np.log1p(np.asarray(latencies_ms, dtype=float))
        self.reg.fit(X, y)
        return self

    def predict_plans(self, plans):
        if not plans:
            return np.array([])
        return np.expm1(self.reg.predict(self.featurize(plans)))

    def save(self, path: str) -> None:
        import joblib

        joblib.dump({"seed": self.seed, "reg": self.reg}, path)

    @classmethod
    def load(cls, path: str) -> "GBMModel":
        import joblib

        blob = joblib.load(path)
        model = cls(seed=blob["seed"])
        model.reg = blob["reg"]
        return model


def choose_index(predicted_ms, margin: float = 0.0) -> int:
    """Pick a candidate by prediction. Index 0 is the default plan.

    Falls back to the default unless the best candidate is predicted to be at least
    `margin` (a fraction, e.g. 0.05) faster. This limits regressions from model noise.
    """
    preds = np.asarray(predicted_ms, dtype=float)
    best = int(np.argmin(preds))
    if best != 0 and preds[best] > preds[0] * (1.0 - margin):
        return 0
    return best


def load_model(path: str):
    """Dispatch on file suffix: .joblib -> GBM, .pt -> tree convolution (needs torch)."""
    if str(path).endswith(".pt"):
        from model_treecnn import TreeCNNModel

        return TreeCNNModel.load(path)
    return GBMModel.load(path)
