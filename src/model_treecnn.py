"""Tree-convolution latency model (week 5 of the plan). Requires PyTorch.

Experimental: this module was NOT executed in the environment where the rest of the
project was tested, because PyTorch was unavailable there. The GBM path is the verified
baseline. Run `python cli.py train --model treecnn` after `pip install torch`, and
compare results with GBM before relying on it.
"""
from __future__ import annotations

import numpy as np

from plan_features import NODE_DIM, encode_tree


def _pad_batch(trees):
    """Stack trees into padded tensors. Row 0 of each tree is an all-zero pad row."""
    import torch

    n_max = max(t[0].shape[0] for t in trees) + 1
    B = len(trees)
    X = np.zeros((B, n_max, NODE_DIM), np.float32)
    L = np.zeros((B, n_max), np.int64)
    R = np.zeros((B, n_max), np.int64)
    M = np.zeros((B, n_max), np.float32)
    for b, (feats, left, right) in enumerate(trees):
        n = feats.shape[0]
        X[b, 1:n + 1] = feats
        L[b, 1:n + 1] = np.where(left >= 0, left + 1, 0)
        R[b, 1:n + 1] = np.where(right >= 0, right + 1, 0)
        M[b, 1:n + 1] = 1.0
    return (torch.tensor(X), torch.tensor(L), torch.tensor(R), torch.tensor(M))


def _build_net(hidden: int):
    import torch
    import torch.nn as nn

    class TreeConv(nn.Module):
        def __init__(self, cin: int, cout: int):
            super().__init__()
            self.self_w = nn.Linear(cin, cout)
            self.left_w = nn.Linear(cin, cout, bias=False)
            self.right_w = nn.Linear(cin, cout, bias=False)

        def forward(self, x, L, R):
            c = x.size(-1)
            xl = torch.gather(x, 1, L.unsqueeze(-1).expand(-1, -1, c))
            xr = torch.gather(x, 1, R.unsqueeze(-1).expand(-1, -1, c))
            return torch.relu(self.self_w(x) + self.left_w(xl) + self.right_w(xr))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c1 = TreeConv(NODE_DIM, hidden)
            self.c2 = TreeConv(hidden, hidden)
            self.c3 = TreeConv(hidden, hidden // 2)
            self.head = nn.Sequential(
                nn.Linear(hidden // 2, hidden // 2), nn.ReLU(), nn.Linear(hidden // 2, 1))

        def forward(self, X, L, R, M):
            m = M.unsqueeze(-1)
            h = self.c1(X, L, R) * m
            h = self.c2(h, L, R) * m
            h = self.c3(h, L, R) * m
            pooled = h.masked_fill(m == 0, -1e9).max(dim=1).values  # dynamic max pooling
            return self.head(pooled).squeeze(-1)

    return Net()


class TreeCNNModel:
    kind = "treecnn"

    def __init__(self, hidden: int = 64, epochs: int = 60, lr: float = 1e-3,
                 batch_size: int = 32, seed: int = 0):
        self.hidden, self.epochs, self.lr = hidden, epochs, lr
        self.batch_size, self.seed = batch_size, seed
        self.net = None
        self.mu = None
        self.sd = None

    def featurize(self, plans):
        return [encode_tree(p) for p in plans]

    def _normalize(self, trees):
        return [((f - self.mu) / self.sd, l, r) for f, l, r in trees]

    def fit(self, plans, latencies_ms):
        import torch

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        trees = self.featurize(plans)
        all_feats = np.vstack([t[0] for t in trees])
        self.mu = all_feats.mean(axis=0)
        self.sd = all_feats.std(axis=0) + 1e-6
        trees = self._normalize(trees)
        y = torch.tensor(np.log1p(np.asarray(latencies_ms, dtype=float)), dtype=torch.float32)

        self.net = _build_net(self.hidden)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        self.net.train()
        n = len(trees)
        for _ in range(self.epochs):
            order = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = order[s:s + self.batch_size]
                X, L, R, M = _pad_batch([trees[i] for i in idx])
                pred = self.net(X, L, R, M)
                loss = torch.nn.functional.mse_loss(pred, y[torch.as_tensor(idx)])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def predict_plans(self, plans):
        import torch

        if not plans:
            return np.array([])
        trees = self._normalize(self.featurize(plans))
        out = []
        with torch.no_grad():
            for s in range(0, len(trees), 256):
                X, L, R, M = _pad_batch(trees[s:s + 256])
                out.append(self.net(X, L, R, M).numpy())
        return np.expm1(np.concatenate(out))

    def save(self, path: str) -> None:
        import torch

        torch.save({"state": self.net.state_dict(), "mu": self.mu, "sd": self.sd,
                    "hidden": self.hidden, "seed": self.seed}, path)

    @classmethod
    def load(cls, path: str) -> "TreeCNNModel":
        import torch

        blob = torch.load(path, weights_only=False)
        model = cls(hidden=blob["hidden"], seed=blob["seed"])
        model.mu, model.sd = blob["mu"], blob["sd"]
        model.net = _build_net(blob["hidden"])
        model.net.load_state_dict(blob["state"])
        model.net.eval()
        return model
