"""Deep learning experts (PyTorch, CPU): one network predicts all 36 horizons at once.

  nn_mlp   feed-forward network  inputs(t) -> 64 -> 32 -> 36 horizons
  nn_gru   recurrent network     inputs(t-5 .. t) -> GRU(24) -> 36 horizons

Inputs: copper's own features + the union of the correlation-screened inputs for 3, 6 and 12 months
at the training origin. Training targets that had not matured at the origin (s + h > origin) are
masked out of the loss, so nothing from the future is used. Each target is scaled by its standard
deviation so all horizons weigh the same. Weight decay + dropout + an average of N_SEEDS networks
keep the small sample (a few hundred dekads) from being memorised.

Networks are re-trained once a month (every third dekad) and reused for the next two dekad origins,
which only ever uses older information.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .selected import Wide, _z, select

NN_MODELS = ("nn_mlp", "nn_gru")
SEQ = 6
N_SEEDS = 5
EPOCHS = 250
SCREEN_H = (9, 18, 36)
SCREEN_K = 12


def _features(W: Wide, t0: int, Y: pd.DataFrame) -> list[int]:
    cols: list[int] = []
    for h in SCREEN_H:
        s = select(W, t0, h, Y, k=SCREEN_K)
        if s is not None:
            cols += [j for j, *_ in s[2] if j not in cols]
    return cols


def _nets(n_in: int, kind: str):
    import torch
    from torch import nn

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, len(C.HORIZONS)))

        def forward(self, x):
            return self.f(x[:, -1, :])

    class GRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.g = nn.GRU(n_in, 24, batch_first=True)
            self.d = nn.Dropout(0.2)
            self.o = nn.Linear(24, len(C.HORIZONS))

        def forward(self, x):
            out, _ = self.g(x)
            return self.o(self.d(out[:, -1, :]))

    return (MLP if kind == "nn_mlp" else GRU)(), torch


def _train_predict(kind: str, Xs: np.ndarray, T: np.ndarray, Mk: np.ndarray, Xp: np.ndarray, seed: int) -> np.ndarray:
    import torch
    torch.manual_seed(seed)                      # before the net is built, so initial weights are reproducible
    net, _ = _nets(Xs.shape[2], kind)
    x = torch.tensor(Xs, dtype=torch.float32)
    t = torch.tensor(np.nan_to_num(T), dtype=torch.float32)
    m = torch.tensor(Mk, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
    net.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = (((net(x) - t) ** 2) * m).sum() / m.sum()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(Xp, dtype=torch.float32)).numpy()


def run_block(ts: list[int], W: Wide, Y: pd.DataFrame) -> list[dict]:
    """Train at ts[0], predict at every origin in ts."""
    import torch
    torch.set_num_threads(1)
    t0 = ts[0]
    if t0 not in W.pos:
        return []
    rows = W.rows(t0)
    rows = rows[rows >= rows.min() + SEQ - 1]
    cols = _features(W, t0, Y)
    pos = np.array([W.pos[int(s)] for s in rows])
    X = np.hstack([W.own, W.cand[:, cols]])
    Ztr, _ = _z(X[pos], X[pos[:1]])
    mu, sd = np.nanmean(X[pos], 0), np.nanstd(X[pos], 0)
    sd = np.where((sd == 0) | np.isnan(sd), 1.0, sd)
    Zall = np.nan_to_num((X - mu) / sd)

    T = np.full((len(rows), len(C.HORIZONS)), np.nan)
    for k, h in enumerate(C.HORIZONS):
        ok = (rows + h) <= t0
        T[ok, k] = Y[h].reindex(rows[ok]).to_numpy(float)
    Mk = (~np.isnan(T)).astype(float)
    if Mk[:, -1].sum() < C.MIN_TRAIN:
        return []
    scale = np.nanstd(T, 0)
    scale = np.where((scale == 0) | np.isnan(scale), 1.0, scale)
    Tn = T / scale

    def seqs(p: np.ndarray) -> np.ndarray:
        return np.stack([Zall[i - SEQ + 1:i + 1] for i in p])

    Xs = seqs(pos)
    pred_pos = [W.pos[t] for t in ts if t in W.pos and W.own_ok[W.pos[t]]]
    pred_t = [t for t in ts if t in W.pos and W.own_ok[W.pos[t]]]
    Xp = seqs(np.array(pred_pos))
    out = []
    for kind in NN_MODELS:
        P = np.mean([_train_predict(kind, Xs, Tn, Mk, Xp, C.RANDOM_STATE + s) for s in range(N_SEEDS)], axis=0) * scale
        for i, t in enumerate(pred_t):
            for k, h in enumerate(C.HORIZONS):
                a = Y[h].get(t, np.nan)
                out.append({"origin": t, "horizon": h, "target": t + h, "model": kind, "yhat": float(P[i, k]),
                            "y": float(a) if pd.notna(a) else np.nan, "n_train": int(Mk[:, k].sum())})
    return out
