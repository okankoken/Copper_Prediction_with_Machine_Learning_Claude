"""Models on correlation-screened inputs (re-screened at every origin and horizon).

  enet_sel   ElasticNet, penalty chosen by purged time-series CV inside the training window
  et_sel     ExtraTrees (randomised decision-tree forest)
  lgbm_sel   LightGBM gradient boosting
Each sees copper's own features plus the TOP_K screened inputs for that horizon.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNetCV

from . import config as C
from .experts import LGBM_DEFAULT, _SKL, _lgbm, purged_cv, training_rows
from .features import OWN_FEATURES
from .screen import screen

SEL_MODELS = ("enet_sel", "et_sel", "lgbm_sel")
ALPHAS = {"alphas": 20} if _SKL >= (1, 7) else {"n_alphas": 20}


class Wide:
    """Own features + candidate matrix as arrays, rows aligned to the dekad index."""

    def __init__(self, F: pd.DataFrame, Cand: pd.DataFrame):
        self.index = F.index
        self.pos = {int(n): i for i, n in enumerate(F.index)}
        self.own = F[list(OWN_FEATURES)].to_numpy(float)
        self.cand = Cand.reindex(F.index).to_numpy(np.float64)
        self.names = list(Cand.columns)
        self.own_ok = ~np.isnan(self.own).any(axis=1)

    def rows(self, t: int) -> pd.Index:
        idx = self.index[(self.index <= t)]
        return idx[self.own_ok[[self.pos[int(n)] for n in idx]]]


def _z(train: np.ndarray, now: np.ndarray):
    mu = np.nanmean(train, 0)
    sd = np.nanstd(train, 0)
    sd = np.where((sd == 0) | np.isnan(sd), 1.0, sd)
    a = np.nan_to_num((train - mu) / sd)
    b = np.nan_to_num((now - mu) / sd)
    return a, b


def select(W: Wide, t: int, h: int, Y: pd.DataFrame, k: int | None = None):
    rows = W.rows(t)
    y = Y[h]
    cand = training_rows(rows, y, t, h)
    if len(cand) < C.MIN_TRAIN:
        return None
    p = [W.pos[int(s)] for s in cand]
    chosen = screen(W.cand[p], y.loc[cand].to_numpy(float), W.cand[W.pos[t]], **({"k": k} if k else {}))
    return cand, p, chosen


def run_origin_sel(t: int, W: Wide, Y: pd.DataFrame, details: bool = False):
    if t not in W.pos or not W.own_ok[W.pos[t]]:
        return [], []
    records, picks = [], []
    pt = W.pos[t]
    for h in C.HORIZONS:
        s = select(W, t, h, Y)
        if s is None:
            continue
        cand, p, chosen = s
        cols = [j for j, *_ in chosen]
        ytr = Y[h].loc[cand].to_numpy(float)
        Xtr = np.hstack([W.own[p], W.cand[p][:, cols]])
        Xt = np.hstack([W.own[pt], W.cand[pt, cols]])[None, :]
        Ztr, Zt = _z(Xtr, Xt)
        preds = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            en = ElasticNetCV(l1_ratio=[0.3, 0.7, 1.0], **ALPHAS, cv=purged_cv(len(cand), h, 3), max_iter=5000,
                              random_state=C.RANDOM_STATE).fit(Ztr, ytr)
            preds["enet_sel"] = float(en.predict(Zt)[0])
            et = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=15, max_features=0.5, n_jobs=1,
                                     random_state=C.RANDOM_STATE).fit(Ztr, ytr)
            preds["et_sel"] = float(et.predict(Zt)[0])
            gb = _lgbm(**LGBM_DEFAULT).fit(Xtr, ytr)
            preds["lgbm_sel"] = float(gb.predict(Xt)[0])
        actual = Y[h].loc[t]
        for model, value in preds.items():
            records.append({"origin": t, "horizon": h, "target": t + h, "model": model, "yhat": value,
                            "y": float(actual) if pd.notna(actual) else np.nan, "n_train": len(cand)})
        for rank, (j, r, r1, r2) in enumerate(chosen):
            row = {"origin": t, "horizon": h, "feature": W.names[j], "rank": rank + 1, "corr": r}
            if details:
                col = W.cand[p][:, j]
                mu, sd = np.nanmean(col), np.nanstd(col)
                z = (W.cand[pt, j] - mu) / sd if sd > 0 else 0.0
                row.update({"corr_old_half": r1, "corr_new_half": r2, "value_z": float(z),
                            "signal": float(np.sign(r) * z),
                            "enet_coef": float(en.coef_[len(OWN_FEATURES) + rank])})
            picks.append(row)
    return records, picks
