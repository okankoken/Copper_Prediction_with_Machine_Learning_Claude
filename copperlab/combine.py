"""The published forecast: a performance-weighted combination of all ML experts.

At origin t and horizon h each expert's weight comes from its squared errors on forecasts made in
the previous WINDOW dekads whose outcome was already known at t (s + h <= t). Weights are 1/MSE,
normalised, and shrunk halfway towards equal weights (pure 1/MSE weights chase noise). With fewer
than MIN_OBS matured errors the experts get equal weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

WINDOW = 108          # 3 years of dekads
MIN_OBS = 24
SHRINK = 0.5


def combine(preds: pd.DataFrame, models=C.ML_EXPERTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(combined forecast records as model C.FORECAST, weights per origin/horizon/model)."""
    out, wrows = [], []
    p = preds[preds["model"].isin(models)]
    for h, g in p.groupby("horizon"):
        yhat = g.pivot_table(index="origin", columns="model", values="yhat")
        y = g.groupby("origin")["y"].first().reindex(yhat.index)
        n_train = g.groupby("origin")["n_train"].max().reindex(yhat.index)
        err2 = yhat.sub(y, axis=0) ** 2
        origins = yhat.index.to_numpy()
        for i, t in enumerate(origins):
            now = yhat.iloc[i].dropna()
            if now.empty:
                continue
            past = err2.loc[(origins + h <= t) & (origins >= t - WINDOW), now.index]
            cnt = past.notna().sum()
            mse = past.mean()
            if (cnt >= MIN_OBS).all() and (mse > 0).all():
                w = (1 / mse) / (1 / mse).sum()
                w = SHRINK / len(now) + (1 - SHRINK) * w
            else:
                w = pd.Series(1 / len(now), index=now.index)
            val = float((w * now).sum())
            out.append({"origin": int(t), "horizon": int(h), "target": int(t + h), "model": C.FORECAST, "yhat": val,
                        "y": float(y.iloc[i]) if pd.notna(y.iloc[i]) else np.nan, "n_train": int(n_train.iloc[i])})
            wrows += [{"origin": int(t), "horizon": int(h), "model": m, "weight": float(v)} for m, v in w.items()]
    return pd.DataFrame(out), pd.DataFrame(wrows)
