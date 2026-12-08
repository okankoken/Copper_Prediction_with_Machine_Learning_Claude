"""Correlation screening of a wide candidate set, done inside every training window.

Candidates: for every input series, its 1-, 3- and 12-month change, taken 0, 1, 2, 3, 6 or 12 months
back (on top of its publication lag), mapped to dekads (dekad t sees the last month completed by its
end). At an origin t and horizon h the screen looks only at training rows s with s + h <= t, so the
choice of inputs never uses information from after t.

A candidate is kept when
  * it has values on at least MIN_COVERAGE of the training rows and at t itself,
  * its correlation with the h-dekad-ahead copper change has the same sign in the older and the
    newer half of the training rows (a relation that flips is noise),
and candidates are ranked by the weaker of the two half-sample correlations. Near-duplicates
(|corr| > MAX_REDUNDANCY with an already chosen input, e.g. the same series one month apart) are skipped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import dekad as K

TRANSFORMS = {"c1": 1, "c3": 3, "c12": 12}
EXTRA_LAGS = (0, 1, 2, 3, 6, 12)
TOP_K = 20
MIN_COVERAGE = 0.75
MAX_REDUNDANCY = 0.85
TR_TR = {"c1": "1 aylık değişim", "c3": "3 aylık değişim", "c12": "12 aylık değişim"}


def candidates(exo: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    kinds = {s.name: s.kind for s in C.SERIES}
    cols = {}
    for name in exo.columns:
        x = exo[name]
        if kinds[name] == "log":
            x = np.log(x.where(x > 0))
        for tr, w in TRANSFORMS.items():
            c = x - x.shift(w)
            for L in EXTRA_LAGS:
                cols[f"{name}__{tr}_L{L}"] = c.shift(L)
    m = pd.DataFrame(cols, index=exo.index)
    m = m.where(np.isfinite(m))
    out = m.reindex([K.ref_month(int(n)) for n in index])
    out.index = index
    return out.astype("float32")


def parse(feature: str) -> tuple[str, str, int]:
    name, rest = feature.split("__")
    tr, lag = rest.split("_L")
    return name, tr, int(lag)


def describe(feature: str) -> str:
    name, tr, lag = parse(feature)
    when = "en son ay" if lag == 0 else f"{lag} ay önceki"
    return f"{C.SERIES_TR.get(name, name)} — {TR_TR[tr]} ({when})"


def _corr(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column-wise Pearson correlation with pairwise-complete rows; returns (corr, n)."""
    M = ~np.isnan(X)
    n = M.sum(0).astype(float)
    Xz = np.where(M, X, 0.0)
    Y = np.where(M, y[:, None], 0.0)
    sx, sy = Xz.sum(0), Y.sum(0)
    sxx, syy, sxy = (Xz * Xz).sum(0), (Y * Y).sum(0), (Xz * Y).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n * sxy - sx * sy) / np.sqrt((n * sxx - sx * sx) * (n * syy - sy * sy))
    return np.where(n >= 24, r, np.nan), n


def screen(X: np.ndarray, y: np.ndarray, now: np.ndarray, k: int = TOP_K) -> list[tuple[int, float, float, float]]:
    """Indices of the chosen columns of X (training rows in time order) with (corr, corr_old, corr_new)."""
    n_rows = len(y)
    r, n = _corr(X, y)
    half = n_rows // 2
    r1, _ = _corr(X[:half], y[:half])
    r2, _ = _corr(X[half:], y[half:])
    ok = (n >= MIN_COVERAGE * n_rows) & ~np.isnan(now) & (np.sign(r1) == np.sign(r2)) & (np.sign(r) == np.sign(r1))
    score = np.where(ok, np.minimum(np.abs(r1), np.abs(r2)), -1.0)
    order = np.argsort(-score)
    chosen: list[int] = []
    filled = None
    for j in order:
        if score[j] <= 0 or len(chosen) >= k:
            break
        col = X[:, j]
        col = np.where(np.isnan(col), np.nanmean(col), col)
        if chosen:
            if filled is None:
                filled = []
            sd = col.std()
            if sd == 0:
                continue
            dup = False
            for f in filled:
                if abs(np.corrcoef(col, f)[0, 1]) > MAX_REDUNDANCY:
                    dup = True
                    break
            if dup:
                continue
            filled.append(col)
        else:
            filled = [col]
        chosen.append(j)
    return [(j, float(r[j]), float(r1[j]), float(r2[j])) for j in chosen]
