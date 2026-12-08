"""Lead-lag correlation study: how strongly is each input related to copper's *future* price?

Monthly resolution, all series:
  * x(t)        the value of the input known at the end of month t (publication lag applied),
                as a 1-month change (c1) or a 12-month change (c12);
  * lag L       the input is taken L months earlier still: x(t-L), L = 0..12;
  * horizon h   copper's change from month t to month t+h: log(P[t+h] / P[t]) of monthly average
                LME cash prices, h = 1..12.
  corr(L, h) = Spearman correlation of x(t-L) with copper's change over the next h months.

"Same month" is descriptive only: the input's change in month t against copper's change in the same
month t (no publication lag, so it is not usable for forecasting, but shows co-movement).

Overlapping h-month changes are autocorrelated, so significance uses an effective sample size
n / max(h, w) (w = 12 for 12-month changes, else 1). A relation is called *stable* when the first and
second half of the sample give the same sign. Because the best of 13 lags x 12 horizons x 2 transforms
is picked, its p-value is multiplied by SEARCH_PENALTY (an estimate of the number of effectively
independent tries among these heavily overlapping combinations) before calling it reliable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C
from . import dekad as K
from .data import _read_daily, apply_publication_lags, exogenous_raw

LAGS = tuple(range(0, 13))
HORIZONS_M = tuple(range(1, 13))
TRANSFORMS = ("c1", "c12")
MIN_OBS = 48
SEARCH_PENALTY = 20

OWN_TR = {"copper_price": "Bakır fiyatının kendisi", "copper_lme_stock": "LME bakır stoku",
          "copper_spread_3m": "Bakır 3 ay vadeli - nakit farkı"}


def monthly_copper(last_month: pd.Period) -> pd.DataFrame:
    d = _read_daily(C.COPPER_FILE)
    g = d.groupby("month")
    m = pd.DataFrame({"price": g["cash_settlement_usd_per_ton"].mean(),
                      "stock": g["copper_stock_ton"].mean(),
                      "f3m": g["copper_3_month_usd_per_ton"].mean()})
    return m[m.index <= last_month]


def _changes(x: pd.Series, kind: str) -> dict[str, pd.Series]:
    if kind == "log":
        x = np.log(x.where(x > 0))
    return {"c1": x - x.shift(1), "c12": x - x.shift(12)}


def _inputs(cm: pd.DataFrame, months: pd.PeriodIndex):
    """known[name][tr] (publication lag applied) and same[name][tr] (as dated)."""
    raw = exogenous_raw(months).reindex(months)
    known = apply_publication_lags(raw, months)
    kinds = {s.name: s.kind for s in C.SERIES}
    k_out, s_out = {}, {}
    for name in raw.columns:
        k_out[name] = _changes(known[name], kinds[name])
        s_out[name] = _changes(raw[name], kinds[name])
    own = {"copper_price": (cm["price"], "log"), "copper_lme_stock": (cm["stock"], "log"),
           "copper_spread_3m": (np.log(cm["f3m"] / cm["price"]), "level")}
    for name, (x, kind) in own.items():
        k_out[name] = s_out[name] = _changes(x.reindex(months), kind)
    return k_out, s_out


def _spearman(x: np.ndarray, y: np.ndarray):
    ok = ~(np.isnan(x) | np.isnan(y))
    n = int(ok.sum())
    if n < MIN_OBS or np.nanstd(x[ok]) == 0:
        return np.nan, n, np.nan, np.nan
    xs, ys = x[ok], y[ok]
    r = stats.spearmanr(xs, ys)[0]
    half = n // 2
    r1 = stats.spearmanr(xs[:half], ys[:half])[0]
    r2 = stats.spearmanr(xs[half:], ys[half:])[0]
    return r, n, r1, r2


def _pvalue(r: float, n: int, w: int) -> float:
    if np.isnan(r):
        return np.nan
    n_eff = max(n / w, 4.0)
    t = r * np.sqrt((n_eff - 2) / max(1 - r * r, 1e-9))
    return float(2 * stats.t.sf(abs(t), df=n_eff - 2))


def label(name: str) -> str:
    return OWN_TR.get(name) or C.SERIES_TR.get(name, name)


def family(name: str) -> str:
    if name in OWN_TR:
        return "copper"
    return next((s.family for s in C.SERIES if s.name == name), "other")


def analyze(origin_dekad: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all correlations, one summary row per input)."""
    last = K.ref_month(origin_dekad)          # last completed month at the forecast origin
    cm = monthly_copper(last)
    months = pd.period_range(cm.index.min(), last, freq="M")
    cm = cm.reindex(months)
    lp = np.log(cm["price"])
    fut = {h: (lp.shift(-h) - lp).values for h in HORIZONS_M}
    same = {"c1": (lp - lp.shift(1)).values, "c12": (lp - lp.shift(12)).values}
    known, dated = _inputs(cm, months)

    rows, summary = [], []
    for name in known:
        best, short = None, None
        same_c = {}
        for tr in TRANSFORMS:
            r, n, _, _ = _spearman(dated[name][tr].values, same[tr])
            same_c[tr] = (r, n)
            w = 12 if tr == "c12" else 1
            x = known[name][tr]
            for L in LAGS:
                xl = x.shift(L).values
                for h in HORIZONS_M:
                    r, n, r1, r2 = _spearman(xl, fut[h])
                    if np.isnan(r):
                        continue
                    p = _pvalue(r, n, max(h, w))
                    stable = bool(np.sign(r1) == np.sign(r2) == np.sign(r))
                    rows.append((name, tr, L, h, r, n, p, r1, r2, stable))
                    score = abs(r) if stable else abs(r) * 0.5
                    cand = (score, tr, L, h, r, n, p, stable)
                    if best is None or score > best[0]:
                        best = cand
                    if h <= 3 and (short is None or score > short[0]):
                        short = cand
        first = known[name]["c1"].first_valid_index()
        summary.append({
            "series": name, "label": label(name), "family": family(name),
            "family_tr": C.FAMILY_TR.get(family(name), family(name)),
            "same_month_c1": same_c["c1"][0], "same_month_c12": same_c["c12"][0],
            "best_transform": best[1] if best else None, "best_lag": best[2] if best else None,
            "best_horizon": best[3] if best else None, "best_corr": best[4] if best else np.nan,
            "best_n": best[5] if best else 0, "best_p": best[6] if best else np.nan,
            "best_stable": best[7] if best else False,
            "short_transform": short[1] if short else None, "short_lag": short[2] if short else None,
            "short_horizon": short[3] if short else None, "short_corr": short[4] if short else np.nan,
            "short_p": short[6] if short else np.nan, "short_stable": short[7] if short else False,
            "first_month": str(first) if first is not None else None,
        })
    allc = pd.DataFrame(rows, columns=["series", "transform", "lag", "horizon", "corr", "n", "p",
                                       "corr_first_half", "corr_second_half", "stable"])
    for c in ("corr", "corr_first_half", "corr_second_half"):
        allc[c] = allc[c].round(3)
    allc["p"] = allc["p"].round(4)
    summ = pd.DataFrame(summary)
    summ["strength"] = pd.cut(summ["best_corr"].abs(), [0, 0.15, 0.3, 0.5, 1.0],
                              labels=["zayıf", "orta", "güçlü", "çok güçlü"], include_lowest=True).astype(str)
    summ["best_p_adj"] = (summ["best_p"] * SEARCH_PENALTY).clip(upper=1)
    summ["short_p_adj"] = (summ["short_p"] * SEARCH_PENALTY).clip(upper=1)
    summ.loc[~summ["best_stable"].astype(bool) | (summ["best_p_adj"] > 0.05), "strength"] = "güvenilmez"
    summ["reliable"] = summ["strength"] != "güvenilmez"
    return allc, summ.sort_values("best_corr", key=lambda s: -s.abs()).reset_index(drop=True)
