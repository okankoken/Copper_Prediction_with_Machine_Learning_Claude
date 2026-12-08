"""Historical analogs: past moments that looked most like today, and what copper actually did next.

The forecast line is an average of possible paths, so it is much smoother than any real price path.
Analogs show realistic paths instead: for each past 10-day period s whose next 12 months are known,
we compare its market state with today's (returns over 1/3/12 months, distance from the 12-month mean,
volatility, LME stock change and level, 3-month spread), standardised over the whole history. The k
closest periods, at least 6 months apart from each other, are taken; their actual price paths over the
next 36 dekads are rescaled to today's price. Analogs are descriptive, not a forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import dekad as K

STATE = ("r3", "r9", "r36", "ma36_gap", "vol18", "stock_c9", "stock_z72", "spread_3m")
K_ANALOGS = 5
MIN_GAP = 18          # dekads between two analogs (6 months), so they are different episodes


def find(cu: pd.DataFrame, F: pd.DataFrame, origin: int, k: int = K_ANALOGS) -> tuple[pd.DataFrame, pd.DataFrame]:
    X = F[list(STATE)].dropna()
    Z = (X - X.mean()) / X.std(ddof=0)
    horizon = max(C.HORIZONS)
    past = Z[Z.index + horizon <= origin]                 # next 12 months fully known
    d = np.sqrt(((past - Z.loc[origin]) ** 2).mean(axis=1)).sort_values()
    picked: list[int] = []
    for s in d.index:
        if all(abs(int(s) - q) >= MIN_GAP for q in picked):
            picked.append(int(s))
        if len(picked) == k:
            break
    price = cu["price"]
    p0 = float(price.loc[origin])
    paths, info = [], []
    for rank, s in enumerate(picked, 1):
        rel = price.loc[s: s + horizon].values / price.loc[s]
        for h in range(1, horizon + 1):
            paths.append({"rank": rank, "analog_start": K.label(s), "horizon_dekads": h,
                          "period": K.label(origin + h), "usd_t": p0 * rel[h], "change_pct": (rel[h] - 1) * 100})
        info.append({"rank": rank, "analog_start": K.label(s), "analog_start_tr": K.label_tr(s),
                     "distance": float(d.loc[s]), "price_then": float(price.loc[s]),
                     "change_3m_pct": (rel[9] - 1) * 100, "change_6m_pct": (rel[18] - 1) * 100,
                     "change_12m_pct": (rel[36] - 1) * 100,
                     "max_pct": (rel[1:].max() - 1) * 100, "min_pct": (rel[1:].min() - 1) * 100,
                     **{f"state_{c}": float(X.loc[s, c]) for c in STATE}})
    now = {f"state_{c}": float(X.loc[origin, c]) for c in STATE}
    info_df = pd.DataFrame(info)
    info_df.attrs["now"] = now
    return pd.DataFrame(paths), info_df
