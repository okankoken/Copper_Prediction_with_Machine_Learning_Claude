"""Monthly indicators from the source project's historical headline archive (2009-).

The archive mixes collectors (FNSPID symbol archive, Google News index, publisher feeds), so raw
counts jump when a collector starts or stops. We therefore mostly use *shares* of copper-relevant
headlines: the average rule-based price impact, the share pointing up / down and the share about
supply cuts. A headline counts in the month it became available (`available_at`), never earlier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .headlines import clean, score_frame


def build() -> pd.DataFrame:
    src = C.DATA_RAW / C.NEWS_HISTORY_RAW
    out_path = C.ROOT / "data" / C.NEWS_HISTORY_FILE
    if not src.exists():
        return pd.read_csv(out_path) if out_path.exists() else pd.DataFrame()
    h = pd.read_csv(src, usecols=["title", "available_at", "url", "channel"])
    h = h.dropna(subset=["title", "available_at"])
    h["date"] = pd.to_datetime(h["available_at"], utc=True, format="mixed").dt.tz_localize(None)
    h, _ = clean(h)
    h = score_frame(h)
    h["month"] = h["date"].dt.to_period("M")
    g = h.groupby("month")
    m = pd.DataFrame({
        "impact_net": g["impact"].mean(),
        "up_share": g["direction"].apply(lambda d: (d == "up").mean()),
        "down_share": g["direction"].apply(lambda d: (d == "down").mean()),
        "supply_cut_share": g["reason"].apply(lambda r: r.str.contains("arz kesintisi").mean()),
        "log_count": np.log1p(g.size()),
        "n": g.size(),
    })
    m = m[m["n"] >= 5]   # too few headlines -> no reliable share
    m.index = m.index.astype(str)
    m.index.name = "date"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out_path)
    return m
