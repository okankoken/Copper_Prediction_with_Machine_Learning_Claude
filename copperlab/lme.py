"""LME prices and stocks straight from Westmetall (the same public source the source project uses).

`update()` downloads the recent years of daily cash, 3-month and stock values for copper and the
five other LME base metals and merges them into the raw files in data/raw/market/, keeping the
older history from the snapshot. Newer Westmetall values win on overlapping dates.
"""
from __future__ import annotations

import io
import time

import pandas as pd
import requests

from . import config as C

URL = "https://www.westmetall.com/en/markdaten.php"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/151 Safari/537.36",
           "Accept-Language": "en,en-US;q=0.9"}
COPPER_COLS = ["cash_settlement_usd_per_ton", "copper_3_month_usd_per_ton", "copper_stock_ton"]
OTHERS = {"aluminum": "LME_Al_cash", "nickel": "LME_Ni_cash", "zinc": "LME_Zn_cash", "lead": "LME_Pb_cash",
          "tin": "LME_Sn_cash"}
OTHER_FILE = "market/lme_other_metals_daily.csv"


def fetch_year(field: str, year: int) -> pd.DataFrame:
    """One Westmetall year table: date + cash, 3-month, stock."""
    r = requests.get(URL, params={"action": "table", "field": field, "year": year}, headers=HEADERS, timeout=60)
    r.raise_for_status()
    t = pd.read_html(io.StringIO(r.text))[0]
    if t.shape[1] != 4:
        raise ValueError(f"unexpected Westmetall table for {field} {year}: {list(t.columns)}")
    t.columns = ["date", "cash", "m3", "stock"]
    t = t[t["date"].astype(str).str.lower() != "date"]
    t["date"] = pd.to_datetime(t["date"], format="%d. %B %Y", errors="coerce")
    for c in ("cash", "m3", "stock"):
        t[c] = pd.to_numeric(t[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    return t.dropna(subset=["date"]).drop_duplicates("date").sort_values("date")


def _merge(path, new: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame(columns=new.columns)
    out = pd.concat([old[~old["date"].isin(new["date"])], new], ignore_index=True)
    out = out.sort_values("date").reset_index(drop=True)
    out.to_csv(path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    return out


def update(years: int = 2, log=print) -> dict:
    today = pd.Timestamp.today()
    ys = list(range(today.year - years + 1, today.year + 1))
    cu = pd.concat([fetch_year("LME_Cu_cash", y) for y in ys])
    cu = cu.rename(columns=dict(zip(["cash", "m3", "stock"], COPPER_COLS)))
    merged = _merge(C.DATA_RAW / C.COPPER_FILE, cu[["date", *COPPER_COLS]])
    parts = []
    for metal, field in OTHERS.items():
        t = pd.concat([fetch_year(field, y) for y in ys]).set_index("date")
        t.columns = [f"{metal}_cash_usd_per_ton", f"{metal}_3_month_usd_per_ton", f"{metal}_stock_ton"]
        parts.append(t)
        time.sleep(0.3)
    others = pd.concat(parts, axis=1).reset_index()
    old_cols = pd.read_csv(C.DATA_RAW / OTHER_FILE, nrows=0).columns.tolist()
    _merge(C.DATA_RAW / OTHER_FILE, others[[c for c in old_cols if c in others.columns]])
    last = merged["date"].max().date()
    log(f"lme: Westmetall {ys[0]}-{ys[-1]}, copper through {last}")
    return {"last": str(last)}
