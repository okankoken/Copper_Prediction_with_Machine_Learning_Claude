"""End-to-end run at dekad resolution: data + news -> tuning -> walk-forward (8 models) -> weighted forecast + correlations."""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from . import dekad as K
from .data import build_panel
from .combine import combine
from .deep import run_block
from .experts import run_origin, tune, tune_point
from .features import broad_features, own_features, sentiment_features, targets
from .leadlag import analyze as leadlag
from .newshist import build as build_news_history
from .screen import candidates, describe as describe_candidate, parse as parse_candidate
from .selected import Wide, run_origin_sel
from .metrics import evaluate, pairwise
from .news import dekad_sentiment, scored_headlines
from .snapshot import sha256


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(C.ROOT), "rev-parse", "--short", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "uncommitted"


def selection_frequency(picks: pd.DataFrame) -> pd.DataFrame:
    """How often each input series was among the screened inputs across all backtest origins."""
    p = picks.copy()
    p["series"] = p["feature"].map(lambda f: parse_candidate(f)[0])
    n_orig = p.groupby("horizon")["origin"].nunique()
    g = p.groupby(["horizon", "series"]).agg(origins=("origin", "nunique"), mean_corr=("corr", "mean")).reset_index()
    g["selected_pct"] = g["origins"] / g["horizon"].map(n_orig) * 100
    g["months"] = g["horizon"] / 3
    g["label"] = g["series"].map(lambda n: C.SERIES_TR.get(n, n))
    return g[g["horizon"].isin(C.DRIVER_HORIZONS)].sort_values(["horizon", "selected_pct"], ascending=[True, False])


def run(run_date: date | None = None, allow_stale: bool = False, n_jobs: int = C.N_JOBS, log=print) -> dict:
    t0 = time.time()
    run_date = run_date or date.today()
    build_news_history()
    cu, exo = build_panel(run_date, allow_stale=allow_stale)
    origin = int(cu.index[-1])
    news_d = dekad_sentiment(origin)
    F, B, Y = own_features(cu), broad_features(exo, cu.index), targets(cu)
    S = sentiment_features(news_d, cu.index)

    C.PANEL_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.concat([cu.drop(columns=["last_day"]), F, S, B], axis=1)
    panel.insert(0, "label", [K.label(int(n)) for n in panel.index])
    panel.to_csv(C.PANEL_DIR / "copper_dekad_panel.csv", index_label="dekad")

    first = K.make(*C.FIRST_ORIGIN)
    origins = [int(n) for n in F.index if first <= n <= origin]

    points = sorted({tune_point(t) for t in origins})
    jobs = [(T, h) for T in points for h in C.TUNE_HORIZONS]
    log(f"tuning: {len(points)} yearly points x {len(C.TUNE_HORIZONS)} horizons")
    tuned = Parallel(n_jobs=n_jobs)(delayed(tune)(T, h, F, B, S, Y) for T, h in jobs)
    params: dict = {}
    for (T, h), p in zip(jobs, tuned):
        params.setdefault(T, {})[h] = p

    log(f"walk-forward (all inputs): {len(origins)} origins x {len(C.HORIZONS)} horizons")
    results = Parallel(n_jobs=n_jobs, batch_size=4)(
        delayed(run_origin)(t, F, B, S, Y, params[tune_point(t)]) for t in origins)

    log("walk-forward (correlation-screened inputs)")
    W = Wide(F, candidates(exo, cu.index))
    sel = Parallel(n_jobs=n_jobs, batch_size=2)(
        delayed(run_origin_sel)(t, W, Y, details=(t == origin)) for t in origins)

    log("walk-forward (deep learning, monthly re-training)")
    blocks = [origins[i:i + 3] for i in range(0, len(origins), 3)]
    if blocks and blocks[-1][-1] != origin:
        blocks.append([origin])
    deep = Parallel(n_jobs=n_jobs)(delayed(run_block)(b, W, Y) for b in blocks)

    base = pd.DataFrame([r for rec, _ in results for r in rec] + [r for rec, _ in sel for r in rec]
                        + [r for blk in deep for r in blk])
    comb, weights = combine(base)
    preds = pd.concat([base, comb], ignore_index=True)
    picks = pd.DataFrame([r for _, pk in sel for r in pk])

    log("lead-lag correlations")
    ll_all, ll_summary = leadlag(origin)

    metrics = evaluate(preds, cu["price"])
    news_test = pairwise(preds, "enet_news", "enet")

    p0 = float(cu.loc[origin, "price"])
    cur = preds[preds["origin"] == origin].pivot(index="horizon", columns="model", values="yhat")
    M = metrics.set_index(["model", "horizon"])
    hz = [int(h) for h in cur.index]
    out = pd.DataFrame({
        "forecast_origin": K.label(origin), "origin_label_tr": K.label_tr(origin),
        "horizon_dekads": hz,
        "period": [K.label(origin + h) for h in hz], "period_tr": [K.label_tr(origin + h) for h in hz],
        "period_start": [K.start(origin + h).date().isoformat() for h in hz],
        "period_end": [K.end(origin + h).date().isoformat() for h in hz],
        "origin_price_usd_t": p0,
        "forecast_usd_t": p0 * np.exp(cur.loc[hz, C.FORECAST].values),
    })
    out["change_pct"] = (out["forecast_usd_t"] / p0 - 1) * 100
    for m in C.ML_EXPERTS:
        if m in cur.columns:
            out[f"{m}_usd_t"] = p0 * np.exp(cur.loc[hz, m].values)
    for col, src in (("backtest_n", "n"), ("backtest_mape_pct", "mape_pct"), ("direction_hit_pct", "directional_acc_pct"),
                     ("skill_vs_rw_pct", "skill_vs_rw_pct"), ("skill_vs_forward_pct", "skill_vs_anchor_pct"),
                     ("dm_p_vs_rw", "dm_p_vs_rw")):
        out[col] = [M.loc[(C.FORECAST, h), src] if (C.FORECAST, h) in M.index else np.nan for h in hz]
    generated = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["generated_at_utc"] = generated

    w_now = weights[weights["origin"] == origin].pivot(index="horizon", columns="model", values="weight")
    w_avg = weights.groupby(["horizon", "model"])["weight"].mean().unstack()
    inputs_now = picks[picks["origin"] == origin].copy()
    inputs_now["label"] = inputs_now["feature"].map(describe_candidate)
    inputs_now["series"] = inputs_now["feature"].map(lambda f: parse_candidate(f)[0])
    inputs_now["family"] = inputs_now["series"].map(lambda n: next((x.family for x in C.SERIES if x.name == n), ""))
    inputs_now["family_tr"] = inputs_now["family"].map(lambda f: C.FAMILY_TR.get(f, f))
    inputs_now["months"] = inputs_now["horizon"] / 3
    freq = selection_frequency(picks)
    tuning = pd.DataFrame([{"tune_point": K.label(T), "horizon_dekads": h,
                            **{f"enet_{k}": v for k, v in p["enet"].items()},
                            **{f"lgbm_{k}": v for k, v in p["lgbm"].items()}}
                           for T, d in params.items() for h, p in d.items()])

    C.OUT.mkdir(parents=True, exist_ok=True)
    C.ARCHIVE.mkdir(parents=True, exist_ok=True)
    keep = {"archive", "REPORT.md"}
    for f in C.OUT.iterdir():
        if f.is_file() and f.name not in keep:
            f.unlink()
    out.to_csv(C.OUT / "forecast_latest.csv", index=False)
    out.to_csv(C.ARCHIVE / f"forecast_{K.label(origin)}_{datetime.now():%Y%m%dT%H%M%S}.csv", index=False)
    preds.assign(origin_label=preds["origin"].map(K.label)).to_csv(C.OUT / "backtest_predictions.csv", index=False)
    metrics.to_csv(C.OUT / "metrics_by_horizon.csv", index=False)
    news_test.to_csv(C.OUT / "news_value_test.csv", index=False)
    w_now.to_csv(C.OUT / "model_weights_latest.csv")
    w_avg.to_csv(C.OUT / "model_weights_average.csv")
    inputs_now.to_csv(C.OUT / "model_inputs_latest.csv", index=False)
    freq.to_csv(C.OUT / "input_selection_frequency.csv", index=False)
    ll_all.to_csv(C.OUT / "leadlag_correlations.csv", index=False)
    ll_summary.to_csv(C.OUT / "leadlag_summary.csv", index=False)
    tuning.to_csv(C.OUT / "tuning.csv", index=False)
    nd = news_d.copy()
    nd.insert(0, "label", [K.label(int(n)) for n in nd.index])
    nd["date"] = [K.end(int(n)).date().isoformat() for n in nd.index]
    nd.to_csv(C.OUT / "news_sentiment.csv", index_label="dekad")
    heads, removed = scored_headlines(with_removed=True)
    removed.rename_axis("reason").rename("count").to_csv(C.OUT / "news_filter_summary.csv")
    if len(heads):
        heads = heads[pd.to_datetime(heads["date"]) <= K.end(origin)]
        heads.head(300).to_csv(C.OUT / "news_headlines_recent.csv", index=False)
        heads.assign(month=pd.to_datetime(heads["date"]).dt.to_period("M").astype(str))             .groupby(["month", "direction"]).size().unstack(fill_value=0)             .to_csv(C.OUT / "news_headlines_monthly_counts.csv")

    from .catalog import write as write_catalog
    write_catalog(heads, removed, news_d, panel.shape, {
        "model": {"backtest_origins": len(origins), "horizons": len(C.HORIZONS), "predictions": int(len(preds)),
                  "first_origin": K.label(origins[0]), "last_origin": K.label(origin),
                  "training_start": K.label(int(F.dropna().index[0])), "inputs_macro": len(C.SERIES) * 2, "inputs_screened": int(W.cand.shape[1]),
                  "inputs_copper": len(F.columns), "inputs_news": len(S.columns)}})

    snap = C.ROOT / "data" / "snapshot_manifest.json"
    manifest = {
        "generated_at_utc": generated, "run_date": run_date.isoformat(),
        "forecast_origin": K.label(origin), "forecast_origin_tr": K.label_tr(origin), "origin_price_usd_t": p0,
        "panel_dekads": [K.label(int(cu.index[0])), K.label(origin)],
        "backtest_origins": [K.label(origins[0]), K.label(origin)], "n_backtest_origins": len(origins),
        "news_dekads": [K.label(int(news_d.index.min())), K.label(int(news_d.index.max()))] if len(news_d) else None,
        "news_headlines_scored": int(news_d["finbert_n"].sum()) if "finbert_n" in news_d else 0,
        "n_predictions": int(len(preds)), "code_commit": _git_commit(),
        "config": {k: getattr(C, k) for k in ("HORIZONS", "FIRST_ORIGIN", "MIN_TRAIN", "MIN_TRAIN_NEWS", "COVERAGE",
                                               "TUNE_HORIZONS", "LGBM_TUNE_ITER", "FORWARD_TENOR", "FFILL_LIMIT",
                                               "ML_EXPERTS", "FORECAST", "DRIVER_HORIZONS")},
        "series": [asdict(s) for s in C.SERIES],
        "snapshot": json.loads(snap.read_text()) if snap.exists() else None,
        "panel_sha256": sha256(C.PANEL_DIR / "copper_dekad_panel.csv"),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (C.OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    from .report import write_report
    write_report(out, metrics, news_test, w_now, ll_summary, manifest)
    return manifest
