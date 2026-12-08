"""Correlation page: how strongly each input is related to copper's future price (same month and lagged)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import COPPER, DOWN, MUTED, NAVY, OUT, UP, data, hero, kpi_cards, note, section, style, tr


@st.cache_data
def _read(name: str, stamp: float) -> pd.DataFrame:
    return pd.read_csv(OUT / name)


D = dict(data())
for key, name in {"ll_all": "leadlag_correlations.csv", "ll_sum": "leadlag_summary.csv",
                  "inputs_now": "model_inputs_latest.csv", "freq": "input_selection_frequency.csv"}.items():
    if key not in D and (OUT / name).exists():          # robust to a stale shared loader after a deploy
        D[key] = _read(name, (OUT / name).stat().st_mtime)
man = D["manifest"]
hero("Korelasyon · hangi veri bakırın ileriki aylarıyla ne kadar ilişkili?")
if "ll_all" not in D or "ll_sum" not in D:
    st.info("Korelasyon tabloları henüz yok. Modeli yeniden çalıştırın.")
    st.stop()
A, S = D["ll_all"], D["ll_sum"]
TRN = {"c1": "1 aylık değişim", "c12": "12 aylık değişim"}


def fmt(r):
    return f"{r:+.2f}".replace(".", ",")


note("<b>Nasıl okunur?</b> Korelasyon −1 ile +1 arasındadır. <b>+</b>: girdi arttıktan sonra bakır da genelde "
     "yükselmiş; <b>−</b>: girdi arttıktan sonra bakır genelde düşmüş; 0'a yakın: ilişki yok. "
     "<b>Gecikme</b>: girdinin kaç ay önceki değeri. <b>Ufuk</b>: bakırın sonraki kaç aylık değişimi. "
     "<b>Aynı ay</b>: girdi ile bakırın aynı ay içindeki birlikte hareketi (tahmin için kullanılamaz, çünkü o ay "
     "bitmeden bilinmez). Bir ilişki ancak verinin eski ve yeni yarısında aynı yönde çıkıyor ve çok sayıda deneme "
     "arasından tesadüfen çıkmış olamayacak kadar güçlüyse <b>güvenilir</b> sayılır.")

rel = S[S["reliable"]]
short = S[S["short_stable"].astype(bool) & (S["short_p_adj"] <= 0.05)].copy()
short = short.reindex(short["short_corr"].abs().sort_values(ascending=False).index)
top = rel.iloc[0] if len(rel) else S.iloc[0]
cards = [{"label": "İncelenen girdi", "value": str(len(S)), "sub": "seri × 2 dönüşüm × 13 gecikme × 12 ufuk"},
         {"label": "Güvenilir ilişki", "value": str(len(rel)), "sub": "eski ve yeni dönemde aynı yönde"},
         {"label": "En güçlü (her ufuk)", "value": top["label"], "sub": f"korelasyon {fmt(top['best_corr'])}"}]
if len(short):
    cards.append({"label": "En güçlü (1–3 ay)", "value": short.iloc[0]["label"],
                  "sub": f"korelasyon {fmt(short.iloc[0]['short_corr'])}"})
kpi_cards(cards)

# ---------------------------------------------------------------- strongest inputs for one horizon
section("Bakırın h ay sonrasıyla en güçlü ilişkili girdiler",
        "Her girdi için seçilen ufukta en güçlü gecikme gösterilir. Yeşil: girdi artınca bakır sonra yükselmiş; "
        "kırmızı: düşmüş. Soluk çubuk: ilişki dönemden döneme tutarlı değil.")
c1, c2, c3 = st.columns([2, 2, 3])
h = c1.select_slider("Ufuk (bakırın kaç ay sonrası)", options=list(range(1, 13)), value=3)
trn = c2.radio("Girdinin", ["c1", "c12"], format_func=TRN.get, horizontal=True)
fams = ["Tümü"] + sorted(S["family_tr"].dropna().unique())
fam = c3.selectbox("Grup", fams)
a = A[(A["horizon"] == h) & (A["transform"] == trn)].merge(S[["series", "label", "family_tr"]], on="series")
if fam != "Tümü":
    a = a[a["family_tr"] == fam]
a = a.loc[a.groupby("series")["corr"].apply(lambda s: s.abs().idxmax())]
a = a.reindex(a["corr"].abs().sort_values(ascending=False).index).head(20)[::-1]
colors = [(UP if r > 0 else DOWN) if st_ else ("#a7d9c6" if r > 0 else "#efb4b4")
          for r, st_ in zip(a["corr"], a["stable"])]
fig = go.Figure(go.Bar(x=a["corr"], y=a["label"], orientation="h", marker_color=colors,
                       customdata=np.c_[a["lag"], a["n"], a["corr_first_half"], a["corr_second_half"]],
                       hovertemplate="%{y}<br>korelasyon %{x:+.2f}<br>gecikme %{customdata[0]} ay · "
                                     "%{customdata[1]} ay veri<br>eski yarı %{customdata[2]:+.2f} · yeni yarı "
                                     "%{customdata[3]:+.2f}<extra></extra>"))
fig.add_vline(x=0, line_color=MUTED, line_width=1)
fig.update_xaxes(range=[-1, 1], tickformat="+.1f")
fig.update_layout(hovermode="closest")
with st.container(border=True):
    st.plotly_chart(style(fig, 560), width="stretch")

# ---------------------------------------------------------------- one input in detail
section("Tek bir girdiyi incele", "Satır: girdinin kaç ay önceki değeri · sütun: bakırın sonraki kaç aylık değişimi")
opts = S.sort_values("label")
default = int(np.flatnonzero(opts["series"].values == top["series"])[0])
c1, c2 = st.columns([3, 2])
name = c1.selectbox("Girdi", opts["series"], index=default, format_func=lambda s: S.set_index("series").loc[s, "label"])
trn2 = c2.radio("Dönüşüm", ["c1", "c12"], format_func=TRN.get, horizontal=True, key="trn2")
row = S.set_index("series").loc[name]
g = A[(A["series"] == name) & (A["transform"] == trn2)]
if g.empty:
    st.info("Bu girdi için yeterli ortak veri yok.")
else:
    piv = g.pivot(index="lag", columns="horizon", values="corr")
    best = g.loc[g["corr"].abs().idxmax()]
    same = row["same_month_c1"] if trn2 == "c1" else row["same_month_c12"]
    kpi_cards([
        {"label": "Aynı ay korelasyonu", "value": fmt(same) if pd.notna(same) else "–", "sub": "birlikte hareket"},
        {"label": "En güçlü gecikmeli", "value": fmt(best["corr"]),
         "sub": f"{int(best['lag'])} ay önceki değer → bakırın {int(best['horizon'])} ay sonrası"},
        {"label": "Eski / yeni dönem", "value": f"{fmt(best['corr_first_half'])} / {fmt(best['corr_second_half'])}",
         "sub": "aynı yöndeyse tutarlı"},
        {"label": "Veri", "value": f"{int(best['n'])} ay", "sub": f"{row['first_month']} sonrası"},
    ])
    direction = "yükselmiş" if best["corr"] > 0 else "düşmüş"
    note(f"<b>{row['label']}</b> ({TRN[trn2]}) {int(best['lag'])} ay önce arttığında bakır sonraki "
         f"{int(best['horizon'])} ayda genelde <b>{direction}</b> (korelasyon {fmt(best['corr'])}). "
         + ("Bu ilişki verinin iki yarısında da aynı yönde." if best["stable"] else
            "Ancak verinin iki yarısında yönü değişiyor, bu yüzden güvenilir değil."))
    hm = go.Figure(go.Heatmap(z=piv.values, x=[f"{c} ay" for c in piv.columns], y=[f"{r} ay önce" for r in piv.index],
                              zmin=-0.8, zmax=0.8, colorscale=[[0, DOWN], [0.5, "#f8fafc"], [1, UP]],
                              colorbar=dict(title="korelasyon", tickformat="+.1f"),
                              hovertemplate="girdi %{y} · bakır sonraki %{x}: %{z:+.2f}<extra></extra>"))
    hm.update_yaxes(autorange="reversed")
    hm.update_layout(hovermode="closest")
    left, right = st.columns([3, 2])
    with left, st.container(border=True):
        st.plotly_chart(style(hm, 420), width="stretch")
    with right, st.container(border=True):
        prof = g[g["lag"] == 0].sort_values("horizon")
        lp = go.Figure()
        lp.add_trace(go.Scatter(x=prof["horizon"], y=prof["corr"], mode="lines+markers", name="en son değer",
                                line=dict(color=NAVY, width=2.5)))
        prof3 = g[g["lag"] == int(best["lag"])].sort_values("horizon")
        if int(best["lag"]) != 0:
            lp.add_trace(go.Scatter(x=prof3["horizon"], y=prof3["corr"], mode="lines+markers",
                                    name=f"{int(best['lag'])} ay önceki değer", line=dict(color=COPPER, width=2.5)))
        lp.add_hline(y=0, line_color=MUTED, line_width=1)
        lp.update_xaxes(title="bakırın sonraki ... ayı", dtick=1)
        lp.update_yaxes(title="korelasyon", range=[-1, 1], tickformat="+.1f")
        st.plotly_chart(style(lp, 420), width="stretch")

# ---------------------------------------------------------------- same month
section("Aynı ay korelasyonu", "Girdinin aylık değişimi ile bakırın aynı ayki değişimi (en güçlü 20)")
sm = S.dropna(subset=["same_month_c1"])
sm = sm[~sm["series"].isin(["copper_price"])]
sm = sm.reindex(sm["same_month_c1"].abs().sort_values(ascending=False).index).head(20)[::-1]
fig = go.Figure(go.Bar(x=sm["same_month_c1"], y=sm["label"], orientation="h",
                       marker_color=[UP if v > 0 else DOWN for v in sm["same_month_c1"]],
                       hovertemplate="%{y}: %{x:+.2f}<extra></extra>"))
fig.add_vline(x=0, line_color=MUTED, line_width=1)
fig.update_xaxes(range=[-1, 1], tickformat="+.1f")
fig.update_layout(hovermode="closest")
with st.container(border=True):
    st.plotly_chart(style(fig, 520), width="stretch")

# ---------------------------------------------------------------- what the model uses today
if "inputs_now" in D:
    I = D["inputs_now"]
    section("Modelin bugün kullandığı girdiler",
            f"Son veriyle ({man['forecast_origin_tr']}) her ufuk için korelasyonla seçilen girdiler. "
            "İşaret = geçmişteki ilişkinin yönü × girdinin bugün ortalamanın üstünde/altında olması.")
    months = st.radio("Ufuk", [1, 3, 6, 12], index=1, horizontal=True, format_func=lambda m: f"{m} ay sonrası",
                      key="now_h")
    i = I[I["horizon"] == months * 3].sort_values("rank").copy()
    n_up, n_down = int((i["signal"] > 0.25).sum()), int((i["signal"] < -0.25).sum())
    kpi_cards([{"label": "Yukarı işaret eden", "value": str(n_up), "sub": "girdi"},
               {"label": "Aşağı işaret eden", "value": str(n_down), "sub": "girdi"},
               {"label": "Nötr", "value": str(len(i) - n_up - n_down), "sub": "girdi bugün ortalamaya yakın"}])
    i["Girdi"] = i["label"]
    i["Geçmişteki korelasyon"] = i["corr"].map(fmt)
    i["Bugünkü değer"] = i["value_z"].map(lambda z: "ortalamanın üstünde" if z > 0.25 else
                                          "ortalamanın altında" if z < -0.25 else "ortalama civarı")
    i["İşaret"] = i["signal"].map(lambda s: "▲ yukarı" if s > 0.25 else "▼ aşağı" if s < -0.25 else "■ nötr")
    st.dataframe(i[["Girdi", "family_tr", "Geçmişteki korelasyon", "Bugünkü değer", "İşaret"]]
                 .rename(columns={"family_tr": "Grup"}), hide_index=True, width="stretch")

if "freq" in D:
    Fq = D["freq"]
    section("Model en çok hangi verileri seçiyor?",
            "2015'ten beri her 10 günde bir yapılan seçimde, verinin ilk 20 girdi arasına girme oranı")
    f = Fq[Fq["months"] == st.session_state.get("now_h", 3)].head(15)[::-1]
    fig = go.Figure(go.Bar(x=f["selected_pct"], y=f["label"], orientation="h",
                           marker_color=[UP if v > 0 else DOWN for v in f["mean_corr"]],
                           customdata=f["mean_corr"],
                           hovertemplate="%{y}: tahminlerin %%%{x:.0f}'inde seçildi · ortalama korelasyon "
                                         "%{customdata:+.2f}<extra></extra>"))
    fig.update_xaxes(range=[0, 100], ticksuffix="%")
    fig.update_layout(hovermode="closest")
    with st.container(border=True):
        st.plotly_chart(style(fig, 460), width="stretch")
