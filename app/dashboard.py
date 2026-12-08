"""Dashboard entry point:  streamlit run app/dashboard.py --server.port 8501"""
from __future__ import annotations

import importlib
import os

import streamlit as st

import common

# After a git pull Streamlit re-runs the page scripts but keeps the old imported module: reload it if it changed.
if getattr(common, "_MTIME", None) != os.path.getmtime(common.__file__):
    common = importlib.reload(common)
from common import APP_NAME, data, page_setup, tr  # noqa: E402

st.set_page_config(page_title=APP_NAME, page_icon="🟠", layout="wide", initial_sidebar_state="expanded")
page_setup()

nav = st.navigation([st.Page("forecast_page.py", title="Tahmin", icon="📈", default=True),
                     st.Page("correlation_page.py", title="Korelasyon", icon="🔗"),
                     st.Page("news_page.py", title="Haberler", icon="📰"),
                     st.Page("data_page.py", title="Veri kaynakları", icon="🗂️")])

D = data()
man = D["manifest"]
with st.sidebar:
    st.markdown('<div class="side-brand">🟠 Copper Prediction · Claude</div>'
                '<div class="side-sub">LME bakır · 10 günlük dönemler · 12 ay</div>', unsafe_allow_html=True)
    news = man.get("news_dekads") or ["–", "–"]
    for title, value in (("Son veri", man["forecast_origin_tr"]),
                         ("Son dönem ortalaması", f"{tr(man['origin_price_usd_t'])} USD/t"),
                         ("Güncelleme", man["generated_at_utc"][:16].replace("T", " ") + " UTC"),
                         ("Model", "8 model: ElasticNet, ExtraTrees, LightGBM, MLP, GRU · isabete göre ağırlıklı"),
                         ("Haber verisi", f"{news[0][:7]} → {news[1][:7]}")):
        st.markdown(f'<div class="side-card"><b>{title}</b>{value}</div>', unsafe_allow_html=True)
    st.caption("⚠️ Analiz amaçlıdır, yatırım tavsiyesi değildir.")

nav.run()
