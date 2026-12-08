"""Central configuration: paths, horizons, and the source registry.

Every exogenous series carries an explicit publication lag (months). At a
forecast origin t (the last completed month) the model only sees the value for
month t - lag, which mimics what was actually knowable when the forecast is made
in the first days of month t+1.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_REF = ROOT / "data" / "reference"
PANEL_DIR = ROOT / "data" / "panel"
OUT = ROOT / "outputs"
ARCHIVE = OUT / "archive"

# Read-only source of the raw files. Nothing is ever written there.
SOURCE_PROJECT = Path(
    os.environ.get("COPPER_SOURCE_PROJECT", Path.home() / "Copper_Prediction_with_Machine_Learning")
)

# Time unit: the dekad (a third of a month: days 1-10, 11-20, 21-end). 36 dekads = 12 months.
HORIZONS = tuple(range(1, 37))
FIRST_ORIGIN = (2015, 1, 1)   # first simulated forecast origin (year, month, dekad)
MIN_TRAIN = 108               # minimum matured training dekads per horizon (3 years)
MIN_TRAIN_NEWS = 90           # news starts in 2017, so its expert needs a shorter minimum
COVERAGE = 0.9                # a macro column is used only with >=90% history in the training rows
TUNE_HORIZONS = (1, 3, 9, 18, 36)   # hyperparameters are tuned here; other horizons use the nearest
LGBM_TUNE_ITER = 10           # random-search candidates per yearly LightGBM re-tuning
FORWARD_TENOR = 9             # dekads covered by the LME 3-month price
FFILL_LIMIT = 2               # ragged edge: carry the last published monthly value at most 2 months
N_JOBS = int(os.environ.get("COPPER_N_JOBS", "6"))
RANDOM_STATE = 42

BENCHMARKS = ("rw", "forward")
ML_EXPERTS = ("enet", "lgbm", "enet_news",            # all inputs, yearly-tuned
              "enet_sel", "et_sel", "lgbm_sel",         # correlation-screened inputs (copperlab.selected)
              "nn_mlp", "nn_gru")                       # deep learning (copperlab.deep)
FORECAST = "ml"               # the published forecast: performance-weighted combination (copperlab.combine)
DRIVER_HORIZONS = (3, 9, 18, 36)    # 1, 3, 6 and 12 months ahead


@dataclass(frozen=True)
class Series:
    name: str
    file: str
    column: str
    kind: str        # "log" -> log changes, "level" -> plain differences
    lag: int         # publication lag in months
    family: str
    daily: bool = False


def _s(name, file, kind, lag, family, column=None, daily=False):
    return Series(name, file, column or name, kind, lag, family, daily)


LME_OTHER = "market/lme_other_metals_daily.csv"
FRED = "macro/fred_macro_monthly.csv"
GLOBAL = "macro/global_macro_monthly.csv"
WB = "market/worldbank_commodities_monthly.csv"

SERIES: tuple[Series, ...] = (
    # --- LME base metals & inventories (daily, known at month end)
    _s("aluminum", LME_OTHER, "log", 0, "metals", "aluminum_cash_usd_per_ton", True),
    _s("nickel", LME_OTHER, "log", 0, "metals", "nickel_cash_usd_per_ton", True),
    _s("zinc", LME_OTHER, "log", 0, "metals", "zinc_cash_usd_per_ton", True),
    _s("lead", LME_OTHER, "log", 0, "metals", "lead_cash_usd_per_ton", True),
    _s("tin", LME_OTHER, "log", 0, "metals", "tin_cash_usd_per_ton", True),
    _s("aluminum_stock", LME_OTHER, "log", 0, "inventories", "aluminum_stock_ton", True),
    _s("nickel_stock", LME_OTHER, "log", 0, "inventories", "nickel_stock_ton", True),
    _s("zinc_stock", LME_OTHER, "log", 0, "inventories", "zinc_stock_ton", True),
    # --- other commodities (World Bank Pink Sheet monthly averages, published ~2nd business day)
    _s("gold", WB, "log", 0, "precious", "gold_usd_per_troy_ounce"),
    _s("silver", WB, "log", 0, "precious", "silver_usd_per_troy_ounce"),
    _s("platinum", WB, "log", 0, "precious", "platinum_usd_per_troy_ounce"),
    _s("iron_ore", WB, "log", 0, "bulk", "iron_ore_usd_per_dmtu"),
    _s("coal", WB, "log", 0, "energy", "coal_australia_usd_per_ton"),
    _s("brent", FRED, "log", 0, "energy", "brent_oil_usd"),
    _s("natural_gas", FRED, "log", 0, "energy", "natural_gas_usd"),
    # --- financial markets (monthly averages of daily market data)
    _s("dollar_index", FRED, "log", 0, "fx"),
    _s("eur_usd", FRED, "log", 0, "fx"),
    _s("usd_cny", FRED, "log", 0, "fx"),
    _s("usd_jpy", FRED, "log", 0, "fx"),
    _s("usd_krw", FRED, "log", 0, "fx"),
    _s("usd_inr", FRED, "log", 0, "fx"),
    _s("peru_usd_pen", "mining/peru_copper_cost_drivers_monthly.csv", "log", 0, "fx"),
    _s("vix", FRED, "log", 0, "risk", "vix_index"),
    _s("fed_rate", FRED, "level", 0, "rates", "fed_interest_rate"),
    _s("us_10y", FRED, "level", 0, "rates", "us_10y_treasury_yield"),
    _s("us_2y", FRED, "level", 0, "rates", "us_2y_yield"),
    _s("us_curve", FRED, "level", 0, "rates", "us_10y_2y_spread"),
    _s("bund_10y", FRED, "level", 0, "rates", "germany_10y_bund_yield"),
    _s("japan_10y", FRED, "level", 0, "rates", "japan_10y_yield"),
    _s("korea_10y", FRED, "level", 0, "rates", "korea_10y_yield"),
    _s("ecb_rate", GLOBAL, "level", 0, "rates", "ecb_policy_rate"),
    # --- risk / uncertainty (news-based indices)
    _s("geopolitical_risk", "risk/geopolitical_risk_monthly.csv", "log", 1, "risk", "geopolitical_risk_index"),
    _s("policy_uncertainty", "risk/economic_policy_uncertainty_monthly.csv", "log", 2, "risk",
       "global_economic_policy_uncertainty_index"),
    # --- real economy (official statistics, conservative 2-month release lag)
    _s("us_cpi", FRED, "log", 2, "us_macro", "us_cpi_index"),
    _s("us_ppi", FRED, "log", 2, "us_macro"),
    _s("us_industrial_production", FRED, "log", 2, "us_macro"),
    _s("us_housing_starts", FRED, "log", 2, "us_macro"),
    _s("us_m2", FRED, "log", 2, "us_macro", "m2_money_supply"),
    _s("euro_area_ppi", GLOBAL, "log", 2, "europe"),
    _s("euro_area_copper_ppi", GLOBAL, "log", 2, "europe", "euro_area_copper_production_ppi"),
    _s("euro_area_industrial_production", GLOBAL, "log", 2, "europe"),
    _s("germany_exports", FRED, "log", 2, "europe"),
    _s("germany_order_books", FRED, "level", 2, "europe", "germany_manufacturing_order_books"),
    _s("japan_industrial_production", GLOBAL, "log", 2, "asia"),
    _s("japan_ppi", GLOBAL, "log", 2, "asia"),
    _s("korea_exports", FRED, "log", 2, "asia"),
    _s("korea_industrial_production", FRED, "level", 2, "asia"),
    _s("india_industrial_production", FRED, "level", 2, "asia"),
    _s("china_ppi_yoy", "macro/china_ppi_monthly.csv", "level", 2, "china", "china_ppi_yoy_pct"),
    _s("china_industrial_yoy", "macro/china_industrial_output_monthly.csv", "level", 2, "china",
       "china_industrial_value_added_yoy_pct"),
    _s("china_fai_yoy", "macro/china_fixed_asset_investment_monthly.csv", "level", 2, "china",
       "china_fixed_asset_investment_yoy_pct"),
    _s("china_real_estate_yoy", "macro/china_real_estate_investment_monthly.csv", "level", 2, "china",
       "china_real_estate_investment_yoy_pct"),
    _s("china_electricity", "macro/china_electricity_generation_monthly.csv", "log", 2, "china",
       "china_electricity_generation_100m_kwh"),
    _s("china_refined_copper", "market/china_refined_copper_monthly.csv", "log", 2, "china",
       "china_refined_copper_production_ton"),
    _s("peru_diesel", "mining/peru_copper_cost_drivers_monthly.csv", "log", 2, "mining_costs",
       "peru_diesel_price_index"),
)

# Equities with information about copper demand/supply (Yahoo Finance, fetched by copperlab.stocks).
# name -> (Yahoo ticker, Turkish label, family)
STOCKS_FILE = "equities_extra/stocks_daily.csv"
STOCKS = {
    "nvidia": ("NVDA", "NVIDIA", "ai_datacenter"),
    "vertiv": ("VRT", "Vertiv (veri merkezi güç/soğutma)", "ai_datacenter"),
    "eaton": ("ETN", "Eaton (elektrik ekipmanı)", "ai_datacenter"),
    "quanta": ("PWR", "Quanta Services (şebeke altyapısı)", "ai_datacenter"),
    "tesla": ("TSLA", "Tesla", "ev"),
    "byd": ("1211.HK", "BYD", "ev"),
    "prysmian": ("PRY.MI", "Prysmian (kablo)", "grid_cables"),
    "nexans": ("NEX.PA", "Nexans (kablo)", "grid_cables"),
    "freeport": ("FCX", "Freeport-McMoRan", "copper_miners"),
    "southern_copper": ("SCCO", "Southern Copper", "copper_miners"),
    "bhp": ("BHP", "BHP", "copper_miners"),
    "rio_tinto": ("RIO", "Rio Tinto", "copper_miners"),
    "glencore": ("GLEN.L", "Glencore", "copper_miners"),
    "antofagasta": ("ANTO.L", "Antofagasta", "copper_miners"),
    "teck": ("TECK", "Teck Resources", "copper_miners"),
    "kghm": ("KGH.WA", "KGHM", "copper_miners"),
    "copx": ("COPX", "Bakır madencileri ETF (COPX)", "copper_miners"),
}
SERIES = SERIES + tuple(_s(name, STOCKS_FILE, "log", 0, fam, name, True) for name, (_, _, fam) in STOCKS.items())

# --- wider input universe (same files as the source project's feature registry)
SHFE = "market/shfe_copper_daily.csv"
PORT = "shipping/portwatch_shipping_activity_daily.csv"
TURKEY = "macro/turkey_monthly.csv"
INDICES = "equities/country_stock_indices_monthly.csv"
MINERS = "equities/copper_company_stocks_monthly.csv"
NEWS_HISTORY_FILE = "derived/news_history_monthly.csv"   # built by copperlab.newshist (data/derived)
EXTRA_SERIES: tuple[Series, ...] = (
    _s("lead_stock", LME_OTHER, "log", 0, "inventories", "lead_stock_ton", True),
    _s("tin_stock", LME_OTHER, "log", 0, "inventories", "tin_stock_ton", True),
    _s("palladium", "market/palladium_daily.csv", "log", 0, "precious", "palladium_usd_per_troy_ounce", True),
    _s("shfe_copper", SHFE, "log", 0, "shfe", "settlement_cny_per_ton", True),
    _s("shfe_open_interest", SHFE, "log", 0, "shfe", "open_interest_lots", True),
    _s("shfe_volume", SHFE, "log", 0, "shfe", "volume_lots", True),
    _s("baltic_dry", "shipping/baltic_dry_index_daily.csv", "log", 0, "shipping", "baltic_dry_index", True),
    _s("port_global_dry_bulk", PORT, "log", 0, "shipping", "global_dry_bulk_portcalls", True),
    _s("port_global_export", PORT, "log", 0, "shipping", "global_export", True),
    _s("port_copper_supply_calls", PORT, "log", 0, "shipping", "copper_supply_portcalls", True),
    _s("port_copper_supply_export", PORT, "log", 0, "shipping", "copper_supply_dry_bulk_export", True),
    _s("port_china_copper_import", PORT, "log", 0, "shipping", "china_copper_related_dry_bulk_import", True),
    _s("g20_leading", "macro/global_leading_indicators_monthly.csv", "log", 2, "europe",
       "g20_composite_leading_indicator"),
    _s("usd_gbp", FRED, "log", 0, "fx"),
    _s("usd_idr", FRED, "log", 0, "fx"),
    _s("usd_cdf", GLOBAL, "log", 0, "fx"),
    _s("india_10y", FRED, "level", 0, "rates", "india_10y_yield"),
    _s("india_call_rate", FRED, "level", 0, "rates", "india_call_money_rate"),
    _s("korea_call_rate", FRED, "level", 0, "rates", "korea_call_money_rate"),
    _s("indonesia_call_rate", FRED, "level", 0, "rates", "indonesia_call_money_rate"),
    _s("boj_rate", GLOBAL, "level", 0, "rates", "boj_call_rate"),
    _s("drc_policy_rate", GLOBAL, "level", 0, "rates"),
    _s("euro_area_hicp", FRED, "log", 2, "europe"),
    _s("euro_area_construction", GLOBAL, "log", 2, "europe", "euro_area_construction_output"),
    _s("japan_cpi", GLOBAL, "log", 2, "asia"),
    _s("japan_manufacturing", FRED, "level", 2, "asia", "japan_manufacturing_growth"),
    _s("indonesia_exports", FRED, "log", 2, "asia"),
    _s("indonesia_reer", FRED, "log", 2, "asia"),
    _s("indonesia_inflation", GLOBAL, "level", 2, "asia", "indonesia_inflation_mom"),
    _s("drc_inflation", GLOBAL, "level", 2, "mining_costs", "drc_inflation_mom"),
    _s("peru_wages", "mining/peru_copper_cost_drivers_monthly.csv", "log", 2, "mining_costs",
       "peru_formal_private_income_pen"),
    _s("peru_power_tariff", "mining/peru_copper_cost_drivers_monthly.csv", "log", 2, "mining_costs",
       "peru_industrial_electricity_tariff_index"),
    *(_s(f"idx_{c}", INDICES, "log", 0, "equity_index", c) for c in (
        "usa_sp500", "usa_dow_jones", "usa_nasdaq_composite", "china_csi300", "chile_ipsa", "peru_bvl_general",
        "germany_dax", "japan_nikkei225", "india_nifty50", "south_korea_kospi", "indonesia_jakarta_composite",
        "turkey_bist100", "uk_ftse100", "hong_kong_hang_seng", "australia_asx200", "canada_tsx_composite",
        "poland_wig20")),
    *(_s(name, MINERS, "log", 0, fam, col) for name, col, fam in (
        ("aurubis", "germany_dax_aurubis", "copper_miners"),
        ("zijin", "hong_kong_hang_seng_zijin_mining", "copper_miners"),
        ("jiangxi_copper", "china_csi300_jiangxi_copper", "copper_miners"),
        ("lundin", "canada_tsx_composite_lundin_mining", "copper_miners"),
        ("first_quantum", "canada_tsx_composite_first_quantum_minerals", "copper_miners"),
        ("hudbay", "canada_tsx_composite_hudbay_minerals", "copper_miners"),
        ("capstone", "canada_tsx_composite_capstone_copper", "copper_miners"),
        ("hecla", "usa_nyse_hecla_mining", "copper_miners"),
        ("mp_materials", "usa_nyse_mp_materials", "copper_miners"),
        ("broadcom", "usa_nasdaq_broadcom", "ai_datacenter"),
        ("schneider", "france_schneider_electric", "grid_cables"))),
    *(_s(f"tr_{c}", TURKEY, k, 1, "turkey", f"turkey_{c}") for c, k in (
        ("usd_try_monthly_average", "log"), ("cpi_index", "log"), ("domestic_ppi_index", "log"),
        ("real_sector_confidence_index", "level"), ("consumer_confidence_index", "level"),
        ("manufacturing_capacity_utilization_percent", "level"), ("ppi_nonferrous_metals_index", "log"),
        ("ppi_nonferrous_metal_ores_index", "log"), ("ppi_basic_metals_index", "log"),
        ("ppi_electrical_equipment_index", "log"), ("ppi_wire_cable_index", "log"),
        ("capacity_basic_metals_percent", "level"), ("capacity_electrical_equipment_percent", "level"),
        ("exports_usd", "log"), ("imports_usd", "log"))),
    *(_s(f"newsh_{c}", NEWS_HISTORY_FILE, "level", 0, "news_history", c) for c in (
        "impact_net", "up_share", "down_share", "supply_cut_share", "log_count")),
)
SERIES = SERIES + EXTRA_SERIES

COPPER_FILE = "market/lme_copper_daily.csv"

# Files copied into data/raw (snapshot) from the source project (our own stock file is fetched separately).
NEWS_HISTORY_RAW = "news/historical_research/headlines.csv"   # fetched with the snapshot, not committed
RAW_FILES = tuple(sorted({COPPER_FILE, NEWS_HISTORY_RAW,
                          *(s.file for s in SERIES if s.file not in (STOCKS_FILE, NEWS_HISTORY_FILE))}))
REFERENCE_FILES: tuple[str, ...] = ()

SERIES_TR = {
    "aluminum": "Alüminyum fiyatı", "nickel": "Nikel fiyatı", "zinc": "Çinko fiyatı", "lead": "Kurşun fiyatı",
    "tin": "Kalay fiyatı", "aluminum_stock": "LME alüminyum stoku", "nickel_stock": "LME nikel stoku",
    "zinc_stock": "LME çinko stoku", "gold": "Altın", "silver": "Gümüş", "platinum": "Platin",
    "iron_ore": "Demir cevheri", "coal": "Kömür", "brent": "Brent petrol", "natural_gas": "Doğal gaz",
    "dollar_index": "Dolar endeksi (DXY)", "eur_usd": "EUR/USD", "usd_cny": "USD/CNY (yuan)",
    "usd_jpy": "USD/JPY", "usd_krw": "USD/KRW", "usd_inr": "USD/INR", "peru_usd_pen": "USD/PEN (Peru)",
    "vix": "VIX korku endeksi", "fed_rate": "Fed faizi", "us_10y": "ABD 10 yıllık faiz",
    "us_2y": "ABD 2 yıllık faiz", "us_curve": "ABD faiz eğrisi (10Y-2Y)", "bund_10y": "Almanya 10 yıllık faiz",
    "japan_10y": "Japonya 10 yıllık faiz", "korea_10y": "Kore 10 yıllık faiz", "ecb_rate": "ECB faizi",
    "geopolitical_risk": "Jeopolitik risk endeksi", "policy_uncertainty": "Ekonomi politikası belirsizliği",
    "us_cpi": "ABD enflasyonu (TÜFE)", "us_ppi": "ABD ÜFE", "us_industrial_production": "ABD sanayi üretimi",
    "us_housing_starts": "ABD konut başlangıçları", "us_m2": "ABD para arzı (M2)",
    "euro_area_ppi": "Euro bölgesi ÜFE", "euro_area_copper_ppi": "Euro bölgesi bakır ÜFE",
    "euro_area_industrial_production": "Euro bölgesi sanayi üretimi", "germany_exports": "Almanya ihracatı",
    "germany_order_books": "Almanya sanayi siparişleri", "japan_industrial_production": "Japonya sanayi üretimi",
    "japan_ppi": "Japonya ÜFE", "korea_exports": "Kore ihracatı", "korea_industrial_production": "Kore sanayi üretimi",
    "india_industrial_production": "Hindistan sanayi üretimi", "china_ppi_yoy": "Çin ÜFE",
    "china_industrial_yoy": "Çin sanayi üretimi", "china_fai_yoy": "Çin sabit sermaye yatırımı",
    "china_real_estate_yoy": "Çin gayrimenkul yatırımı", "china_electricity": "Çin elektrik üretimi",
    "china_refined_copper": "Çin rafine bakır üretimi", "peru_diesel": "Peru dizel fiyatı",
}
SERIES_TR.update({name: label for name, (_, label, _) in STOCKS.items()})
FAMILY_TR = {
    "metals": "Metaller", "inventories": "Stoklar", "precious": "Değerli metaller", "bulk": "Hammadde",
    "energy": "Enerji", "fx": "Kurlar", "risk": "Risk", "rates": "Faizler", "us_macro": "ABD ekonomisi",
    "europe": "Avrupa ekonomisi", "asia": "Asya ekonomisi", "china": "Çin ekonomisi",
    "mining_costs": "Madencilik maliyeti", "copper": "Bakırın kendisi", "news": "Haberler",
    "ai_datacenter": "Yapay zekâ / veri merkezi hisseleri", "ev": "Elektrikli araç hisseleri",
    "grid_cables": "Kablo / şebeke hisseleri", "copper_miners": "Bakır madencisi hisseleri",
    "shfe": "Şanghay bakır vadeli (SHFE)", "shipping": "Navlun ve liman trafiği", "equity_index": "Ülke borsa endeksleri",
    "turkey": "Türkiye ekonomisi", "news_history": "Tarihsel haber arşivi",
}
SERIES_TR.update({
    "lead_stock": "LME kurşun stoku", "tin_stock": "LME kalay stoku", "palladium": "Paladyum",
    "shfe_copper": "SHFE bakır fiyatı (yuan)", "shfe_open_interest": "SHFE açık pozisyon", "shfe_volume": "SHFE işlem hacmi",
    "baltic_dry": "Baltık kuru yük endeksi", "port_global_dry_bulk": "Dünya kuru yük liman uğrakları",
    "port_global_export": "Dünya deniz ihracatı (ton)", "port_copper_supply_calls": "Bakır ihracat limanları uğrakları",
    "port_copper_supply_export": "Bakır ihracat limanları kuru yük çıkışı",
    "port_china_copper_import": "Çin bakır limanları kuru yük girişi", "g20_leading": "G20 öncü göstergesi (OECD)",
    "usd_gbp": "GBP/USD", "usd_idr": "USD/IDR (Endonezya)", "usd_cdf": "USD/CDF (Kongo)", "india_10y": "Hindistan 10 yıllık faiz",
    "india_call_rate": "Hindistan gecelik faiz", "korea_call_rate": "Kore gecelik faiz",
    "indonesia_call_rate": "Endonezya gecelik faiz", "boj_rate": "Japonya politika faizi", "drc_policy_rate": "Kongo politika faizi",
    "euro_area_hicp": "Euro bölgesi enflasyonu", "euro_area_construction": "Euro bölgesi inşaat üretimi",
    "japan_cpi": "Japonya TÜFE", "japan_manufacturing": "Japonya imalat büyümesi", "indonesia_exports": "Endonezya ihracatı",
    "indonesia_reer": "Endonezya reel efektif kur", "indonesia_inflation": "Endonezya aylık enflasyon",
    "drc_inflation": "Kongo aylık enflasyon", "peru_wages": "Peru özel sektör ücretleri",
    "peru_power_tariff": "Peru sanayi elektrik tarifesi",
    "idx_usa_sp500": "S&P 500", "idx_usa_dow_jones": "Dow Jones", "idx_usa_nasdaq_composite": "Nasdaq",
    "idx_china_csi300": "Çin CSI 300", "idx_chile_ipsa": "Şili IPSA", "idx_peru_bvl_general": "Peru BVL",
    "idx_germany_dax": "Almanya DAX", "idx_japan_nikkei225": "Nikkei 225", "idx_india_nifty50": "Hindistan Nifty 50",
    "idx_south_korea_kospi": "Kore KOSPI", "idx_indonesia_jakarta_composite": "Endonezya JCI",
    "idx_turkey_bist100": "BIST 100", "idx_uk_ftse100": "FTSE 100", "idx_hong_kong_hang_seng": "Hang Seng",
    "idx_australia_asx200": "Avustralya ASX 200", "idx_canada_tsx_composite": "Kanada TSX", "idx_poland_wig20": "Polonya WIG20",
    "aurubis": "Aurubis", "zijin": "Zijin Mining", "jiangxi_copper": "Jiangxi Copper", "lundin": "Lundin Mining",
    "first_quantum": "First Quantum", "hudbay": "Hudbay Minerals", "capstone": "Capstone Copper", "hecla": "Hecla Mining",
    "mp_materials": "MP Materials", "broadcom": "Broadcom", "schneider": "Schneider Electric",
    "tr_usd_try_monthly_average": "USD/TRY", "tr_cpi_index": "Türkiye TÜFE", "tr_domestic_ppi_index": "Türkiye Yİ-ÜFE",
    "tr_real_sector_confidence_index": "Türkiye reel kesim güveni", "tr_consumer_confidence_index": "Türkiye tüketici güveni",
    "tr_manufacturing_capacity_utilization_percent": "Türkiye kapasite kullanımı",
    "tr_ppi_nonferrous_metals_index": "Türkiye ÜFE demir dışı metaller", "tr_ppi_nonferrous_metal_ores_index": "Türkiye ÜFE demir dışı cevher",
    "tr_ppi_basic_metals_index": "Türkiye ÜFE ana metaller", "tr_ppi_electrical_equipment_index": "Türkiye ÜFE elektrik ekipmanı",
    "tr_ppi_wire_cable_index": "Türkiye ÜFE tel ve kablo", "tr_capacity_basic_metals_percent": "Türkiye ana metal kapasite kullanımı",
    "tr_capacity_electrical_equipment_percent": "Türkiye elektrik ekipmanı kapasite kullanımı",
    "tr_exports_usd": "Türkiye ihracatı", "tr_imports_usd": "Türkiye ithalatı",
    "newsh_impact_net": "Haber arşivi: bakıra net etki", "newsh_up_share": "Haber arşivi: yükseliş haberleri payı",
    "newsh_down_share": "Haber arşivi: düşüş haberleri payı", "newsh_supply_cut_share": "Haber arşivi: arz kesintisi payı",
    "newsh_log_count": "Haber arşivi: bakır haberi sayısı",
})
