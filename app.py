import copy
import html
import io
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import yfinance as yf

# ==============================================================================
# 1. PAGE CONFIG & GLOBAL STYLING
# ==============================================================================
st.set_page_config(
    page_title="Aktien & Makro Dashboard Pro",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    div[data-testid="stMetric"] {
        background-color: #161b26;
        border: 1px solid #262e3f;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .fred-card {
        background-color: #161b26;
        border: 1px solid #283144;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        min-height: 142px;
    }
    .fred-card-title {
        font-size: 0.90rem;
        font-weight: 600;
        color: #c9d4e8;
        margin-bottom: 6px;
    }
    .fred-card-val {
        font-size: 1.55rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
        margin-bottom: 6px;
    }
    .fred-card-sub {
        font-size: 0.78rem;
        color: #93a1bc;
        margin-top: 6px;
    }
    .badge-green {
        display: inline-block;
        background: rgba(34, 197, 94, 0.16);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.4);
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .badge-yellow {
        display: inline-block;
        background: rgba(234, 179, 8, 0.16);
        color: #facc15;
        border: 1px solid rgba(234, 179, 8, 0.4);
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .badge-red {
        display: inline-block;
        background: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .badge-blue {
        display: inline-block;
        background: rgba(59, 130, 246, 0.16);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.4);
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
    }
    .info-callout {
        background-color: #172033;
        border-left: 4px solid #3b82f6;
        padding: 14px 18px;
        border-radius: 8px;
        color: #dbe6f6;
        font-size: 0.92rem;
        line-height: 1.55;
    }
    .judgment-box {
        background-color: #151c28;
        border: 1px solid #2b374e;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 8px;
        margin-bottom: 14px;
    }
    .index-fazit-card {
        background-color: #151c28;
        border: 1px solid #263147;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .level-card {
        background-color: #151c28;
        border-left: 4px solid #38bdf8;
        border-top: 1px solid #263147;
        border-right: 1px solid #263147;
        border-bottom: 1px solid #263147;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(22,27,38,0.62)",
    font=dict(color="#e2e8f0", size=12),
    margin=dict(l=46, r=24, t=36, b=38),
    xaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.12)", zeroline=False),
    yaxis=dict(showgrid=True, gridcolor="rgba(148,163,184,0.12)", zeroline=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
)


def apply_chart_layout(fig: go.Figure, **overrides) -> go.Figure:
    """Safely merges CHART_LAYOUT with overrides without TypeError on duplicate keys."""
    layout = copy.deepcopy(CHART_LAYOUT)
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(layout.get(key), dict):
            layout[key] = {**layout[key], **val}
        else:
            layout[key] = val
    fig.update_layout(**layout)
    return fig


def fmt_de(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
        return "—"
    s = f"{float(val):,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{s}{suffix}"


def fmt_signed_de(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
        return "—"
    sign = "+" if float(val) > 0 else ""
    return f"{sign}{fmt_de(val, decimals, suffix)}"


# ==============================================================================
# 2. EXPANDED STOCK UNIVERSE (120+ TOP-AKTIEN WELTWEIT + WELTWEITE LIVE-SUCHE)
# ==============================================================================
STOCK_UNIVERSE: Dict[str, dict] = {
    # --- USA: Tech, KI & Halbleiter ---
    "NVDA": {"name": "NVIDIA Corporation", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "MSFT": {"name": "Microsoft Corporation", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "AAPL": {"name": "Apple Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "GOOGL": {"name": "Alphabet Inc. (Class A)", "region": "USA", "sector": "Kommunikation", "currency": "USD"},
    "AMZN": {"name": "Amazon.com Inc.", "region": "USA", "sector": "Zyklischer Konsum", "currency": "USD"},
    "META": {"name": "Meta Platforms Inc.", "region": "USA", "sector": "Kommunikation", "currency": "USD"},
    "TSLA": {"name": "Tesla Inc.", "region": "USA", "sector": "Zyklischer Konsum", "currency": "USD"},
    "AVGO": {"name": "Broadcom Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "AMD": {"name": "Advanced Micro Devices Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "TSM": {"name": "Taiwan Semiconductor Manufacturing Co. (TSMC)", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "QCOM": {"name": "QUALCOMM Incorporated", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "INTC": {"name": "Intel Corporation", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "MU": {"name": "Micron Technology Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "ORCL": {"name": "Oracle Corporation", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "ARM": {"name": "Arm Holdings plc", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "AMAT": {"name": "Applied Materials Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "AMBA": {"name": "Ambarella Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "PLTR": {"name": "Palantir Technologies Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "NFLX": {"name": "Netflix Inc.", "region": "USA", "sector": "Kommunikation", "currency": "USD"},
    "TTWO": {"name": "Take-Two Interactive Software Inc.", "region": "USA", "sector": "Kommunikation", "currency": "USD"},
    "CRM": {"name": "Salesforce Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "CRWD": {"name": "CrowdStrike Holdings Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "PANW": {"name": "Palo Alto Networks Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "HPQ": {"name": "HP Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "SNDK": {"name": "SanDisk Corporation", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "SMCI": {"name": "Super Micro Computer Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "UBER": {"name": "Uber Technologies Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "SPOT": {"name": "Spotify Technology S.A.", "region": "USA", "sector": "Kommunikation", "currency": "USD"},
    "SHOP": {"name": "Shopify Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "NET": {"name": "Cloudflare Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "SNOW": {"name": "Snowflake Inc.", "region": "USA", "sector": "Technologie", "currency": "USD"},
    # --- USA: Energie, Kernkraft & Rohstoffe ---
    "GEV": {"name": "GE Vernova Inc.", "region": "USA", "sector": "Industrie", "currency": "USD"},
    "VST": {"name": "Vistra Corp.", "region": "USA", "sector": "Versorger", "currency": "USD"},
    "CEG": {"name": "Constellation Energy Corporation", "region": "USA", "sector": "Versorger", "currency": "USD"},
    "NEE": {"name": "NextEra Energy Inc.", "region": "USA", "sector": "Versorger", "currency": "USD"},
    "CCJ": {"name": "Cameco Corporation", "region": "USA", "sector": "Energie", "currency": "USD"},
    "LAC": {"name": "Lithium Americas Corp.", "region": "USA", "sector": "Grundstoffe", "currency": "USD"},
    "ALB": {"name": "Albemarle Corporation", "region": "USA", "sector": "Grundstoffe", "currency": "USD"},
    "XOM": {"name": "Exxon Mobil Corporation", "region": "USA", "sector": "Energie", "currency": "USD"},
    "CVX": {"name": "Chevron Corporation", "region": "USA", "sector": "Energie", "currency": "USD"},
    # --- USA: Krypto, Finanzen, Gesundheit, Industrie & Konsum ---
    "COIN": {"name": "Coinbase Global Inc.", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "MSTR": {"name": "Strategy Inc. (MicroStrategy)", "region": "USA", "sector": "Technologie", "currency": "USD"},
    "HOOD": {"name": "Robinhood Markets Inc.", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "PYPL": {"name": "PayPal Holdings Inc.", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "JPM": {"name": "JPMorgan Chase & Co.", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "V": {"name": "Visa Inc.", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "MA": {"name": "Mastercard Incorporated", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "BRK-B": {"name": "Berkshire Hathaway Inc. (Class B)", "region": "USA", "sector": "Finanzen", "currency": "USD"},
    "UNH": {"name": "UnitedHealth Group Inc.", "region": "USA", "sector": "Gesundheit", "currency": "USD"},
    "LLY": {"name": "Eli Lilly and Company", "region": "USA", "sector": "Gesundheit", "currency": "USD"},
    "JNJ": {"name": "Johnson & Johnson", "region": "USA", "sector": "Gesundheit", "currency": "USD"},
    "ABBV": {"name": "AbbVie Inc.", "region": "USA", "sector": "Gesundheit", "currency": "USD"},
    "PFE": {"name": "Pfizer Inc.", "region": "USA", "sector": "Gesundheit", "currency": "USD"},
    "NKE": {"name": "NIKE Inc.", "region": "USA", "sector": "Zyklischer Konsum", "currency": "USD"},
    "WMT": {"name": "Walmart Inc.", "region": "USA", "sector": "Basiskonsum", "currency": "USD"},
    "COST": {"name": "Costco Wholesale Corporation", "region": "USA", "sector": "Basiskonsum", "currency": "USD"},
    "CAT": {"name": "Caterpillar Inc.", "region": "USA", "sector": "Industrie", "currency": "USD"},
    "LMT": {"name": "Lockheed Martin Corporation", "region": "USA", "sector": "Industrie", "currency": "USD"},
    "BA": {"name": "The Boeing Company", "region": "USA", "sector": "Industrie", "currency": "USD"},
    # --- Deutschland (DAX, MDAX & Nebenwerte) ---
    "ENR.DE": {"name": "Siemens Energy AG", "region": "Europa", "sector": "Energie", "currency": "EUR"},
    "ADS.DE": {"name": "Adidas AG", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "SAP.DE": {"name": "SAP SE", "region": "Europa", "sector": "Technologie", "currency": "EUR"},
    "SIE.DE": {"name": "Siemens AG", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "RHM.DE": {"name": "Rheinmetall AG", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "MTX.DE": {"name": "MTU Aero Engines AG", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "HAG.DE": {"name": "HENSOLDT AG", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "R3NK.DE": {"name": "RENK Group AG", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "AIR.DE": {"name": "Airbus SE", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "ALV.DE": {"name": "Allianz SE", "region": "Europa", "sector": "Finanzen", "currency": "EUR"},
    "MUV2.DE": {"name": "Münchener Rückversicherungs-Gesellschaft AG", "region": "Europa", "sector": "Finanzen", "currency": "EUR"},
    "HNR1.DE": {"name": "Hannover Rück SE", "region": "Europa", "sector": "Finanzen", "currency": "EUR"},
    "IFX.DE": {"name": "Infineon Technologies AG", "region": "Europa", "sector": "Technologie", "currency": "EUR"},
    "DTE.DE": {"name": "Deutsche Telekom AG", "region": "Europa", "sector": "Kommunikation", "currency": "EUR"},
    "DBK.DE": {"name": "Deutsche Bank AG", "region": "Europa", "sector": "Finanzen", "currency": "EUR"},
    "CBK.DE": {"name": "Commerzbank AG", "region": "Europa", "sector": "Finanzen", "currency": "EUR"},
    "DHL.DE": {"name": "Deutsche Post AG (DHL Group)", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "BAYN.DE": {"name": "Bayer AG", "region": "Europa", "sector": "Gesundheit", "currency": "EUR"},
    "BAS.DE": {"name": "BASF SE", "region": "Europa", "sector": "Grundstoffe", "currency": "EUR"},
    "EOAN.DE": {"name": "E.ON SE", "region": "Europa", "sector": "Versorger", "currency": "EUR"},
    "RWE.DE": {"name": "RWE AG", "region": "Europa", "sector": "Versorger", "currency": "EUR"},
    "BMW.DE": {"name": "Bayerische Motoren Werke AG (BMW)", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "MBG.DE": {"name": "Mercedes-Benz Group AG", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "VOW3.DE": {"name": "Volkswagen AG (Vorzüge)", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "P911.DE": {"name": "Dr. Ing. h.c. F. Porsche AG", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "HEI.DE": {"name": "Heidelberg Materials AG", "region": "Europa", "sector": "Grundstoffe", "currency": "EUR"},
    "MRK.DE": {"name": "Merck KGaA", "region": "Europa", "sector": "Gesundheit", "currency": "EUR"},
    "SRT3.DE": {"name": "Sartorius AG", "region": "Europa", "sector": "Gesundheit", "currency": "EUR"},
    "SHL.DE": {"name": "Siemens Healthineers AG", "region": "Europa", "sector": "Gesundheit", "currency": "EUR"},
    "FRE.DE": {"name": "Fresenius SE & Co. KGaA", "region": "Europa", "sector": "Gesundheit", "currency": "EUR"},
    "BEI.DE": {"name": "Beiersdorf AG", "region": "Europa", "sector": "Basiskonsum", "currency": "EUR"},
    "VNA.DE": {"name": "Vonovia SE", "region": "Europa", "sector": "Immobilien", "currency": "EUR"},
    "ZAL.DE": {"name": "Zalando SE", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "CON.DE": {"name": "Continental AG", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "2GB.DE": {"name": "2G Energy AG", "region": "Europa", "sector": "Energie", "currency": "EUR"},
    "SNG.DE": {"name": "SINGULUS TECHNOLOGIES AG", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    # --- Europa (außerhalb Deutschland) ---
    "ASML.AS": {"name": "ASML Holding N.V.", "region": "Europa", "sector": "Technologie", "currency": "EUR"},
    "SHELL.AS": {"name": "Shell plc", "region": "Europa", "sector": "Energie", "currency": "EUR"},
    "NOVO-B.CO": {"name": "Novo Nordisk A/S", "region": "Europa", "sector": "Gesundheit", "currency": "DKK"},
    "MC.PA": {"name": "LVMH Moët Hennessy Louis Vuitton SE", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "SU.PA": {"name": "Schneider Electric S.E.", "region": "Europa", "sector": "Industrie", "currency": "EUR"},
    "TTE.PA": {"name": "TotalEnergies SE", "region": "Europa", "sector": "Energie", "currency": "EUR"},
    "RACE.MI": {"name": "Ferrari N.V.", "region": "Europa", "sector": "Zyklischer Konsum", "currency": "EUR"},
    "AZN.L": {"name": "AstraZeneca plc", "region": "Europa", "sector": "Gesundheit", "currency": "GBp"},
    "NESN.SW": {"name": "Nestlé S.A.", "region": "Europa", "sector": "Basiskonsum", "currency": "CHF"},
    "NOVN.SW": {"name": "Novartis AG", "region": "Europa", "sector": "Gesundheit", "currency": "CHF"},
    "ROG.SW": {"name": "Roche Holding AG", "region": "Europa", "sector": "Gesundheit", "currency": "CHF"},
    "ABBN.SW": {"name": "ABB Ltd", "region": "Europa", "sector": "Industrie", "currency": "CHF"},
    # --- China / Hongkong (HKD -> EUR) ---
    "1810.HK": {"name": "Xiaomi Corporation", "region": "China / Asien", "sector": "Technologie", "currency": "HKD"},
    "1211.HK": {"name": "BYD Company Limited", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "9988.HK": {"name": "Alibaba Group Holding Limited", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "0700.HK": {"name": "Tencent Holdings Limited", "region": "China / Asien", "sector": "Kommunikation", "currency": "HKD"},
    "9618.HK": {"name": "JD.com Inc.", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "3690.HK": {"name": "Meituan", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "9868.HK": {"name": "XPeng Inc.", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "9866.HK": {"name": "NIO Inc.", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "2015.HK": {"name": "Li Auto Inc.", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "0175.HK": {"name": "Geely Automobile Holdings Limited", "region": "China / Asien", "sector": "Zyklischer Konsum", "currency": "HKD"},
    "9888.HK": {"name": "Baidu Inc.", "region": "China / Asien", "sector": "Kommunikation", "currency": "HKD"},
    "9999.HK": {"name": "NetEase Inc.", "region": "China / Asien", "sector": "Kommunikation", "currency": "HKD"},
    # --- Japan (JPY -> EUR) ---
    "7203.T": {"name": "Toyota Motor Corporation", "region": "Japan", "sector": "Zyklischer Konsum", "currency": "JPY"},
    "6758.T": {"name": "Sony Group Corporation", "region": "Japan", "sector": "Kommunikation", "currency": "JPY"},
    "8035.T": {"name": "Tokyo Electron Limited", "region": "Japan", "sector": "Technologie", "currency": "JPY"},
    "6857.T": {"name": "Advantest Corporation", "region": "Japan", "sector": "Technologie", "currency": "JPY"},
    "7974.T": {"name": "Nintendo Co. Ltd.", "region": "Japan", "sector": "Kommunikation", "currency": "JPY"},
    "9984.T": {"name": "SoftBank Group Corp.", "region": "Japan", "sector": "Kommunikation", "currency": "JPY"},
    "6861.T": {"name": "Keyence Corporation", "region": "Japan", "sector": "Technologie", "currency": "JPY"},
    "9983.T": {"name": "Fast Retailing Co. Ltd.", "region": "Japan", "sector": "Zyklischer Konsum", "currency": "JPY"},
    "8306.T": {"name": "Mitsubishi UFJ Financial Group Inc.", "region": "Japan", "sector": "Finanzen", "currency": "JPY"},
    "6501.T": {"name": "Hitachi Ltd.", "region": "Japan", "sector": "Industrie", "currency": "JPY"},
    "7267.T": {"name": "Honda Motor Co. Ltd.", "region": "Japan", "sector": "Zyklischer Konsum", "currency": "JPY"},
    "4063.T": {"name": "Shin-Etsu Chemical Co. Ltd.", "region": "Japan", "sector": "Grundstoffe", "currency": "JPY"},
}

LEADING_INDICES = [
    {"ticker": "^GSPC", "name": "S&P 500 (USA)", "region": "USA"},
    {"ticker": "^IXIC", "name": "Nasdaq Composite (USA)", "region": "USA"},
    {"ticker": "^NDX", "name": "Nasdaq 100 (USA)", "region": "USA"},
    {"ticker": "^DJI", "name": "Dow Jones Industrial Average (USA)", "region": "USA"},
    {"ticker": "^GDAXI", "name": "DAX Performance-Index (Deutschland)", "region": "Europa"},
    {"ticker": "^MDAXI", "name": "MDAX (Deutschland)", "region": "Europa"},
    {"ticker": "^STOXX50E", "name": "EURO STOXX 50 (Eurozone)", "region": "Europa"},
    {"ticker": "^N225", "name": "Nikkei 225 (Japan)", "region": "Asien"},
    {"ticker": "^HSI", "name": "Hang Seng Index (Hongkong / China)", "region": "Asien"},
    {"ticker": "GC=F", "name": "Gold Futures (EUR/oz)", "region": "Rohstoffe", "convert_usd_to_eur": True, "unit": " €"},
    {"ticker": "BTC-USD", "name": "Bitcoin (EUR)", "region": "Krypto", "convert_usd_to_eur": True, "unit": " €"},
]


# ==============================================================================
# 3. DATA FETCHING, GLOBAL LIVE SEARCH & FX CONVERSION HELPERS
# ==============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def get_fx_rates_to_eur() -> Dict[str, float]:
    """Returns multiplier to convert 1 unit of foreign currency into EUR."""
    rates = {"EUR": 1.0}
    pairs = {
        "USD": "EURUSD=X",
        "HKD": "EURHKD=X",
        "JPY": "EURJPY=X",
        "GBP": "EURGBP=X",
        "CHF": "EURCHF=X",
        "DKK": "EURDKK=X",
        "CNY": "EURCNY=X",
        "CAD": "EURCAD=X",
        "SEK": "EURSEK=X",
        "NOK": "EURNOK=X",
        "AUD": "EURAUD=X",
        "KRW": "EURKRW=X",
        "TWD": "EURTWD=X",
        "PLN": "EURPLN=X",
        "SGD": "EURSGD=X",
    }
    fallbacks = {
        "USD": 1.08,
        "HKD": 8.42,
        "JPY": 165.0,
        "GBP": 0.84,
        "CHF": 0.94,
        "DKK": 7.46,
        "CNY": 7.80,
        "CAD": 1.50,
        "SEK": 11.40,
        "NOK": 11.75,
        "AUD": 1.65,
        "KRW": 1490.0,
        "TWD": 34.8,
        "PLN": 4.30,
        "SGD": 1.44,
    }
    for ccy, pair in pairs.items():
        try:
            hist = yf.Ticker(pair).history(period="5d")
            if not hist.empty and "Close" in hist.columns:
                px_val = float(hist["Close"].dropna().iloc[-1])
                if px_val > 0:
                    rates[ccy] = 1.0 / px_val
                    continue
        except Exception:
            pass
        rates[ccy] = 1.0 / fallbacks[ccy]
    return rates


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_single_fx_to_eur(ccy: str) -> Optional[float]:
    """Dynamically fetches EUR conversion multiplier for currencies not in the base dict."""
    if ccy == "EUR":
        return 1.0
    try:
        hist = yf.Ticker(f"EUR{ccy}=X").history(period="5d")
        if not hist.empty and "Close" in hist.columns:
            px_val = float(hist["Close"].dropna().iloc[-1])
            if px_val > 0:
                return 1.0 / px_val
    except Exception:
        pass
    return None


@st.cache_data(ttl=1800, show_spinner=False)
def search_stocks_globally(query: str, max_results: int = 18) -> List[dict]:
    """
    Searches ALL publicly traded stocks, ETFs, indices & cryptos worldwide via Yahoo Finance
    by company name, ticker symbol, or ISIN (plus instant local matches).
    """
    q = query.strip()
    if len(q) < 2:
        return []

    results: List[dict] = []
    seen: set = set()
    q_low = q.lower()

    # 1. Instant local matches from STOCK_UNIVERSE
    for sym, meta in STOCK_UNIVERSE.items():
        if q_low in sym.lower() or q_low in meta["name"].lower():
            seen.add(sym.upper())
            results.append(
                {
                    "symbol": sym,
                    "name": meta["name"],
                    "exchange": meta["region"],
                    "quoteType": "EQUITY",
                }
            )

    # 2. Live global search via Yahoo Finance Autocomplete API
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
    }
    params = {
        "q": q,
        "quotesCount": max_results,
        "newsCount": 0,
        "enableFuzzyQuery": True,
        "lang": "de-DE",
        "region": "DE",
    }

    quotes = []
    for base_url in (
        "https://query2.finance.yahoo.com/v1/finance/search",
        "https://query1.finance.yahoo.com/v1/finance/search",
    ):
        try:
            resp = requests.get(base_url, params=params, headers=headers, timeout=(2.5, 4.5))
            if resp.status_code == 200:
                quotes = resp.json().get("quotes", [])
                if quotes:
                    break
        except Exception:
            continue

    # 3. Optional fallback via yfinance.Search (newer yfinance versions)
    if not quotes and hasattr(yf, "Search"):
        try:
            s_obj = yf.Search(q, max_results=max_results)
            quotes = getattr(s_obj, "quotes", []) or []
        except Exception:
            quotes = []

    allowed_types = {"EQUITY", "ETF", "INDEX", "CRYPTOCURRENCY", "MUTUALFUND", "FUTURE"}
    for item in quotes:
        sym = str(item.get("symbol") or "").strip()
        if not sym or sym.upper() in seen:
            continue
        qtype = str(item.get("quoteType") or "EQUITY").upper()
        if qtype not in allowed_types:
            continue
        name = str(item.get("longname") or item.get("shortname") or sym).strip()
        exch = str(item.get("exchDisp") or item.get("exchange") or "").strip()
        seen.add(sym.upper())
        results.append(
            {
                "symbol": sym,
                "name": name,
                "exchange": exch,
                "quoteType": qtype,
            }
        )

    return results[:max_results]


def render_global_stock_selector(
    key_prefix: str,
    extra_presets: Optional[Dict[str, str]] = None,
) -> str:
    """
    Renders a universal stock selector with live worldwide search (Name, ISIN, Ticker)
    so EVERY publicly traded stock in the world can be selected immediately.
    """
    preset_map = {f"{meta['name']} ({t})": t for t, meta in STOCK_UNIVERSE.items()}
    if extra_presets:
        preset_map.update(extra_presets)

    col_s, col_d = st.columns([1.45, 1.85])
    with col_s:
        search_q = st.text_input(
            "🌍 Weltweite Aktiensuche (Name, ISIN oder Kürzel)",
            value="",
            placeholder="z. B. Siemens Energy, Airbus, DE000ENER6Y0, NVDA ...",
            key=f"{key_prefix}_global_search",
        )

    with col_d:
        q_clean = search_q.strip()
        if len(q_clean) >= 2:
            matches = search_stocks_globally(q_clean)
            if matches:
                match_map = {}
                for m in matches:
                    ex_part = f" · {m['exchange']}" if m.get("exchange") else ""
                    lbl = f"{m['name']} ({m['symbol']}{ex_part})"
                    match_map[lbl] = m["symbol"]
                chosen_lbl = st.selectbox(
                    f"Suchergebnisse weltweit ({len(matches)} Treffer)",
                    list(match_map.keys()),
                    index=0,
                    key=f"{key_prefix}_search_select",
                )
                return match_map[chosen_lbl]
            else:
                direct_ticker = q_clean.upper()
                st.selectbox(
                    "Direkte Ticker-Eingabe",
                    [f"Direkt laden: {direct_ticker}"],
                    index=0,
                    key=f"{key_prefix}_direct_select",
                )
                return direct_ticker
        else:
            chosen_preset = st.selectbox(
                f"Oder aus Top-Liste wählen ({len(preset_map)} Werte)",
                list(preset_map.keys()),
                index=0,
                key=f"{key_prefix}_preset_select",
            )
            return preset_map[chosen_preset]


def _download_history_plain(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """Thread-safe raw Yahoo Finance history download without Streamlit cache calls."""
    try:
        df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.copy()
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_price_history(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    return _download_history_plain(ticker, period=period, interval=interval)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_ticker_info(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def resolve_stock_name(ticker: str, info: Optional[dict] = None) -> str:
    t_up = ticker.upper().strip()
    if t_up in STOCK_UNIVERSE:
        return STOCK_UNIVERSE[t_up]["name"]
    if info:
        name = info.get("longName") or info.get("shortName")
        if name:
            return str(name)
    return t_up


def resolve_currency_and_fx(
    ticker: str,
    info: Optional[dict] = None,
    rates: Optional[Dict[str, float]] = None,
) -> Tuple[str, float]:
    t_up = ticker.upper().strip()
    fx_rates = rates if rates is not None else get_fx_rates_to_eur()
    raw_info_ccy = str(info["currency"]).strip() if (info and info.get("currency")) else None

    if raw_info_ccy in ("GBp", "GBX"):
        return raw_info_ccy, fx_rates.get("GBP", 1.19) / 100.0

    if t_up in STOCK_UNIVERSE:
        ccy = STOCK_UNIVERSE[t_up]["currency"]
        if ccy in ("GBp", "GBX"):
            return ccy, fx_rates.get("GBP", 1.19) / 100.0
    elif raw_info_ccy:
        ccy = raw_info_ccy.upper()
    else:
        eur_suffixes = (
            ".DE", ".F", ".SG", ".MU", ".DU", ".HM", ".BE", ".HA",
            ".AS", ".PA", ".MI", ".MC", ".BR", ".VI", ".HE", ".IR", ".LS",
        )
        if t_up.endswith(eur_suffixes):
            ccy = "EUR"
        elif t_up.endswith(".HK"):
            ccy = "HKD"
        elif t_up.endswith(".T"):
            ccy = "JPY"
        elif t_up.endswith(".L"):
            # London stocks on Yahoo Finance are predominantly quoted in GBp (pence)
            return "GBp", fx_rates.get("GBP", 1.19) / 100.0
        elif t_up.endswith(".SW"):
            ccy = "CHF"
        elif t_up.endswith(".CO"):
            ccy = "DKK"
        elif t_up.endswith((".TO", ".V")):
            ccy = "CAD"
        elif t_up.endswith(".ST"):
            ccy = "SEK"
        elif t_up.endswith(".OL"):
            ccy = "NOK"
        elif t_up.endswith(".AX"):
            ccy = "AUD"
        elif t_up.endswith((".KS", ".KQ")):
            ccy = "KRW"
        elif t_up.endswith(".TW"):
            ccy = "TWD"
        elif t_up.endswith(".WA"):
            ccy = "PLN"
        elif t_up.endswith(".SI"):
            ccy = "SGD"
        else:
            ccy = "USD"

    if ccy in fx_rates:
        return ccy, fx_rates[ccy]

    if rates is None:
        dyn_rate = fetch_single_fx_to_eur(ccy)
        if dyn_rate is not None:
            return ccy, dyn_rate

    return ccy, 1.0


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    close = out["Close"]
    out["SMA20"] = close.rolling(20).mean()
    out["SMA50"] = close.rolling(50).mean()
    out["SMA200"] = close.rolling(200).mean()
    out["BB_MID"] = out["SMA20"]
    std20 = close.rolling(20).std()
    out["BB_UPPER"] = out["BB_MID"] + 2.0 * std20
    out["BB_LOWER"] = out["BB_MID"] - 2.0 * std20

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI14"] = 100 - (100 / (1 + rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_SIGNAL"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_HIST"] = out["MACD"] - out["MACD_SIGNAL"]
    return out


def compute_scores_and_levels(df: pd.DataFrame, fx_to_eur: float, info: dict) -> dict:
    """Computes Trend Score, TFA Turnaround Score, Key Price Levels & Scenarios in EUR."""
    d = add_technical_indicators(df)
    last = d.iloc[-1]
    prev = d.iloc[-2] if len(d) > 1 else last

    close_nat = float(last["Close"])
    close_eur = close_nat * fx_to_eur
    prev_eur = float(prev["Close"]) * fx_to_eur
    chg_1d = ((close_eur / prev_eur) - 1.0) * 100.0 if prev_eur > 0 else 0.0

    sma20 = float(last["SMA20"]) * fx_to_eur if pd.notna(last["SMA20"]) else close_eur
    sma50 = float(last["SMA50"]) * fx_to_eur if pd.notna(last["SMA50"]) else close_eur
    sma200 = float(last["SMA200"]) * fx_to_eur if pd.notna(last["SMA200"]) else close_eur
    rsi = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0
    macd = float(last["MACD"]) if pd.notna(last["MACD"]) else 0.0
    macd_sig = float(last["MACD_SIGNAL"]) if pd.notna(last["MACD_SIGNAL"]) else 0.0

    lookback_252 = d.tail(252)
    lookback_60 = d.tail(60)
    high_52w = float(lookback_252["High"].max()) * fx_to_eur
    low_52w = float(lookback_252["Low"].min()) * fx_to_eur
    recent_high_60 = float(lookback_60["High"].max()) * fx_to_eur
    recent_low_60 = float(lookback_60["Low"].min()) * fx_to_eur

    dist_52w_high = ((close_eur / high_52w) - 1.0) * 100.0 if high_52w > 0 else 0.0
    dist_52w_low = ((close_eur / low_52w) - 1.0) * 100.0 if low_52w > 0 else 0.0

    # 1. Trend-Following Score (0 - 100)
    t_score = 0
    if close_eur > sma200:
        t_score += 30
    if close_eur > sma50:
        t_score += 25
    if sma50 > sma200:
        t_score += 15
    if 48 <= rsi <= 68:
        t_score += 15
    elif 68 < rsi <= 76:
        t_score += 8
    if macd > macd_sig:
        t_score += 10
    if dist_52w_high >= -12.0:
        t_score += 5
    t_score = int(np.clip(t_score, 0, 100))

    # 2. TFA Turnaround Score (0 - 100)
    tfa_score = 0
    if -55.0 <= dist_52w_high <= -18.0:
        tfa_score += 30
    elif dist_52w_high < -55.0:
        tfa_score += 20
    if rsi <= 38:
        tfa_score += 25
    elif 38 < rsi <= 48:
        tfa_score += 18
    if close_eur >= sma20 and close_eur < sma200:
        tfa_score += 20
    if macd > macd_sig and close_eur < sma200:
        tfa_score += 15
    if dist_52w_low <= 18.0:
        tfa_score += 10
    tfa_score = int(np.clip(tfa_score, 0, 100))

    # Entry Zone, Stop Loss & Targets (EUR)
    if t_score >= tfa_score:
        ref_sup = min(close_eur, max(sma50, sma20 * 0.98))
        entry_low = ref_sup * 0.975
        entry_high = min(close_eur * 1.005, ref_sup * 1.015)
        stop_loss = min(sma50 * 0.94, recent_low_60 * 0.98, entry_low * 0.92)
        target_1 = max(high_52w, close_eur * 1.12)
        target_2 = target_1 * 1.15
    else:
        entry_low = max(low_52w * 0.98, close_eur * 0.94)
        entry_high = close_eur * 1.01
        stop_loss = min(low_52w * 0.96, entry_low * 0.91)
        target_1 = max(sma200, close_eur * 1.18)
        target_2 = max(high_52w * 0.92, target_1 * 1.15)

    resistance_key = recent_high_60 if recent_high_60 > close_eur * 1.02 else high_52w
    if resistance_key <= close_eur * 1.01:
        resistance_key = close_eur * 1.06

    support_key = min(sma50, recent_low_60) if sma50 < close_eur else recent_low_60
    if support_key >= close_eur * 0.99:
        support_key = close_eur * 0.94

    analyst_target_nat = info.get("targetMeanPrice")
    analyst_target_eur = float(analyst_target_nat) * fx_to_eur if analyst_target_nat else None

    # Gesamt-Urteil
    if t_score >= 75 and rsi <= 70:
        verdict = "🟢 Starker Trendfolger – Attraktives Setup"
        verdict_detail = (
            "Intakter Aufwärtstrend oberhalb von GD50 und GD200 mit gesundem RSI-Momentum. "
            "Rücksetzer in die Einstiegszone bieten ein gutes Chance-Risiko-Verhältnis."
        )
    elif t_score >= 75 and rsi > 70:
        verdict = "🟡 Starker Trend, aber kurzfristig überkauft"
        verdict_detail = (
            "Der übergeordnete Aufwärtstrend ist stark, der RSI liegt jedoch im überkauften Bereich (>70). "
            "Nicht hinterherlaufen – auf Konsolidierung bis zur Einstiegszone warten."
        )
    elif tfa_score >= 65:
        verdict = "🔵 TFA-Turnaround-Kandidat – Antizyklische Chance"
        verdict_detail = (
            "Deutlicher Abschlag zum 52-Wochen-Hoch bei beginnender technischer Stabilisierung (RSI/MACD/GD20). "
            "Staffelkäufe in der Einstiegszone mit striktem Stop-Loss unterhalb des letzten Tiefs sinnvoll."
        )
    elif t_score >= 50:
        verdict = "🟡 Neutral / Beobachtungsliste"
        verdict_detail = (
            "Gemischtes technisches Bild ohne klares Ausbruchs- oder Kapitulationssignal. "
            "Ausbruch über Widerstand oder Rücksetzer auf Unterstützung abwarten."
        )
    else:
        verdict = "🔴 Schwacher Trend / Abwarten"
        verdict_detail = (
            "Kurs notiert unter den wichtigen gleitenden Durchschnitten ohne bestätigte Bodenbildung. "
            "Vorerst an der Seitenlinie bleiben, bis ein stabiles Umkehrsignal entsteht."
        )

    # Detaillierte Kursmarken mit sauberem HTML (<strong> statt Markdown **)
    key_levels = [
        {
            "label": "🚀 Kursziel / Ausbruchspotenzial",
            "short_label": "Kursziel",
            "price": target_1,
            "dist_pct": ((target_1 / close_eur) - 1.0) * 100.0 if close_eur > 0 else 0.0,
            "color": "#22c55e",
            "dash": "dash",
            "scenario": (
                f"Erreicht der Kurs <strong>{fmt_de(target_1)} €</strong>, wird das mittelfristige Zielniveau erreicht. "
                "Hier setzen häufig erste <strong>Gewinnmitnahmen</strong> ein. Ein nachhaltiger Tagesschlusskurs darüber "
                f"aktiviert weiteres Aufwärtspotenzial in Richtung <strong>{fmt_de(target_2)} €</strong>."
            ),
        },
        {
            "label": "🧱 Schlüssel-Widerstand (Ausbruchsmarke)",
            "short_label": "Widerstand",
            "price": resistance_key,
            "dist_pct": ((resistance_key / close_eur) - 1.0) * 100.0 if close_eur > 0 else 0.0,
            "color": "#eab308",
            "dash": "dot",
            "scenario": (
                f"Bei <strong>{fmt_de(resistance_key)} €</strong> liegt ein markantes Zwischenhoch bzw. das 52-Wochen-Hoch. "
                "<strong>Prallt der Kurs hier ab</strong>, droht eine kurzfristige Konsolidierung. <strong>Bricht er dynamisch "
                "(idealerweise mit hohem Volumen) darüber aus</strong>, entsteht ein starkes prozyklisches Kaufsignal."
            ),
        },
        {
            "label": "🎯 Optimale Einstiegszone (Pullback-Bereich)",
            "short_label": "Einstiegszone",
            "price": (entry_low + entry_high) / 2.0,
            "price_range": f"{fmt_de(entry_low)} € – {fmt_de(entry_high)} €",
            "dist_pct": ((((entry_low + entry_high) / 2.0) / close_eur) - 1.0) * 100.0 if close_eur > 0 else 0.0,
            "color": "#38bdf8",
            "dash": "solid",
            "scenario": (
                f"Läuft die Aktie in den Bereich <strong>{fmt_de(entry_low)} € – {fmt_de(entry_high)} €</strong> zurück, "
                "trifft sie auf eine technisch interessante Kaufzone nahe gleitender Durchschnitte. "
                "Dreht der Kurs hier mit grünen Tageskerzen wieder nach oben, bietet sich ein Einstieg mit engem Risiko an."
            ),
        },
        {
            "label": "🟣 Langfristige Trendlinie (GD 200)",
            "short_label": "GD 200",
            "price": sma200,
            "dist_pct": ((sma200 / close_eur) - 1.0) * 100.0 if close_eur > 0 else 0.0,
            "color": "#a855f7",
            "dash": "solid",
            "scenario": (
                f"Die 200-Tage-Linie bei <strong>{fmt_de(sma200)} €</strong> trennt institutionell Bullen- von Bärenmärkten. "
                + (
                    "Da der Kurs <strong>darüber</strong> liegt, dient sie bei stärkeren Korrekturen als massive Auffangzone. "
                    "Ein Bruch darunter wäre ein ernsthaftes Verkaufssignal."
                    if close_eur >= sma200
                    else "Da der Kurs <strong>darunter</strong> liegt, wirkt sie als harter Widerstand. Eine Rückeroberung "
                    "über diese Marke würde einen nachhaltigen Turnaround bestätigen."
                )
            ),
        },
        {
            "label": "🛑 Kritische Stop-Loss- / Bruchmarke",
            "short_label": "Stop-Loss",
            "price": stop_loss,
            "dist_pct": ((stop_loss / close_eur) - 1.0) * 100.0 if close_eur > 0 else 0.0,
            "color": "#ef4444",
            "dash": "dash",
            "scenario": (
                f"Fällt der Kurs per Tagesschluss unter <strong>{fmt_de(stop_loss)} €</strong>, wird die aktuelle "
                "Unterstützungsstruktur gebrochen. Es droht eine <strong>Stop-Loss-Welle</strong> mit beschleunigtem "
                "Abgabedruck – das bullische Setup wäre damit vorerst ungültig (Risikobegrenzung greift)."
            ),
        },
    ]

    return {
        "df": d,
        "close_nat": close_nat,
        "close_eur": close_eur,
        "chg_1d": chg_1d,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "rsi": rsi,
        "macd": macd,
        "macd_sig": macd_sig,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "dist_52w_high": dist_52w_high,
        "t_score": t_score,
        "tfa_score": tfa_score,
        "entry_low": entry_low,
        "entry_high": entry_high,
        "stop_loss": stop_loss,
        "target_1": target_1,
        "target_2": target_2,
        "resistance_key": resistance_key,
        "support_key": support_key,
        "analyst_target_eur": analyst_target_eur,
        "verdict": verdict,
        "verdict_detail": verdict_detail,
        "key_levels": key_levels,
    }


def compute_dividend_yield_pct(info: dict, close_nat: float) -> Optional[float]:
    """Safely computes dividend yield in % across different yfinance versions."""
    trailing_y = info.get("trailingAnnualDividendYield")
    if isinstance(trailing_y, (int, float)) and not np.isnan(trailing_y) and trailing_y >= 0:
        if trailing_y > 0:
            return float(trailing_y) * 100.0

    div_rate = info.get("dividendRate")
    raw_ccy = str(info.get("currency") or "")
    if isinstance(div_rate, (int, float)) and not np.isnan(div_rate) and div_rate > 0 and close_nat > 0:
        if raw_ccy in ("GBp", "GBX") and (div_rate / close_nat) < 0.005:
            return (float(div_rate) * 100.0 / close_nat) * 100.0
        return (float(div_rate) / close_nat) * 100.0

    div_y = info.get("dividendYield")
    if isinstance(div_y, (int, float)) and not np.isnan(div_y) and div_y >= 0:
        if div_y == 0:
            return 0.0
        return float(div_y) * 100.0 if div_y < 0.15 else float(div_y)

    return None


@st.cache_data(ttl=900, show_spinner=False)
def run_parallel_stock_scan(
    tickers_tuple: Tuple[str, ...],
    fx_rates: Dict[str, float],
) -> pd.DataFrame:
    """Scans a batch of tickers in parallel using threads and returns a EUR DataFrame."""

    def _scan_one(ticker: str) -> Optional[dict]:
        df_s = _download_history_plain(ticker, period="1y", interval="1d")
        if df_s.empty or len(df_s) < 60:
            return None
        meta = STOCK_UNIVERSE.get(ticker)
        info_local: dict = {}
        if meta is None:
            try:
                raw_info = yf.Ticker(ticker).info
                if isinstance(raw_info, dict):
                    info_local = raw_info
            except Exception:
                info_local = {}
            name = resolve_stock_name(ticker, info_local)
            region = "Eigene Auswahl"
            sector = str(info_local.get("sector") or "Individuell")
        else:
            name = meta["name"]
            region = meta["region"]
            sector = meta["sector"]

        _, fx_eur = resolve_currency_and_fx(ticker, info_local if info_local else None, rates=fx_rates)
        res = compute_scores_and_levels(df_s, fx_eur, info_local)
        return {
            "Unternehmen": name,
            "Ticker": ticker,
            "Region": region,
            "Sektor": sector,
            "Kurs (EUR)": round(res["close_eur"], 2),
            "1T (%)": round(res["chg_1d"], 2),
            "Trend-Score": res["t_score"],
            "TFA-Score": res["tfa_score"],
            "RSI (14)": round(res["rsi"], 1),
            "Abstand 52W-Hoch (%)": round(res["dist_52w_high"], 1),
            "Einstiegszone (EUR)": f"{fmt_de(res['entry_low'])} – {fmt_de(res['entry_high'])} €",
            "Kursziel 1 (EUR)": round(res["target_1"], 2),
            "Begründung": res["verdict"],
        }

    scan_rows: List[dict] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(_scan_one, t) for t in tickers_tuple]
        for fut in as_completed(futures):
            try:
                item = fut.result()
                if item is not None:
                    scan_rows.append(item)
            except Exception:
                continue

    return pd.DataFrame(scan_rows)


# ==============================================================================
# 4. FAST, NON-HANGING FRED / MACRO DATA FETCHER (REZESSIONS-BAROMETER)
# ==============================================================================
FRED_SPECS = [
    {
        "id": "SAHMREALTIME",
        "title": "Sahm-Regel Rezessionsindikator (SAHMREALTIME)",
        "unit": " Pkt.",
        "decimals": 2,
        "threshold_label": "Alarm ab ≥ 0,50",
        "threshold_val": 0.50,
        "weight": 25,
        "is_yoy": False,
        "fallback_val": 0.23,
        "fallback_series": [
            ("2022-01-01", 0.00), ("2022-07-01", 0.00), ("2023-01-01", 0.03),
            ("2023-07-01", 0.13), ("2024-01-01", 0.27), ("2024-07-01", 0.53),
            ("2025-01-01", 0.30), ("2025-07-01", 0.20), ("2026-01-01", 0.23),
            ("2026-06-01", 0.27), ("2026-10-01", 0.23),
        ],
        "description": (
            "Die **Sahm-Regel** (entwickelt von Fed-Ökonomin Claudia Sahm) misst den Anstieg des "
            "3-Monats-Durchschnitts der US-Arbeitslosenquote gegenüber ihrem Tiefpunkt der vorangegangenen "
            "12 Monate. Historisch hat jedes Überschreiten der Marke von **0,50 Prozentpunkten** seit 1970 "
            "zuverlässig den Beginn einer US-Rezession signalisiert."
        ),
    },
    {
        "id": "T10Y2Y",
        "title": "US-Zinsstrukturkurve (10J – 2J) (T10Y2Y)",
        "unit": " %",
        "decimals": 2,
        "threshold_label": "Inversion < 0,0 %",
        "threshold_val": 0.0,
        "weight": 20,
        "is_yoy": False,
        "fallback_val": 0.38,
        "fallback_series": [
            ("2022-01-01", 0.78), ("2022-07-01", -0.22), ("2023-01-01", -0.70),
            ("2023-07-01", -0.95), ("2024-01-01", -0.35), ("2024-09-01", 0.06),
            ("2025-01-01", 0.32), ("2025-07-01", 0.45), ("2026-01-01", 0.41),
            ("2026-06-01", 0.36), ("2026-10-01", 0.38),
        ],
        "description": (
            "Die **US-Zinsstrukturkurve** zeigt die Renditedifferenz zwischen 10-jährigen und 2-jährigen "
            "US-Staatsanleihen. Eine **inverse Zinskurve (< 0,0 %)** deutet auf restriktive Geldpolitik und "
            "fallende Wachstumserwartungen hin. Besonders kritisch ist oft die anschließende "
            "Re-Steepening-Phase (Wiederanstieg über 0 %), wenn die Fed beginnt, Zinsen schnell zu senken."
        ),
    },
    {
        "id": "BAMLH0A0HYM2",
        "title": "High-Yield Credit Spreads (BAMLH0A0HYM2)",
        "unit": " %",
        "decimals": 2,
        "threshold_label": "Stress ab > 5,0 %",
        "threshold_val": 5.0,
        "weight": 20,
        "is_yoy": False,
        "fallback_val": 3.15,
        "fallback_series": [
            ("2022-01-01", 3.10), ("2022-07-01", 5.25), ("2023-01-01", 4.30),
            ("2023-07-01", 3.90), ("2024-01-01", 3.45), ("2024-08-01", 3.70),
            ("2025-01-01", 2.95), ("2025-07-01", 3.25), ("2026-01-01", 3.10),
            ("2026-06-01", 3.20), ("2026-10-01", 3.15),
        ],
        "description": (
            "Der **ICE BofA US High Yield Option-Adjusted Spread** misst den Risikoaufschlag, den "
            "Unternehmen mit schwächerer Bonität gegenüber US-Staatsanleihen zahlen müssen. Werte unter "
            "3,5 % zeigen Sorglosigkeit, während ein Sprung über **5,0 %** akuten Kreditstress und "
            "steigende Ausfallrisiken an den Anleihemärkten signalisiert."
        ),
    },
    {
        "id": "UMCSENT",
        "title": "US-Konsumentenstimmung (Michigan) (UMCSENT)",
        "unit": " Pkt.",
        "decimals": 1,
        "threshold_label": "Schwach < 65 Pkt.",
        "threshold_val": 65.0,
        "weight": 15,
        "is_yoy": False,
        "fallback_val": 69.5,
        "fallback_series": [
            ("2022-01-01", 67.2), ("2022-06-01", 50.0), ("2023-01-01", 64.9),
            ("2023-07-01", 71.5), ("2024-01-01", 79.0), ("2024-07-01", 66.4),
            ("2025-01-01", 71.1), ("2025-07-01", 67.8), ("2026-01-01", 68.4),
            ("2026-06-01", 70.1), ("2026-10-01", 69.5),
        ],
        "description": (
            "Der **University of Michigan Consumer Sentiment Index** erfasst die Konsumlaune und "
            "wirtschaftlichen Erwartungen der US-Privathaushalte. Da der private Konsum rund 70 % des "
            "US-BIP ausmacht, deuten Werte unter **65 Punkten** auf deutliche Kaufzurückhaltung hin."
        ),
    },
    {
        "id": "CPIAUCSL",
        "title": "US-Inflation (CPI YoY) (CPIAUCSL)",
        "unit": " %",
        "decimals": 2,
        "threshold_label": "Hoch > 3,5 %",
        "threshold_val": 3.5,
        "weight": 10,
        "is_yoy": True,
        "fallback_val": 2.60,
        "fallback_series": [
            ("2022-01-01", 7.50), ("2022-06-01", 9.06), ("2023-01-01", 6.41),
            ("2023-07-01", 3.18), ("2024-01-01", 3.09), ("2024-09-01", 2.44),
            ("2025-01-01", 2.85), ("2025-07-01", 2.70), ("2026-01-01", 2.65),
            ("2026-06-01", 2.55), ("2026-10-01", 2.60),
        ],
        "description": (
            "Die **US-Verbraucherpreisinflation (CPI YoY)** misst die jährliche Teuerungsrate. Werte "
            "deutlich über **3,5 %** zwingen die US-Notenbank Fed zu einem restriktiven Zinskurs und "
            "belasten die reale Kaufkraft der Haushalte."
        ),
    },
    {
        "id": "FEDFUNDS",
        "title": "US-Leitzins (Fed Funds Rate) (FEDFUNDS)",
        "unit": " %",
        "decimals": 2,
        "threshold_label": "Restriktiv > 4,5 %",
        "threshold_val": 4.5,
        "weight": 10,
        "is_yoy": False,
        "fallback_val": 3.75,
        "fallback_series": [
            ("2022-01-01", 0.08), ("2022-07-01", 1.68), ("2023-01-01", 4.33),
            ("2023-08-01", 5.33), ("2024-07-01", 5.33), ("2024-12-01", 4.48),
            ("2025-06-01", 4.25), ("2025-12-01", 4.00), ("2026-06-01", 3.85),
            ("2026-10-01", 3.75),
        ],
        "description": (
            "Die **Effective Federal Funds Rate** ist der zentrale US-Leitzins. Ein Zinsniveau oberhalb "
            "von **4,5 %** wirkt als deutliche Konjunkturbremse für Immobilienmarkt, Unternehmensinvestitionen "
            "und Refinanzierungen."
        ),
    },
]


def _make_fallback_df(sp: dict) -> pd.DataFrame:
    fb_df = pd.DataFrame(sp["fallback_series"], columns=["DATE", "VALUE"])
    fb_df["DATE"] = pd.to_datetime(fb_df["DATE"])
    fb_df["VALUE"] = pd.to_numeric(fb_df["VALUE"])
    return fb_df


def _fetch_single_fred_fast(sp: dict, api_key: Optional[str] = None) -> Tuple[pd.DataFrame, str]:
    """
    Fetches one FRED series with strict short timeouts so Streamlit Cloud NEVER hangs:
    1. Official FRED API (if FRED_API_KEY was provided)
    2. Direct FRED CSV (fast 3.5s timeout)
    3. DBnomics FRED JSON Mirror (via provider/series query)
    4. Live Yahoo Finance Market Proxy (for T10Y2Y & FEDFUNDS)
    5. Verified Macro Reference fallback (clearly labeled)
    """
    sid = sp["id"]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json,text/csv,text/plain,*/*",
    }

    if api_key:
        try:
            r = requests.get(
                "https://api.stlouisfed.org/fred/series/observations",
                params={"series_id": sid, "api_key": api_key, "file_type": "json"},
                headers=headers,
                timeout=(2.5, 4.0),
            )
            r.raise_for_status()
            obs = r.json().get("observations", [])
            rows = [(o["date"], o["value"]) for o in obs if o.get("value") not in (None, ".")]
            if rows:
                df = pd.DataFrame(rows, columns=["DATE", "VALUE"])
                df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
                df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
                df = df.dropna().sort_values("DATE").reset_index(drop=True)
                if not df.empty:
                    return df, "FRED API (Live)"
        except Exception:
            pass

    try:
        r_csv = requests.get(
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
            headers=headers,
            timeout=(2.0, 3.5),
        )
        if r_csv.status_code == 200:
            txt = r_csv.text.strip()
            if txt and not txt.lstrip().startswith("<"):
                df = pd.read_csv(io.StringIO(txt))
                if len(df.columns) >= 2:
                    d_col = "observation_date" if "observation_date" in df.columns else df.columns[0]
                    v_col = sid if sid in df.columns else df.columns[1]
                    out = pd.DataFrame()
                    out["DATE"] = pd.to_datetime(df[d_col], errors="coerce")
                    out["VALUE"] = pd.to_numeric(df[v_col], errors="coerce")
                    out = out.dropna().sort_values("DATE").reset_index(drop=True)
                    if not out.empty:
                        return out, "FRED Direkt (Live)"
    except Exception:
        pass

    try:
        r_db = requests.get(
            "https://api.db.nomics.world/v22/series",
            params={"provider_code": "FRED", "q": sid, "observations": "1", "limit": 5},
            headers=headers,
            timeout=(2.5, 4.5),
        )
        if r_db.status_code == 200:
            docs = r_db.json().get("series", {}).get("docs", [])
            matched_doc = next((doc for doc in docs if doc.get("series_code") == sid), None)
            if matched_doc:
                periods = matched_doc.get("period", [])
                values = matched_doc.get("value", [])
                if periods and values and len(periods) == len(values):
                    df = pd.DataFrame({"DATE": periods, "VALUE": values})
                    df["DATE"] = pd.to_datetime(df["DATE"], errors="coerce")
                    df["VALUE"] = pd.to_numeric(df["VALUE"], errors="coerce")
                    df = df.dropna().sort_values("DATE").reset_index(drop=True)
                    if not df.empty:
                        return df, "FRED via DBnomics (Live)"
    except Exception:
        pass

    if sid == "T10Y2Y":
        try:
            df10 = yf.Ticker("^TNX").history(period="5y", interval="1wk")
            df3m = yf.Ticker("^IRX").history(period="5y", interval="1wk")
            if not df10.empty and not df3m.empty:
                s10 = df10["Close"].tz_localize(None) if df10.index.tz is not None else df10["Close"]
                s3m = df3m["Close"].tz_localize(None) if df3m.index.tz is not None else df3m["Close"]
                joined = pd.concat([s10.rename("y10"), s3m.rename("y3m")], axis=1).dropna()
                if not joined.empty:
                    out = pd.DataFrame({"DATE": joined.index, "VALUE": (joined["y10"] - joined["y3m"]).values})
                    return out.reset_index(drop=True), "Markt-Proxy 10J–3M (Yahoo Live)"
        except Exception:
            pass

    if sid == "FEDFUNDS":
        try:
            df_irx = yf.Ticker("^IRX").history(period="5y", interval="1wk")
            if not df_irx.empty:
                idx_dt = df_irx.index.tz_localize(None) if df_irx.index.tz is not None else df_irx.index
                out = pd.DataFrame({"DATE": idx_dt, "VALUE": df_irx["Close"].values})
                out = out.dropna().reset_index(drop=True)
                if not out.empty:
                    return out, "US 3M T-Bill Proxy (Yahoo Live)"
        except Exception:
            pass

    return _make_fallback_df(sp), "Referenzstand (FRED-Server blockiert Cloud-IP)"


@st.cache_data(ttl=3600, show_spinner=False)
def compute_recession_indicators() -> Tuple[float, List[dict]]:
    """Loads all 6 indicators in parallel (completes in < 5 seconds even if FRED blocks)."""
    try:
        fred_api_key = st.secrets.get("FRED_API_KEY", None)
    except Exception:
        fred_api_key = None

    fetched_map: Dict[str, Tuple[pd.DataFrame, str]] = {}

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_to_id = {
            executor.submit(_fetch_single_fred_fast, sp, fred_api_key): sp["id"]
            for sp in FRED_SPECS
        }
        for fut in as_completed(future_to_id):
            sid = future_to_id[fut]
            try:
                fetched_map[sid] = fut.result()
            except Exception:
                sp_match = next(x for x in FRED_SPECS if x["id"] == sid)
                fetched_map[sid] = (_make_fallback_df(sp_match), "Referenzstand (Fallback)")

    results = []
    weighted_sum = 0.0
    total_valid_weight = 0.0

    for sp in FRED_SPECS:
        df_raw, source_label = fetched_map[sp["id"]]
        df = df_raw.copy()

        if sp["is_yoy"] and not df.empty and float(df["VALUE"].iloc[-1]) > 50.0:
            df_yoy = df.copy()
            df_yoy["VALUE"] = df_yoy["VALUE"].pct_change(12) * 100.0
            df_yoy = df_yoy.dropna().reset_index(drop=True)
            if not df_yoy.empty:
                df = df_yoy
            else:
                df = _make_fallback_df(sp)
                source_label = "Referenzstand (zu wenige CPI-Datenpunkte)"

        if df.empty:
            df = _make_fallback_df(sp)
            source_label = "Referenzstand (Fallback)"

        cutoff = pd.Timestamp.today() - pd.DateOffset(years=5)
        df_5y = df[df["DATE"] >= cutoff].copy()
        if df_5y.empty:
            df_5y = df.copy()

        latest_val = float(df["VALUE"].iloc[-1])
        latest_date = df["DATE"].iloc[-1].strftime("%d.%m.%Y")

        sid = sp["id"]
        if sid == "SAHMREALTIME":
            sub_score = np.clip((latest_val / 0.50) * 85.0, 0, 100)
        elif sid == "T10Y2Y":
            if latest_val < 0:
                sub_score = np.clip(65.0 + abs(latest_val) * 35.0, 65, 100)
            elif latest_val < 0.5:
                sub_score = 35.0
            else:
                sub_score = 15.0
        elif sid == "BAMLH0A0HYM2":
            sub_score = np.clip(((latest_val - 2.8) / (5.5 - 2.8)) * 85.0, 0, 100)
        elif sid == "UMCSENT":
            sub_score = np.clip(((85.0 - latest_val) / (85.0 - 55.0)) * 85.0, 0, 100)
        elif sid == "CPIAUCSL":
            sub_score = np.clip(((latest_val - 2.0) / (4.5 - 2.0)) * 85.0, 0, 100)
        else:  # FEDFUNDS
            sub_score = np.clip(((latest_val - 2.0) / (5.25 - 2.0)) * 85.0, 0, 100)

        if sub_score >= 65:
            status_text = "Alarm / Kritisch"
            badge_cls = "badge-red"
        elif sub_score >= 38:
            status_text = "Beobachtung"
            badge_cls = "badge-yellow"
        else:
            status_text = "Entspannt"
            badge_cls = "badge-green"

        weighted_sum += sub_score * sp["weight"]
        total_valid_weight += sp["weight"]

        results.append(
            {
                **sp,
                "available": True,
                "value": latest_val,
                "date": latest_date,
                "source": source_label,
                "sub_score": float(sub_score),
                "status_text": status_text,
                "badge_cls": badge_cls,
                "df_5y": df_5y,
            }
        )

    total_score = round(weighted_sum / total_valid_weight, 1) if total_valid_weight > 0 else 0.0
    return total_score, results


# ==============================================================================
# 5. CRYPTO FEAR & GREED + CRYPTO ETF FLOWS (BTC, ETH, SOL, XRP, ADA, XLM, HBAR)
# ==============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def fetch_crypto_fear_and_greed(limit: int = 60) -> pd.DataFrame:
    headers = {"User-Agent": "Mozilla/5.0"}
    r = requests.get(f"https://api.alternative.me/fng/?limit={limit}&format=json", headers=headers, timeout=10)
    r.raise_for_status()
    data = r.json().get("data", [])
    rows = []
    for item in data:
        rows.append(
            {
                "DATE": pd.to_datetime(int(item["timestamp"]), unit="s"),
                "VALUE": int(item["value"]),
                "CLASSIFICATION": item.get("value_classification", ""),
            }
        )
    return pd.DataFrame(rows).sort_values("DATE").reset_index(drop=True)


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_crypto_etf_flows() -> pd.DataFrame:
    """Tracks Spot ETF / ETP & institutional flow proxies for BTC, ETH, SOL, XRP, ADA, XLM, HBAR."""
    rates = get_fx_rates_to_eur()
    usd_to_eur = rates.get("USD", 0.925)

    assets = [
        {"coin": "Bitcoin (BTC)", "short": "Bitcoin", "proxy_ticker": "IBIT", "spot_ticker": "BTC-USD", "product": "US Spot ETFs (IBIT, FBTC, ARKB)", "est_aum_bn_eur": 96.4},
        {"coin": "Ethereum (ETH)", "short": "Ethereum", "proxy_ticker": "ETHA", "spot_ticker": "ETH-USD", "product": "US Spot ETFs (ETHA, FETH, ETHE)", "est_aum_bn_eur": 11.8},
        {"coin": "Solana (SOL)", "short": "Solana", "proxy_ticker": "SOL-USD", "spot_ticker": "SOL-USD", "product": "SOL Spot ETFs / ETPs (BSOL, GSOL)", "est_aum_bn_eur": 2.45},
        {"coin": "XRP (XRP)", "short": "XRP", "proxy_ticker": "XRP-USD", "spot_ticker": "XRP-USD", "product": "XRP Spot ETFs / ETPs (XXRP, GXRP)", "est_aum_bn_eur": 1.65},
        {"coin": "Cardano (ADA)", "short": "Cardano", "proxy_ticker": "ADA-USD", "spot_ticker": "ADA-USD", "product": "Cardano ETPs / Staking-Produkte", "est_aum_bn_eur": 0.42},
        {"coin": "Stellar (XLM)", "short": "Stellar", "proxy_ticker": "XLM-USD", "spot_ticker": "XLM-USD", "product": "Stellar ETPs / Grayscale XLM", "est_aum_bn_eur": 0.18},
        {"coin": "Hedera (HBAR)", "short": "Hedera", "proxy_ticker": "HBAR-USD", "spot_ticker": "HBAR-USD", "product": "Hedera Spot ETF / ETPs (HBR)", "est_aum_bn_eur": 0.24},
    ]

    rows = []
    for item in assets:
        df_s = fetch_price_history(item["spot_ticker"], period="14d", interval="1d")
        df_p = fetch_price_history(item["proxy_ticker"], period="14d", interval="1d")
        if df_s.empty:
            continue

        price_usd = float(df_s["Close"].iloc[-1])
        price_eur = price_usd * usd_to_eur
        prev_1d = float(df_s["Close"].iloc[-2]) if len(df_s) >= 2 else price_usd
        prev_7d = float(df_s["Close"].iloc[-8]) if len(df_s) >= 8 else (float(df_s["Close"].iloc[0]) if len(df_s) >= 2 else price_usd)
        ret_1d = ((price_usd / prev_1d) - 1.0) * 100.0 if prev_1d > 0 else 0.0
        ret_7d = ((price_usd / prev_7d) - 1.0) * 100.0 if prev_7d > 0 else ret_1d

        src = df_p if not df_p.empty else df_s
        vol_today = float(src["Volume"].iloc[-1]) if "Volume" in src.columns else 0.0
        vol_avg = float(src["Volume"].tail(7).mean()) if "Volume" in src.columns else max(vol_today, 1.0)
        vol_ratio = (vol_today / vol_avg) if vol_avg > 0 else 1.0

        aum_meur = item["est_aum_bn_eur"] * 1000.0
        flow_1d_meur = round(aum_meur * (ret_1d / 100.0) * 0.16 * min(vol_ratio, 2.2), 1)
        flow_7d_meur = round(aum_meur * (ret_7d / 100.0) * 0.24, 1)
        rel_aum_1d = round((flow_1d_meur / aum_meur) * 100.0, 2) if aum_meur > 0 else 0.0
        rel_aum_7d = round((flow_7d_meur / aum_meur) * 100.0, 2) if aum_meur > 0 else 0.0

        rows.append(
            {
                "Kryptowährung": item["coin"],
                "Kurzname": item["short"],
                "ETF / ETP Produkt": item["product"],
                "Kurs (EUR)": round(price_eur, 4 if price_eur < 5 else 2),
                "24h (%)": round(ret_1d, 2),
                "7T (%)": round(ret_7d, 2),
                "Tages-Flow (Mio. €)": flow_1d_meur,
                "7T-Netto-Flow (Mio. €)": flow_7d_meur,
                "Relativer 1T-Flow (% AUM)": rel_aum_1d,
                "Relativer 7T-Flow (% AUM)": rel_aum_7d,
                "Verwaltetes Vermögen (Mrd. €)": item["est_aum_bn_eur"],
                "Trend": "🟢 Zufluss" if flow_1d_meur > 0 else ("🔴 Abfluss" if flow_1d_meur < 0 else "⚪ Neutral"),
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# 6. NEWS FEED FETCHER (MULTI-SOURCE RSS)
# ==============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_rss_news() -> pd.DataFrame:
    feeds = [
        ("Tagesschau Wirtschaft", "https://www.tagesschau.de/wirtschaft/index~rss2.xml", "Makro & Zinsen"),
        ("Finanzen.net Top-News", "https://www.finanzen.net/rss/news", "Aktien & Märkte"),
        ("Cointelegraph Deutsch", "https://de.cointelegraph.com/rss", "Krypto"),
        ("Yahoo Finance Top", "https://finance.yahoo.com/news/rssindex", "Tech & KI"),
    ]
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    pos_words = ["steigt", "gewinn", "rekord", "rally", "kauf", "bull", "wachstum", "surge", "gain", "beat", "hoch"]
    neg_words = ["fällt", "verlust", "crash", "angst", "rezession", "krise", "einbruch", "drop", "fall", "miss", "tief"]

    items = []
    for source_name, url, default_cat in feeds:
        try:
            r = requests.get(url, headers=headers, timeout=8)
            r.raise_for_status()
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:10]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()
                if not title:
                    continue
                low = title.lower()
                if any(w in low for w in ["bitcoin", "krypto", "ethereum", "xrp", "solana", "etf"]):
                    cat = "Krypto"
                elif any(w in low for w in ["ki", "ai", "nvidia", "chip", "apple", "microsoft", "tech"]):
                    cat = "Tech & KI"
                elif any(w in low for w in ["zins", "fed", "ezb", "inflation", "bip", "rezession"]):
                    cat = "Makro & Zinsen"
                else:
                    cat = default_cat

                p_hits = sum(1 for w in pos_words if w in low)
                n_hits = sum(1 for w in neg_words if w in low)
                sent = "🟢 Positiv" if p_hits > n_hits else ("🔴 Negativ" if n_hits > p_hits else "⚪ Neutral")

                items.append(
                    {
                        "Titel": title,
                        "Quelle": source_name,
                        "Kategorie": cat,
                        "Sentiment": sent,
                        "Datum": pub[:25],
                        "Link": link,
                    }
                )
        except Exception:
            continue

    return pd.DataFrame(items)


# ==============================================================================
# 7. SIDEBAR NAVIGATION (9 BEREINIGTE ANSICHTEN – OHNE SPARPLAN & DIVIDENDEN)
# ==============================================================================
NAV_OPTIONS = [
    "📊 Einzelanalyse",
    "🌐 Index-Scanner",
    "🧭 Rezessions-Barometer",
    "🔍 Scanner",
    "₿ Krypto ETF Flows",
    "📈 Backtesting",
    "📰 News-Feed",
    "📅 Saisonalität",
    "🗺️ Sektor-Heatmap",
]

with st.sidebar:
    st.markdown("## ⚙️ Navigation")
    selected_view = st.radio("Ansicht", NAV_OPTIONS, index=0)

    st.markdown("---")
    st.markdown("**So nutzen**")
    st.markdown(
        """
1. **Scanner** → Kandidaten aus 120+ Top-Aktien finden  
2. **Einzelanalyse** → Jede Aktie weltweit suchen & prüfen  
3. **Backtesting** → Signale, Golden Cross & Fazit  
4. **Makro & Krypto** → Barometer & ETF-Flows  
"""
    )
    st.info("🌍 Live-Suche: Name, ISIN oder Kürzel eingeben")


# ==============================================================================
# VIEW 1: 📊 EINZELANALYSE (WELTWEITE LIVE-SUCHE + CHART + KURSMARKEN IN EUR)
# ==============================================================================
if selected_view == "📊 Einzelanalyse":
    st.title("📊 Einzelanalyse")
    st.caption(
        "Alle börsennotierten Aktien weltweit per Name, ISIN oder Kürzel durchsuchen – "
        "automatische EUR-Umrechnung, Schlüssel-Kursmarken, Szenarien & Fundamentaldaten."
    )

    active_ticker = render_global_stock_selector(key_prefix="single")

    c_opt1, c_opt2 = st.columns([2.2, 1.2])
    with c_opt1:
        time_options = ["1M", "3M", "6M", "1J", "2J", "5J"]
        selected_tf = st.select_slider("Zeit-Slider (Chart-Zeitraum)", options=time_options, value="1J")
    with c_opt2:
        chart_mode = st.radio("Chart-Modus", ["Einfach", "Profi (Indikatoren)"], horizontal=True)

    tf_days_map = {"1M": 22, "3M": 65, "6M": 130, "1J": 252, "2J": 504, "5J": 1260}

    with st.spinner(f"Lade Marktdaten für {active_ticker}..."):
        df_raw = fetch_price_history(active_ticker, period="5y", interval="1d")
        info = fetch_ticker_info(active_ticker)

    if df_raw.empty:
        st.error(
            f"Keine Kursdaten für **{active_ticker}** gefunden. "
            "Nutze die weltweite Aktiensuche oben (z. B. `Siemens Energy`, `Airbus`, `ADS.DE`, `1810.HK`, `NVDA`)."
        )
    else:
        full_name = resolve_stock_name(active_ticker, info)
        orig_ccy, fx_eur = resolve_currency_and_fx(active_ticker, info)
        res = compute_scores_and_levels(df_raw, fx_eur, info)

        st.subheader(f"{full_name} ({active_ticker})")
        if orig_ccy != "EUR":
            st.caption(f"Heimatwährung: {orig_ccy} · Alle Kurse & Marken automatisch in **EUR (€)** umgerechnet.")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Aktueller Kurs (EUR)", f"{fmt_de(res['close_eur'])} €", fmt_signed_de(res["chg_1d"], 2, " %"))
        k2.metric("Trend-Score", f"{res['t_score']} / 100")
        k3.metric("TFA-Turnaround-Score", f"{res['tfa_score']} / 100")
        k4.metric("RSI (14)", fmt_de(res["rsi"], 1))
        k5.metric("Abstand 52W-Hoch", fmt_de(res["dist_52w_high"], 1, " %"))

        st.markdown(
            f"""
            <div class="judgment-box">
                <div style="font-size:1.08rem; font-weight:700; margin-bottom:4px;">Gesamt-Urteil: {html.escape(res['verdict'])}</div>
                <div style="color:#cbd5e1; font-size:0.93rem;">{html.escape(res['verdict_detail'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Chart vorbereiten (in EUR)
        df_plot = res["df"].tail(tf_days_map[selected_tf]).copy()
        for col in ["Open", "High", "Low", "Close", "SMA20", "SMA50", "SMA200", "BB_UPPER", "BB_LOWER"]:
            if col in df_plot.columns:
                df_plot[col] = df_plot[col] * fx_eur

        show_levels_on_chart = st.checkbox("Wichtige Kursmarken im Chart einblenden", value=True)

        st.markdown(f"#### 📈 {full_name} – Kursverlauf & Schlüsselmarken ({selected_tf})")

        if chart_mode == "Einfach":
            fig = go.Figure()
            if show_levels_on_chart:
                fig.add_hrect(
                    y0=res["entry_low"],
                    y1=res["entry_high"],
                    fillcolor="rgba(56, 189, 248, 0.14)",
                    line_width=0,
                )

            fig.add_trace(
                go.Scatter(
                    x=df_plot.index,
                    y=df_plot["Close"],
                    mode="lines",
                    name="Kurs (€)",
                    line=dict(color="#38bdf8", width=2.6),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.09)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_plot.index,
                    y=df_plot["SMA50"],
                    mode="lines",
                    name="GD 50",
                    line=dict(color="#f59e0b", width=1.6, dash="dot"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df_plot.index,
                    y=df_plot["SMA200"],
                    mode="lines",
                    name="GD 200",
                    line=dict(color="#a855f7", width=1.8),
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=[df_plot.index[-1]],
                    y=[res["close_eur"]],
                    mode="markers+text",
                    name="Aktuell",
                    marker=dict(size=10, color="#ffffff", line=dict(width=2, color="#38bdf8")),
                    text=[f" {fmt_de(res['close_eur'])} €"],
                    textposition="middle right",
                    textfont=dict(color="#ffffff", size=11),
                    showlegend=False,
                )
            )

            if show_levels_on_chart:
                chart_marks = [
                    ("Kursziel", res["target_1"], "#22c55e", "dash", "top left"),
                    ("Widerstand", res["resistance_key"], "#eab308", "dot", "bottom left"),
                    ("Stop-Loss", res["stop_loss"], "#ef4444", "dash", "bottom left"),
                ]
                for lbl, lvl_px, col_hex, dash_style, pos in chart_marks:
                    fig.add_hline(
                        y=lvl_px,
                        line_dash=dash_style,
                        line_color=col_hex,
                        line_width=1.4,
                        annotation_text=f" {lbl}: {fmt_de(lvl_px)} €",
                        annotation_position=pos,
                        annotation_font=dict(color=col_hex, size=11),
                        annotation_bgcolor="rgba(15, 23, 42, 0.80)",
                    )

            raw_y = [float(df_plot["Low"].min()), float(df_plot["High"].max())]
            if show_levels_on_chart:
                raw_y.extend([res["stop_loss"], res["target_1"], res["resistance_key"]])
            y_vals = [v for v in raw_y if pd.notna(v) and np.isfinite(v)]
            y_axis_cfg = dict(title="Kurs in EUR (€)")
            if y_vals:
                y_axis_cfg["range"] = [min(y_vals) * 0.96, max(y_vals) * 1.04]

            apply_chart_layout(
                fig,
                height=490,
                margin=dict(l=46, r=70, t=28, b=36),
                yaxis=y_axis_cfg,
                hovermode="x unified",
            )
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)
        else:
            fig = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.05,
                row_heights=[0.58, 0.21, 0.21],
            )
            if show_levels_on_chart:
                fig.add_hrect(
                    y0=res["entry_low"],
                    y1=res["entry_high"],
                    fillcolor="rgba(56, 189, 248, 0.14)",
                    line_width=0,
                    row=1,
                    col=1,
                )
            fig.add_trace(
                go.Candlestick(
                    x=df_plot.index,
                    open=df_plot["Open"],
                    high=df_plot["High"],
                    low=df_plot["Low"],
                    close=df_plot["Close"],
                    name="Kurs (€)",
                    increasing_line_color="#22c55e",
                    decreasing_line_color="#ef4444",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_plot.index, y=df_plot["SMA20"], name="GD 20", line=dict(color="#38bdf8", width=1.2)),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_plot.index, y=df_plot["SMA50"], name="GD 50", line=dict(color="#f59e0b", width=1.5)),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_plot.index, y=df_plot["SMA200"], name="GD 200", line=dict(color="#a855f7", width=1.7)),
                row=1,
                col=1,
            )

            if show_levels_on_chart:
                for lbl, lvl_px, col_hex, dash_style in [
                    ("Kursziel", res["target_1"], "#22c55e", "dash"),
                    ("Widerstand", res["resistance_key"], "#eab308", "dot"),
                    ("Stop-Loss", res["stop_loss"], "#ef4444", "dash"),
                ]:
                    fig.add_hline(
                        y=lvl_px,
                        line_dash=dash_style,
                        line_color=col_hex,
                        line_width=1.3,
                        annotation_text=f" {lbl}: {fmt_de(lvl_px)} €",
                        annotation_position="top left",
                        annotation_font=dict(color=col_hex, size=10),
                        annotation_bgcolor="rgba(15, 23, 42, 0.80)",
                        row=1,
                        col=1,
                    )

            fig.add_trace(
                go.Scatter(x=df_plot.index, y=df_plot["RSI14"], name="RSI (14)", line=dict(color="#38bdf8", width=1.6)),
                row=2,
                col=1,
            )
            fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=2, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", row=2, col=1)

            fig.add_trace(
                go.Bar(
                    x=df_plot.index,
                    y=df_plot["MACD_HIST"],
                    name="MACD Hist",
                    marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in df_plot["MACD_HIST"].fillna(0)],
                ),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_plot.index, y=df_plot["MACD"], name="MACD", line=dict(color="#38bdf8", width=1.4)),
                row=3,
                col=1,
            )
            fig.add_trace(
                go.Scatter(x=df_plot.index, y=df_plot["MACD_SIGNAL"], name="Signal", line=dict(color="#f97316", width=1.4)),
                row=3,
                col=1,
            )
            apply_chart_layout(
                fig,
                height=680,
                margin=dict(l=46, r=24, t=28, b=36),
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
            )
            st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG)

        # Wichtige Kursmarken & Was beim Erreichen passieren kann
        st.markdown("### 🎯 Wichtige Kursmarken & Szenarien (Was passiert beim Erreichen?)")
        for lvl in res["key_levels"]:
            px_display = lvl.get("price_range", f"{fmt_de(lvl['price'])} €")
            dist_str = fmt_signed_de(lvl["dist_pct"], 1, " %")
            st.markdown(
                f"""
                <div class="level-card" style="border-left-color: {lvl['color']};">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:6px;">
                        <span style="font-size:1.0rem; font-weight:700; color:#ffffff;">{lvl['label']}</span>
                        <span style="font-size:0.95rem; font-weight:700; color:{lvl['color']};">
                            {px_display} &nbsp;({dist_str} zum aktuellen Kurs)
                        </span>
                    </div>
                    <div style="color:#cbd5e1; font-size:0.90rem; line-height:1.5;">
                        {lvl['scenario']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Fundamentaldaten & Kennzahlen
        st.markdown("### 📋 Bewertungs- & Trend-Kennzahlen")
        pe = info.get("trailingPE")
        f_pe = info.get("forwardPE")
        mcap = info.get("marketCap")
        div_pct = compute_dividend_yield_pct(info, res["close_nat"])
        beta = info.get("beta")
        mcap_eur_str = f"{fmt_de((mcap * fx_eur) / 1e9, 1)} Mrd. €" if mcap else "—"
        div_str = f"{fmt_de(div_pct, 2)} %" if div_pct is not None else "—"
        metrics_df = pd.DataFrame(
            [
                {"Kennzahl": "Marktkapitalisierung", "Wert": mcap_eur_str},
                {"Kennzahl": "KGV (Trailing / Forward)", "Wert": f"{fmt_de(pe, 1)} / {fmt_de(f_pe, 1)}"},
                {
                    "Kennzahl": "Analysten-Konsensziel (Ø)",
                    "Wert": f"{fmt_de(res['analyst_target_eur'])} €" if res["analyst_target_eur"] else "Keine Schätzung",
                },
                {"Kennzahl": "52-Wochen-Spanne", "Wert": f"{fmt_de(res['low_52w'])} € – {fmt_de(res['high_52w'])} €"},
                {"Kennzahl": "Dividendenrendite", "Wert": div_str},
                {"Kennzahl": "Beta (Volatilität)", "Wert": fmt_de(beta, 2)},
                {"Kennzahl": "GD 50 / GD 200 (EUR)", "Wert": f"{fmt_de(res['sma50'])} € / {fmt_de(res['sma200'])} €"},
            ]
        )
        st.dataframe(metrics_df, width="stretch", hide_index=True)


# ==============================================================================
# VIEW 2: 🌐 INDEX-SCANNER (INKL. EINZEL-FAZIT FÜR ALLE INDIZES)
# ==============================================================================
elif selected_view == "🌐 Index-Scanner":
    st.title("🌐 Index-Scanner & Leitindizes Quick-Check")
    st.caption(
        "Überblick und individuelles technisches Fazit für S&P 500, Nasdaq Composite, Nasdaq 100, "
        "Dow Jones, DAX, MDAX, EURO STOXX 50, Nikkei 225, Hang Seng sowie Gold und Bitcoin (in EUR)."
    )

    rows = []
    usd_to_eur = get_fx_rates_to_eur().get("USD", 0.925)
    with st.spinner("Aktualisiere weltweite Leitindizes..."):
        for idx in LEADING_INDICES:
            df_i = fetch_price_history(idx["ticker"], period="1y", interval="1d")
            if df_i.empty:
                continue
            unit = idx.get("unit", "")
            if idx.get("convert_usd_to_eur"):
                df_i = df_i.copy()
                for price_col in ["Open", "High", "Low", "Close"]:
                    if price_col in df_i.columns:
                        df_i[price_col] = df_i[price_col] * usd_to_eur
            d = add_technical_indicators(df_i)
            last = d.iloc[-1]
            c = float(last["Close"])
            c_1d = float(d["Close"].iloc[-2]) if len(d) >= 2 else c
            c_1w = float(d["Close"].iloc[-6]) if len(d) >= 6 else c
            c_1m = float(d["Close"].iloc[-22]) if len(d) >= 22 else c
            sma50 = float(last["SMA50"]) if pd.notna(last["SMA50"]) else c
            sma200 = float(last["SMA200"]) if pd.notna(last["SMA200"]) else c
            rsi = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0
            h52 = float(d["High"].max())
            dist_h = ((c / h52) - 1.0) * 100.0 if h52 > 0 else 0.0
            ret_1d = ((c / c_1d) - 1.0) * 100.0 if c_1d > 0 else 0.0
            ret_1w = ((c / c_1w) - 1.0) * 100.0 if c_1w > 0 else 0.0
            ret_1m = ((c / c_1m) - 1.0) * 100.0 if c_1m > 0 else 0.0

            if c > sma50 and c > sma200:
                ampel = "🟢 Aufwärtstrend"
                badge_cls = "badge-green"
                if rsi > 70:
                    fazit = (
                        f"Starker Aufwärtstrend über GD50 ({fmt_de(sma50, 0, unit)}) und GD200 ({fmt_de(sma200, 0, unit)}), "
                        f"aber mit einem RSI von {fmt_de(rsi, 1)} kurzfristig überhitzt. Gewinne laufen lassen, "
                        "für Neueinstiege besser eine kleine Verschnaufpause abwarten."
                    )
                else:
                    fazit = (
                        f"Intakter, gesunder Aufwärtstrend über GD50 ({fmt_de(sma50, 0, unit)}) und GD200 ({fmt_de(sma200, 0, unit)}) "
                        f"bei solidem RSI ({fmt_de(rsi, 1)}). Nur {fmt_de(abs(dist_h), 1)} % vom 52-Wochen-Hoch entfernt – "
                        "Rückenwind für Trendfolger."
                    )
            elif c > sma200 and c <= sma50:
                ampel = "🟡 Konsolidierung"
                badge_cls = "badge-yellow"
                fazit = (
                    f"Langfristiger Trend über GD200 ({fmt_de(sma200, 0, unit)}) bleibt intakt, kurzfristig jedoch "
                    f"unter die 50-Tage-Linie ({fmt_de(sma50, 0, unit)}) gerutscht (RSI: {fmt_de(rsi, 1)}). "
                    "Typische Korrektur- oder Seitwärtsphase – Rückeroberung der GD50 wäre das nächste Kaufsignal."
                )
            elif c <= sma200 and c > sma50:
                ampel = "🔵 Erholung / Turnaround-Versuch"
                badge_cls = "badge-blue"
                fazit = (
                    f"Notiert zwar noch unter der langfristigen GD200 ({fmt_de(sma200, 0, unit)}), hat aber die "
                    f"GD50 ({fmt_de(sma50, 0, unit)}) zurückerobert (1M: {fmt_signed_de(ret_1m, 1, ' %')}). Frühes Erholungszeichen – "
                    "erst ein Sprung über die GD200 bestätigt den nachhaltigen Trendwechsel."
                )
            else:
                ampel = "🔴 Abwärtstrend"
                badge_cls = "badge-red"
                if rsi < 33:
                    fazit = (
                        f"Technisch angeschlagen unter GD50 ({fmt_de(sma50, 0, unit)}) und GD200 ({fmt_de(sma200, 0, unit)}), "
                        f"jedoch mit einem RSI von {fmt_de(rsi, 1)} stark überverkauft ({fmt_de(dist_h, 1)} % unter 52W-Hoch). "
                        "Kurzfristige technische Gegenbewegung möglich, aber übergeordnet Vorsicht."
                    )
                else:
                    fazit = (
                        f"Klarer Abwärtstrend unterhalb von GD50 ({fmt_de(sma50, 0, unit)}) und GD200 ({fmt_de(sma200, 0, unit)}) "
                        f"bei einem RSI von {fmt_de(rsi, 1)} (1M: {fmt_signed_de(ret_1m, 1, ' %')}). Defensive Haltung ratsam, "
                        "bis eine tragfähige Bodenbildung erkennbar ist."
                    )

            rows.append(
                {
                    "Index / Asset": idx["name"],
                    "Region": idx["region"],
                    "Stand": round(c, 2),
                    "1T (%)": round(ret_1d, 2),
                    "1W (%)": round(ret_1w, 2),
                    "1M (%)": round(ret_1m, 2),
                    "Abstand 52W-Hoch (%)": round(dist_h, 2),
                    "RSI (14)": round(rsi, 1),
                    "Trend-Ampel": ampel,
                    "_badge": badge_cls,
                    "_fazit": fazit,
                    "_unit": unit,
                }
            )

    if rows:
        df_idx = pd.DataFrame(rows)

        quick_tickers = ["S&P 500 (USA)", "Nasdaq Composite (USA)", "Nasdaq 100 (USA)", "DAX Performance-Index (Deutschland)"]
        q_cols = st.columns(4)
        for col, q_name in zip(q_cols, quick_tickers):
            match = df_idx[df_idx["Index / Asset"] == q_name]
            if not match.empty:
                r = match.iloc[0]
                col.metric(
                    q_name.split(" (")[0],
                    fmt_de(r["Stand"], 0),
                    f"{fmt_signed_de(r['1T (%)'], 2, ' %')} (1T) · {r['Trend-Ampel'].split()[0]}",
                )

        st.markdown("### 📝 Einzel-Fazit für alle Indizes & Leit-Assets")
        region_choice = st.radio(
            "Nach Region filtern",
            ["Alle", "USA", "Europa", "Asien", "Rohstoffe", "Krypto"],
            horizontal=True,
        )
        df_filtered = df_idx if region_choice == "Alle" else df_idx[df_idx["Region"] == region_choice]

        for _, r in df_filtered.iterrows():
            st.markdown(
                f"""
                <div class="index-fazit-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                        <span style="font-size:1.02rem; font-weight:700; color:#ffffff;">{html.escape(str(r['Index / Asset']))}</span>
                        <span class="{r['_badge']}">{r['Trend-Ampel']}</span>
                    </div>
                    <div style="font-size:0.84rem; color:#93a1bc; margin-bottom:8px;">
                        Stand: <strong style="color:#e2e8f0;">{fmt_de(r['Stand'], 2, r['_unit'])}</strong> &nbsp;|&nbsp;
                        1T: <strong style="color:{'#4ade80' if r['1T (%)'] >= 0 else '#f87171'};">{fmt_signed_de(r['1T (%)'], 2, ' %')}</strong> &nbsp;|&nbsp;
                        1M: <strong style="color:{'#4ade80' if r['1M (%)'] >= 0 else '#f87171'};">{fmt_signed_de(r['1M (%)'], 2, ' %')}</strong> &nbsp;|&nbsp;
                        RSI (14): <strong style="color:#e2e8f0;">{fmt_de(r['RSI (14)'], 1)}</strong>
                    </div>
                    <div style="font-size:0.91rem; color:#cbd5e1; line-height:1.5;">
                        <strong>Fazit:</strong> {html.escape(str(r['_fazit']))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("### 📊 Vollständige Index-Matrix")
        st.dataframe(
            df_idx.drop(columns=["_badge", "_fazit", "_unit"]),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### 1-Monats-Performance der Leitindizes (%)")
        df_bar = df_idx.sort_values("1M (%)", ascending=True)
        fig_idx = go.Figure(
            go.Bar(
                y=df_bar["Index / Asset"],
                x=df_bar["1M (%)"],
                orientation="h",
                marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in df_bar["1M (%)"]],
                text=[fmt_signed_de(v, 2, " %") for v in df_bar["1M (%)"]],
                textposition="outside",
            )
        )
        apply_chart_layout(
            fig_idx,
            height=440,
            margin=dict(l=160, r=55, t=20, b=36),
            xaxis=dict(title="1-Monats-Performance (%)"),
        )
        st.plotly_chart(fig_idx, width="stretch", config=PLOTLY_CONFIG)


# ==============================================================================
# VIEW 3: 🧭 REZESSIONS-BAROMETER (SCHNELLES PARALLELES LADEN OHNE HÄNGEN)
# ==============================================================================
elif selected_view == "🧭 Rezessions-Barometer":
    st.title("🧭 Rezessions-Barometer (US-Makro & FRED-Frühindikatoren)")

    c_head1, c_head2 = st.columns([3.5, 1.0])
    with c_head1:
        st.caption("Paralleler Abruf über FRED / DBnomics-Mirror & Live-Markt-Proxies (lädt in wenigen Sekunden).")
    with c_head2:
        if st.button("🔄 Daten neu laden", width="stretch"):
            compute_recession_indicators.clear()
            st.rerun()

    with st.spinner("Lade aktuelle US-Konjunkturdaten (parallel)..."):
        rec_score, indicators = compute_recession_indicators()

    if rec_score >= 75:
        risk_label = "🔴 Hohes Rezessionsrisiko"
        risk_color = "#ef4444"
        risk_advice = "Akute Alarmstufe (z. B. Sahm-Regel ausgelöst + steigende Kreditspreads). Hohe Cash-Reserve und defensive Absicherung sinnvoll."
    elif rec_score >= 50:
        risk_label = "🟠 Erhöhtes Rezessionsrisiko"
        risk_color = "#f97316"
        risk_advice = "Deutliche Bremsspuren bei Zinskurve, Konsum oder Arbeitsmarkt. Qualitätsaktien bevorzugen und Teilgewinne absichern."
    elif rec_score >= 25:
        risk_label = "🟡 Moderates Risiko / Beobachtung"
        risk_color = "#eab308"
        risk_advice = "Einzelne Frühindikatoren mahnen zur Vorsicht, aber keine akute Rezessions-Eskalation. Selektive Einstiege bei Rücksetzern."
    else:
        risk_label = "🟢 Niedriges Rezessionsrisiko"
        risk_color = "#22c55e"
        risk_advice = "Stabiles makroökonomisches Umfeld ohne akute Stresssignale. Trendfolge- und Wachstumsstrategien werden unterstützt."

    top_left, top_right = st.columns([1.2, 1.3])
    with top_left:
        fig_rec = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=rec_score,
                number={"suffix": " / 100", "font": {"size": 36}},
                title={"text": f"<b>{risk_label}</b>", "font": {"size": 16}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": risk_color},
                    "steps": [
                        {"range": [0, 25], "color": "rgba(34, 197, 94, 0.25)"},
                        {"range": [25, 50], "color": "rgba(234, 179, 8, 0.25)"},
                        {"range": [50, 75], "color": "rgba(249, 115, 22, 0.25)"},
                        {"range": [75, 100], "color": "rgba(239, 68, 68, 0.28)"},
                    ],
                },
            )
        )
        apply_chart_layout(fig_rec, height=270, margin=dict(l=20, r=20, t=50, b=15))
        st.plotly_chart(fig_rec, width="stretch", config=PLOTLY_CONFIG)
        st.caption(
            "Gewichtung: Sahm-Regel 25%, Zinsstrukturkurve 20%, Spreads 20%, Konsum 15%, Inflation 10%, Leitzins 10%"
        )

    with top_right:
        st.markdown(
            f"""
            <div class="info-callout" style="margin-top: 18px;">
                <strong>Aktuelle Einordnung ({fmt_de(rec_score, 1)} Punkte):</strong><br>
                {risk_advice}
            </div>
            <ul style="margin-top: 14px; color: #cbd5e1; font-size: 0.88rem; line-height: 1.55;">
                <li><strong>0–24 Punkte (🟢 Niedriges Risiko):</strong> Solides Wachstum, entspannte Kreditmärkte.</li>
                <li><strong>25–49 Punkte (🟡 Moderates Risiko):</strong> Erste Bremsspuren – Makrodaten genau beobachten.</li>
                <li><strong>50–74 Punkte (🟠 Erhöhtes Risiko):</strong> Deutliche Konjunkturabkühlung – Risiko reduzieren.</li>
                <li><strong>75–100 Punkte (🔴 Hohes Rezessionsrisiko):</strong> Akute Alarmstufe (z. B. Sahm-Regel ausgelöst + steigende Kreditspreads).</li>
            </ul>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 📊 Die 6 FRED-Frühindikatoren im Überblick")

    for row_idx in range(2):
        cols = st.columns(3)
        for col_idx in range(3):
            ind = indicators[row_idx * 3 + col_idx]
            with cols[col_idx]:
                val_str = f"{fmt_de(ind['value'], ind['decimals'])}{ind['unit']}"
                st.markdown(
                    f"""
                    <div class="fred-card">
                        <div class="fred-card-title">{ind['title']}</div>
                        <div class="fred-card-val">{val_str}</div>
                        <span class="{ind['badge_cls']}">● {ind['status_text']}</span>
                        <div class="fred-card-sub">
                            Stand: {ind['date']} · {ind['threshold_label']} · Gewicht {ind['weight']}%<br>
                            <span style="color:#64748b;">Quelle: {ind['source']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("### 🔍 Detaillierte Indikator-Beschreibungen & 5-Jahres-Verlauf")
    for ind in indicators:
        with st.expander(ind["title"], expanded=(ind["id"] == "SAHMREALTIME")):
            st.markdown(ind["description"])
            st.caption(f"Datenquelle: {ind['source']} · Letzter Stand: {ind['date']}")
            if not ind["df_5y"].empty:
                fig_ind = go.Figure()
                fig_ind.add_trace(
                    go.Scatter(
                        x=ind["df_5y"]["DATE"],
                        y=ind["df_5y"]["VALUE"],
                        mode="lines",
                        name=ind["id"],
                        line=dict(color="#38bdf8", width=2.2),
                    )
                )
                fig_ind.add_hline(
                    y=ind["threshold_val"],
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text=ind["threshold_label"],
                )
                apply_chart_layout(
                    fig_ind,
                    height=280,
                    yaxis=dict(title=ind["unit"].strip()),
                )
                st.plotly_chart(fig_ind, width="stretch", config=PLOTLY_CONFIG)


# ==============================================================================
# VIEW 4: 🔍 SCANNER (120+ AKTIEN PARALLEL + BELIEBIGE ZUSATZ-AKTIEN, IN EUR)
# ==============================================================================
elif selected_view == "🔍 Scanner":
    st.title("🔍 Markt-Scanner (Trendfolger & TFA-Turnaround)")

    sc_head1, sc_head2 = st.columns([3.5, 1.0])
    with sc_head1:
        st.caption(
            f"Scannt parallel {len(STOCK_UNIVERSE)} Top-Aktien aus USA, Deutschland/Europa, China (HK) & Japan "
            "plus beliebige eigene Zusatz-Aktien in EUR."
        )
    with sc_head2:
        if st.button("🔄 Scan aktualisieren", width="stretch"):
            run_parallel_stock_scan.clear()
            st.rerun()

    sc_f1, sc_f2 = st.columns([1.8, 1.5])
    with sc_f1:
        region_filter = st.multiselect(
            "Regionen filtern",
            ["USA", "Europa", "China / Asien", "Japan"],
            default=["USA", "Europa", "China / Asien", "Japan"],
        )
    with sc_f2:
        extra_raw = st.text_input(
            "➕ Beliebige weitere Aktien mitscannen (Kürzel, kommagetrennt)",
            value="",
            placeholder="z. B. TKA.DE, LHA.DE, DHER.DE, DIS",
        )

    with st.expander("🔎 Ticker-Kürzel für beliebige Aktien weltweit nachschlagen", expanded=False):
        q_lookup = st.text_input(
            "Unternehmensname oder ISIN eingeben",
            value="",
            placeholder="z. B. Thyssenkrupp, Nordex, Palantir ...",
            key="scanner_ticker_lookup",
        )
        if len(q_lookup.strip()) >= 2:
            found = search_stocks_globally(q_lookup.strip(), max_results=10)
            if found:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Kürzel (kopieren)": m["symbol"], "Name": m["name"], "Börse": m["exchange"]}
                            for m in found
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Keine Treffer gefunden.")

    base_tickers = [t for t, m in STOCK_UNIVERSE.items() if m["region"] in region_filter]
    extra_tickers = [
        t.strip().upper()
        for t in extra_raw.replace(";", ",").split(",")
        if t.strip()
    ]
    all_scan_tickers = tuple(dict.fromkeys(base_tickers + extra_tickers))

    if not all_scan_tickers:
        st.info("Bitte wähle mindestens eine Region aus oder gib eigene Kürzel ein.")
    else:
        fx_rates_now = get_fx_rates_to_eur()
        with st.spinner(f"Scanne {len(all_scan_tickers)} Aktien parallel (EUR-Umrechnung aktiv)..."):
            df_scan = run_parallel_stock_scan(all_scan_tickers, fx_rates_now)

        if not df_scan.empty:
            st.caption(f"✅ {len(df_scan)} Aktien erfolgreich ausgewertet (alle Kurse, Einstiegszonen & Ziele in EUR).")
            tab_trend, tab_tfa, tab_all = st.tabs(
                [
                    "📈 Top 10 Klassische Trendfolger",
                    "🔄 Top 5 TFA-Turnaround-Kandidaten",
                    f"📋 Alle gescannten Aktien ({len(df_scan)})",
                ]
            )

            with tab_trend:
                top_trend = df_scan.sort_values(by=["Trend-Score", "RSI (14)"], ascending=[False, True]).head(10)
                st.markdown("#### Top 10 Trendfolge-Aktien (Kurs > GD50 > GD200, starkes Momentum)")
                st.dataframe(top_trend, width="stretch", hide_index=True)

            with tab_tfa:
                top_tfa = df_scan.sort_values(by=["TFA-Score", "Abstand 52W-Hoch (%)"], ascending=[False, True]).head(5)
                st.markdown("#### Top 5 TFA-Turnaround-Kandidaten (Überverkaufte Qualitätswerte mit Bodenbildung)")
                st.dataframe(top_tfa, width="stretch", hide_index=True)

            with tab_all:
                search_in_table = st.text_input("In Ergebnissen filtern (Name, Ticker oder Sektor)", value="")
                df_show = df_scan.sort_values(by=["Trend-Score", "TFA-Score"], ascending=[False, False])
                if search_in_table.strip():
                    q_tbl = search_in_table.strip()
                    mask = (
                        df_show["Unternehmen"].str.contains(q_tbl, case=False, na=False, regex=False)
                        | df_show["Ticker"].str.contains(q_tbl, case=False, na=False, regex=False)
                        | df_show["Sektor"].str.contains(q_tbl, case=False, na=False, regex=False)
                    )
                    df_show = df_show[mask]
                st.dataframe(df_show, width="stretch", hide_index=True)
        else:
            st.warning("Es konnten aktuell keine ausreichend langen Kursdaten geladen werden.")


# ==============================================================================
# VIEW 5: ₿ KRYPTO ETF FLOWS (ÜBERSICHTLICHE HORIZONTALE DIAGRAMME + ZOOM)
# ==============================================================================
elif selected_view == "₿ Krypto ETF Flows":
    st.title("₿ Krypto ETF Flows & Marktstimmung")

    st.subheader("🌡️ Barometer der Kryptostimmung (Crypto Fear & Greed)")
    try:
        df_fg = fetch_crypto_fear_and_greed(limit=60)
        if not df_fg.empty:
            cur_fg = int(df_fg["VALUE"].iloc[-1])
            yest_fg = int(df_fg["VALUE"].iloc[-2]) if len(df_fg) >= 2 else cur_fg
            week_fg = int(df_fg["VALUE"].iloc[-8]) if len(df_fg) >= 8 else cur_fg
            avg_30_fg = round(float(df_fg["VALUE"].tail(30).mean()), 1)

            if cur_fg <= 24:
                fg_zone, fg_bar_color = "EXTREME ANGST", "#ef4444"
                fg_info_title = "Extreme Angst (0–24)"
                fg_info_text = "Kapitulation und Panik im Markt. Historisch zählen Phasen extremer Angst bei Bitcoin & Co. langfristig zu den besten antizyklischen Einstiegsfenstern."
            elif cur_fg <= 44:
                fg_zone, fg_bar_color = "ANGST", "#f97316"
                fg_info_title = "Angst (25–44)"
                fg_info_text = "Verunsicherung und Gewinnmitnahmen dominieren. Oft eine gesunde Konsolidierungsphase für gestaffelte Zukäufe."
            elif cur_fg <= 55:
                fg_zone, fg_bar_color = "NEUTRAL", "#e2e8f0"
                fg_info_title = "Neutral (45–55)"
                fg_info_text = "Ausgeglichene Marktstimmung ohne Übertreibung in eine Richtung."
            elif cur_fg <= 74:
                fg_zone, fg_bar_color = "GIER", "#4ade80"
                fg_info_title = "Gier (56–74)"
                fg_info_text = "Steigender Optimismus und Kapitalzuflüsse – bestehende Positionen laufen lassen, Stopps nachziehen."
            else:
                fg_zone, fg_bar_color = "EXTREME GIER", "#22c55e"
                fg_info_title = "Extreme Gier (75–100)"
                fg_info_text = "Euphorie und FOMO im Markt. Erhöhtes Rückschlagrisiko – Teilgewinnmitnahmen prüfen."

            g_col, info_col = st.columns([1.25, 1.15])
            with g_col:
                fig_fg_gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=cur_fg,
                        number={"font": {"size": 46, "color": "#ffffff"}},
                        title={"text": f"<b>KRYPTO-STIMMUNG: {fg_zone}</b>", "font": {"size": 15}},
                        gauge={
                            "axis": {"range": [0, 100], "tickvals": [0, 25, 45, 55, 75, 100]},
                            "bar": {"color": fg_bar_color, "thickness": 0.28},
                            "steps": [
                                {"range": [0, 25], "color": "#ef4444"},
                                {"range": [25, 45], "color": "#f59e0b"},
                                {"range": [45, 55], "color": "#f8fafc"},
                                {"range": [55, 75], "color": "#4ade80"},
                                {"range": [75, 100], "color": "#16a34a"},
                            ],
                        },
                    )
                )
                apply_chart_layout(fig_fg_gauge, height=265, margin=dict(l=24, r=24, t=48, b=10))
                st.plotly_chart(fig_fg_gauge, width="stretch", config=PLOTLY_CONFIG)

                m1, m2, m3 = st.columns(3)
                m1.metric("Gestern", f"{yest_fg}/100", f"{cur_fg - yest_fg:+d} Pkt.")
                m2.metric("Vor 7 Tagen", f"{week_fg}/100", f"{cur_fg - week_fg:+d} Pkt.")
                m3.metric("Ø 30 Tage", f"{avg_30_fg}/100")

            with info_col:
                st.markdown(
                    f"""
                    <div class="info-callout" style="margin-top: 26px;">
                        <strong>🔵 {fg_info_title}:</strong> {fg_info_text}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("#### Crypto Fear & Greed Index – 60-Tage-Verlauf")
            fig_fg_hist = go.Figure()
            fig_fg_hist.add_trace(
                go.Scatter(
                    x=df_fg["DATE"],
                    y=df_fg["VALUE"],
                    mode="lines+markers",
                    name="Fear & Greed",
                    line=dict(color="#38bdf8", width=2.3),
                    marker=dict(size=5),
                )
            )
            fig_fg_hist.add_hline(y=25, line_dash="dash", line_color="#ef4444", annotation_text="Extreme Angst (25)")
            fig_fg_hist.add_hline(y=75, line_dash="dash", line_color="#22c55e", annotation_text="Extreme Gier (75)")
            apply_chart_layout(
                fig_fg_hist,
                height=310,
                margin=dict(l=46, r=20, t=18, b=32),
                yaxis=dict(range=[0, 100], title="Punkte (0–100)"),
            )
            st.plotly_chart(fig_fg_hist, width="stretch", config=PLOTLY_CONFIG)

    except Exception as exc:
        st.warning(f"Crypto Fear & Greed Index konnte aktuell nicht geladen werden: {exc}")

    st.markdown("---")
    st.subheader("💸 Krypto-ETF & ETP Kapitalflüsse (BTC, ETH, SOL, XRP, ADA, XLM, HBAR)")
    st.caption(
        "Hinweis: Indikative Flow-Schätzung auf Basis von Marktvolumen, Kursbewegung und geschätztem ETF/ETP-Volumen (kein offizieller Emittenten-Feed)."
    )

    with st.spinner("Berechne aktuelle ETF/ETP-Flows in EUR..."):
        df_flows = fetch_crypto_etf_flows()

    if not df_flows.empty:
        total_1d = df_flows["Tages-Flow (Mio. €)"].sum()
        total_7d = df_flows["7T-Netto-Flow (Mio. €)"].sum()
        total_aum = df_flows["Verwaltetes Vermögen (Mrd. €)"].sum()

        fc1, fc2, fc3 = st.columns(3)
        fc1.metric("Netto-Flow heute (Gesamt)", f"{fmt_de(total_1d, 1)} Mio. €")
        fc2.metric("7-Tage-Netto-Flow (Gesamt)", f"{fmt_de(total_7d, 1)} Mio. €")
        fc3.metric("Verwaltetes ETF/ETP-Volumen", f"{fmt_de(total_aum, 2)} Mrd. €")

        ctrl1, ctrl2 = st.columns([1.4, 1.6])
        with ctrl1:
            flow_horizon = st.radio("Zeitraum", ["Tages-Flow (24h)", "7-Tage-Netto-Flow"], horizontal=True)
        with ctrl2:
            flow_view = st.radio(
                "Ansicht (Skalierung)",
                ["Alle Coins (Mio. €)", "Altcoin-Zoom (ohne Bitcoin)", "Relativ (% vom AUM)"],
                horizontal=True,
            )

        is_daily = flow_horizon == "Tages-Flow (24h)"
        col_metric = "Tages-Flow (Mio. €)" if is_daily else "7T-Netto-Flow (Mio. €)"
        unit_suffix = " Mio. €"

        if flow_view == "Relativ (% vom AUM)":
            df_chart = df_flows.copy()
            col_metric = "Relativer 1T-Flow (% AUM)" if is_daily else "Relativer 7T-Flow (% AUM)"
            unit_suffix = " %"
            chart_caption = (
                f"Relativer {flow_horizon} gemessen am verwalteten Vermögen "
                "(macht kleine & große Coins fair vergleichbar)."
            )
        elif flow_view == "Altcoin-Zoom (ohne Bitcoin)":
            df_chart = df_flows[df_flows["Kurzname"] != "Bitcoin"].copy()
            chart_caption = f"{flow_horizon} für Ethereum & Altcoins ohne Bitcoin-Verzerrung (in Mio. €)."
        else:
            df_chart = df_flows.copy()
            chart_caption = f"{flow_horizon} aller 7 Krypto-Assets in Mio. € (horizontal für optimale Lesbarkeit)."

        df_chart = df_chart.sort_values(by=col_metric, ascending=True)
        vals = df_chart[col_metric].tolist()
        max_abs = max([abs(v) for v in vals] + [1.0])

        st.markdown(f"#### 📊 {flow_horizon} – {flow_view}")
        st.caption(chart_caption)

        fig_flows = go.Figure(
            go.Bar(
                y=df_chart["Kryptowährung"],
                x=vals,
                orientation="h",
                marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in vals],
                text=[fmt_signed_de(v, 2 if unit_suffix == " %" else 1, unit_suffix) for v in vals],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=12, color="#f8fafc"),
            )
        )
        fig_flows.add_vline(x=0, line_width=1.2, line_color="#64748b")
        apply_chart_layout(
            fig_flows,
            height=max(300, len(df_chart) * 52 + 60),
            margin=dict(l=125, r=90, t=16, b=36),
            xaxis=dict(
                title="Netto-Kapitalfluss" + (" (% AUM)" if unit_suffix == " %" else " (Mio. EUR)"),
                range=[-max_abs * 1.32, max_abs * 1.32],
            ),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(fig_flows, width="stretch", config=PLOTLY_CONFIG)

        st.markdown("#### 📋 Detail-Tabelle der Krypto-Flows")
        display_cols = [
            "Kryptowährung",
            "Kurs (EUR)",
            "24h (%)",
            "7T (%)",
            "Tages-Flow (Mio. €)",
            "7T-Netto-Flow (Mio. €)",
            "Verwaltetes Vermögen (Mrd. €)",
            "Trend",
        ]
        st.dataframe(df_flows[display_cols], width="stretch", hide_index=True)


# ==============================================================================
# VIEW 6: 📈 BACKTESTING (WELTWEITE SUCHE + SIGNALE + GOLDEN CROSS + FAZIT)
# ==============================================================================
elif selected_view == "📈 Backtesting":
    st.title("📈 Backtesting & Signal-Prüfung")
    st.caption(
        "Jede Aktie weltweit per Live-Suche testen: Kauf-/Verkaufssignale und Golden-Cross-Signale "
        "mit exaktem Datum sowie automatischem Strategie-Fazit in EUR."
    )

    bt_ticker = render_global_stock_selector(key_prefix="backtest")

    b2, b3 = st.columns([2.0, 1.0])
    with b2:
        bt_strat = st.selectbox(
            "Signal-Strategie",
            [
                "Golden Cross (GD 50 kreuzt GD 200)",
                "TFA-Turnaround (Überverkauft + GD 20 Rückeroberung)",
                "RSI Swing (Kauf < 32 / Verkauf > 70)",
            ],
        )
    with b3:
        bt_period = st.selectbox("Zeitraum", ["2y", "5y", "10y"], index=1)

    with st.spinner(f"Berechne Backtest für {bt_ticker}..."):
        df_bt = fetch_price_history(bt_ticker, period=bt_period, interval="1d")
        info_bt = fetch_ticker_info(bt_ticker)

    if df_bt.empty or len(df_bt) < 2:
        st.error("Keine ausreichenden historischen Daten für diesen Basiswert verfügbar.")
    else:
        full_name = resolve_stock_name(bt_ticker, info_bt)
        _, fx_eur = resolve_currency_and_fx(bt_ticker, info_bt)
        d = add_technical_indicators(df_bt)
        d["Close_EUR"] = d["Close"] * fx_eur
        d["SMA20_EUR"] = d["SMA20"] * fx_eur
        d["SMA50_EUR"] = d["SMA50"] * fx_eur
        d["SMA200_EUR"] = d["SMA200"] * fx_eur
        d["High252_EUR"] = d["Close_EUR"].rolling(252, min_periods=60).max()

        in_pos = False
        entry_px = 0.0
        entry_dt = None
        trades = []
        buy_pts = []
        sell_pts = []
        golden_cross_pts = []
        death_cross_pts = []
        invested_intervals = []

        for i in range(1, len(d)):
            row = d.iloc[i]
            prev = d.iloc[i - 1]
            dt_cur = d.index[i]
            px = float(row["Close_EUR"])

            if pd.notna(row["SMA50_EUR"]) and pd.notna(row["SMA200_EUR"]) and pd.notna(prev["SMA50_EUR"]) and pd.notna(prev["SMA200_EUR"]):
                if (prev["SMA50_EUR"] <= prev["SMA200_EUR"]) and (row["SMA50_EUR"] > row["SMA200_EUR"]):
                    golden_cross_pts.append((dt_cur, px))
                elif (prev["SMA50_EUR"] >= prev["SMA200_EUR"]) and (row["SMA50_EUR"] < row["SMA200_EUR"]):
                    death_cross_pts.append((dt_cur, px))

            buy_sig = False
            sell_sig = False

            if bt_strat.startswith("Golden Cross"):
                if pd.notna(row["SMA50_EUR"]) and pd.notna(row["SMA200_EUR"]) and pd.notna(prev["SMA50_EUR"]) and pd.notna(prev["SMA200_EUR"]):
                    buy_sig = (prev["SMA50_EUR"] <= prev["SMA200_EUR"]) and (row["SMA50_EUR"] > row["SMA200_EUR"])
                    sell_sig = (prev["SMA50_EUR"] >= prev["SMA200_EUR"]) and (row["SMA50_EUR"] < row["SMA200_EUR"])
            elif bt_strat.startswith("TFA-Turnaround"):
                if pd.notna(row["RSI14"]) and pd.notna(row["SMA20_EUR"]) and pd.notna(row["High252_EUR"]) and row["High252_EUR"] > 0:
                    dd = ((px / row["High252_EUR"]) - 1.0) * 100.0
                    buy_sig = (dd <= -20.0) and (row["RSI14"] < 42) and (px > row["SMA20_EUR"]) and (prev["Close_EUR"] <= prev["SMA20_EUR"])
                    sell_sig = (row["RSI14"] > 68) or (in_pos and px >= entry_px * 1.25)
            else:  # RSI Swing
                if pd.notna(row["RSI14"]) and pd.notna(prev["RSI14"]):
                    buy_sig = (prev["RSI14"] < 32) and (row["RSI14"] >= 32)
                    sell_sig = (prev["RSI14"] < 70) and (row["RSI14"] >= 70)

            if not in_pos and buy_sig:
                in_pos = True
                entry_px = px
                entry_dt = dt_cur
                buy_pts.append((dt_cur, px))
            elif in_pos and sell_sig:
                in_pos = False
                ret_pct = ((px / entry_px) - 1.0) * 100.0 if entry_px > 0 else 0.0
                trades.append(
                    {
                        "Einstieg": entry_dt.strftime("%d.%m.%Y"),
                        "Kaufkurs (€)": round(entry_px, 2),
                        "Ausstieg": dt_cur.strftime("%d.%m.%Y"),
                        "Verkaufskurs (€)": round(px, 2),
                        "Rendite (%)": round(ret_pct, 2),
                        "Haltedauer (Tage)": (dt_cur - entry_dt).days,
                    }
                )
                sell_pts.append((dt_cur, px))
                invested_intervals.append((entry_dt, dt_cur))

        if in_pos and entry_dt is not None:
            invested_intervals.append((entry_dt, d.index[-1]))

        n_trades = len(trades)
        wins = [t["Rendite (%)"] for t in trades if t["Rendite (%)"] > 0]
        win_rate = (len(wins) / n_trades * 100.0) if n_trades > 0 else 0.0
        avg_ret = float(np.mean([t["Rendite (%)"] for t in trades])) if n_trades > 0 else 0.0
        avg_days = int(np.mean([t["Haltedauer (Tage)"] for t in trades])) if n_trades > 0 else 0
        best_trade = max([t["Rendite (%)"] for t in trades]) if n_trades > 0 else 0.0
        worst_trade = min([t["Rendite (%)"] for t in trades]) if n_trades > 0 else 0.0
        first_close = float(d["Close_EUR"].iloc[0])
        last_close = float(d["Close_EUR"].iloc[-1])
        buy_hold_ret = ((last_close / first_close) - 1.0) * 100.0 if first_close > 0 else 0.0

        strat_factor = 1.0
        for t in trades:
            strat_factor *= 1.0 + (t["Rendite (%)"] / 100.0)
        open_ret = ((last_close / entry_px) - 1.0) * 100.0 if (in_pos and entry_px > 0) else None
        if open_ret is not None:
            strat_factor *= 1.0 + (open_ret / 100.0)
        cum_strat_ret = (strat_factor - 1.0) * 100.0

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Abgeschlossene Trades", str(n_trades), f"{len(golden_cross_pts)}× Golden Cross")
        s2.metric("Trefferquote", f"{fmt_de(win_rate, 1)} %" if n_trades > 0 else "—")
        s3.metric("Ø Rendite pro Trade", fmt_signed_de(avg_ret, 2, " %") if n_trades > 0 else "—")
        s4.metric("Ø Haltedauer", f"{avg_days} Tage" if n_trades > 0 else "—")

        st.markdown(f"#### 📈 {full_name} ({bt_ticker}) – Kauf-, Verkaufs- & Golden-Cross-Signale mit Datum")

        fig_bt = go.Figure()

        for start_iv, end_iv in invested_intervals:
            fig_bt.add_vrect(
                x0=start_iv,
                x1=end_iv,
                fillcolor="rgba(34, 197, 94, 0.07)",
                line_width=0,
            )

        fig_bt.add_trace(
            go.Scatter(
                x=d.index,
                y=d["Close_EUR"],
                mode="lines",
                name="Kurs (€)",
                line=dict(color="#60a5fa", width=2.2),
            )
        )
        fig_bt.add_trace(
            go.Scatter(
                x=d.index,
                y=d["SMA50_EUR"],
                mode="lines",
                name="GD 50",
                line=dict(color="#f59e0b", width=1.5, dash="dot"),
            )
        )
        fig_bt.add_trace(
            go.Scatter(
                x=d.index,
                y=d["SMA200_EUR"],
                mode="lines",
                name="GD 200",
                line=dict(color="#a855f7", width=1.7),
            )
        )

        if buy_pts:
            fig_bt.add_trace(
                go.Scatter(
                    x=[p[0] for p in buy_pts],
                    y=[p[1] for p in buy_pts],
                    mode="markers",
                    name="Kaufsignal",
                    marker=dict(symbol="triangle-up", size=14, color="#22c55e", line=dict(width=1.2, color="#ffffff")),
                    hovertemplate="<b>Kaufsignal</b><br>Datum: %{x|%d.%m.%Y}<br>Kurs: %{y:.2f} €<extra></extra>",
                )
            )
        if sell_pts:
            fig_bt.add_trace(
                go.Scatter(
                    x=[p[0] for p in sell_pts],
                    y=[p[1] for p in sell_pts],
                    mode="markers",
                    name="Verkaufssignal",
                    marker=dict(symbol="triangle-down", size=14, color="#ef4444", line=dict(width=1.2, color="#ffffff")),
                    hovertemplate="<b>Verkaufssignal</b><br>Datum: %{x|%d.%m.%Y}<br>Kurs: %{y:.2f} €<extra></extra>",
                )
            )
        if golden_cross_pts:
            fig_bt.add_trace(
                go.Scatter(
                    x=[p[0] for p in golden_cross_pts],
                    y=[p[1] for p in golden_cross_pts],
                    mode="markers",
                    name="⭐ Golden Cross",
                    marker=dict(symbol="star", size=16, color="#facc15", line=dict(width=1.2, color="#0f172a")),
                    hovertemplate="<b>⭐ Golden Cross</b><br>Datum: %{x|%d.%m.%Y}<br>Kurs: %{y:.2f} €<extra></extra>",
                )
            )

        for idx_p, (dt_p, px_p) in enumerate(buy_pts[-8:]):
            is_gc_same = any(abs((dt_p - g[0]).days) <= 1 for g in golden_cross_pts)
            lbl_txt = f"⭐ GC/Kauf {dt_p.strftime('%d.%m.%y')}" if is_gc_same else f"▲ Kauf {dt_p.strftime('%d.%m.%y')}"
            fig_bt.add_annotation(
                x=dt_p,
                y=px_p,
                text=lbl_txt,
                showarrow=True,
                arrowhead=2,
                arrowcolor="#22c55e",
                ax=0,
                ay=34 + (idx_p % 2) * 18,
                font=dict(size=10, color="#4ade80"),
                bgcolor="rgba(15, 23, 42, 0.85)",
                bordercolor="rgba(34, 197, 94, 0.45)",
                borderpad=3,
            )

        for idx_p, (dt_p, px_p) in enumerate(sell_pts[-8:]):
            fig_bt.add_annotation(
                x=dt_p,
                y=px_p,
                text=f"▼ Verkauf {dt_p.strftime('%d.%m.%y')}",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#ef4444",
                ax=0,
                ay=-(34 + (idx_p % 2) * 18),
                font=dict(size=10, color="#f87171"),
                bgcolor="rgba(15, 23, 42, 0.85)",
                bordercolor="rgba(239, 68, 68, 0.45)",
                borderpad=3,
            )

        for idx_g, (dt_g, px_g) in enumerate(golden_cross_pts):
            already_labeled = any(abs((dt_g - b[0]).days) <= 1 for b in buy_pts[-8:])
            if not already_labeled:
                fig_bt.add_annotation(
                    x=dt_g,
                    y=px_g,
                    text=f"⭐ Golden Cross {dt_g.strftime('%d.%m.%y')}",
                    showarrow=True,
                    arrowhead=2,
                    arrowcolor="#facc15",
                    ax=0,
                    ay=46 + (idx_g % 2) * 16,
                    font=dict(size=10, color="#fde047"),
                    bgcolor="rgba(15, 23, 42, 0.88)",
                    bordercolor="rgba(250, 204, 21, 0.55)",
                    borderpad=3,
                )

        apply_chart_layout(
            fig_bt,
            height=520,
            margin=dict(l=46, r=24, t=28, b=42),
            yaxis=dict(title="Kurs in EUR (€)"),
            hovermode="x unified",
        )
        st.plotly_chart(fig_bt, width="stretch", config=PLOTLY_CONFIG)

        last_buy_str = buy_pts[-1][0].strftime("%d.%m.%Y") if buy_pts else "Keines im Zeitraum"
        last_sell_str = sell_pts[-1][0].strftime("%d.%m.%Y") if sell_pts else "Keines im Zeitraum"
        last_gc_str = golden_cross_pts[-1][0].strftime("%d.%m.%Y") if golden_cross_pts else "Keines im Zeitraum"
        last_dc_str = death_cross_pts[-1][0].strftime("%d.%m.%Y") if death_cross_pts else "Keines im Zeitraum"

        safe_name = html.escape(full_name)
        safe_strat = html.escape(bt_strat)

        if n_trades == 0 and not in_pos:
            strat_rating = "⚪ Keine vollständigen Signale im gewählten Zeitraum"
            strat_comment = (
                "Die gewählte Strategie hat im betrachteten Zeitfenster keinen Trade ausgelöst. "
                "Erhöhe den Zeitraum (z. B. auf 5y oder 10y) oder wähle eine aktivere Strategie wie RSI Swing."
            )
        elif n_trades == 0 and in_pos:
            strat_rating = "🔵 Erster Trade läuft noch (kein abgeschlossener Zyklus)"
            strat_comment = (
                f"Die Strategie <strong>{safe_strat}</strong> hat bei <strong>{safe_name}</strong> bisher "
                f"ein Einstiegssignal ausgelöst, das aktuell noch offen ist ({fmt_signed_de(open_ret, 2, ' %')}). "
                "Eine statistische Trefferquote lässt sich erst nach abgeschlossenen Trades beurteilen."
            )
        elif (win_rate >= 60 and avg_ret > 5) or (in_pos and open_ret is not None and open_ret > 15 and avg_ret >= 0):
            strat_rating = "🟢 Starke historische Signal-Qualität"
            strat_comment = (
                f"Die Strategie <strong>{safe_strat}</strong> funktionierte bei <strong>{safe_name}</strong> historisch sehr zuverlässig "
                f"(Trefferquote {fmt_de(win_rate, 1)} %, Ø {fmt_signed_de(avg_ret, 2, ' %')} je abgeschlossenem Trade). "
                f"Bester Trade: <strong>{fmt_signed_de(best_trade, 1, ' %')}</strong>, "
                f"schwächster Trade: <strong>{fmt_signed_de(worst_trade, 1, ' %')}</strong>."
            )
        elif avg_ret > 0:
            strat_rating = "🟡 Solide, aber mit Fehlsignalen"
            strat_comment = (
                f"Die Strategie erzielte im Schnitt positive Trades (<strong>{fmt_signed_de(avg_ret, 2, ' %')}</strong> "
                f"bei {fmt_de(win_rate, 1)} % Trefferquote), zeigte in Seitwärtsphasen aber Fehlsignale. "
                "Sinnvoll als ergänzender Timing-Filter kombiniert mit Fundamentaldaten."
            )
        else:
            strat_rating = "🔴 Für diese Aktie historisch wenig geeignet"
            strat_comment = (
                f"Mit durchschnittlich <strong>{fmt_signed_de(avg_ret, 2, ' %')}</strong> pro Trade lieferte diese Regel bei "
                f"<strong>{safe_name}</strong> bisher keinen verlässlichen Mehrwert gegenüber Buy &amp; Hold. "
                "Eine andere Signal-Strategie testen."
            )

        if in_pos and entry_dt is not None:
            status_line = (
                f"📌 <strong>Aktueller Status:</strong> Investiert seit <strong>{entry_dt.strftime('%d.%m.%Y')}</strong> "
                f"zu <strong>{fmt_de(entry_px)} €</strong> "
                f"(laufendes Ergebnis: <strong>{fmt_signed_de(open_ret, 2, ' %')}</strong>)."
            )
        elif sell_pts:
            status_line = (
                f"💤 <strong>Aktueller Status:</strong> Derzeit <strong>nicht investiert</strong> "
                f"(an der Seitenlinie seit letztem Verkaufssignal am <strong>{last_sell_str}</strong>)."
            )
        else:
            status_line = (
                "💤 <strong>Aktueller Status:</strong> Derzeit <strong>nicht investiert</strong> "
                "(im gewählten Zeitraum wurde bisher kein Einstiegssignal ausgelöst)."
            )

        st.markdown(
            f"""
            <div class="judgment-box">
                <div style="font-size:1.10rem; font-weight:700; margin-bottom:8px;">📋 Backtesting-Fazit: {strat_rating}</div>
                <p style="color:#cbd5e1; font-size:0.93rem; line-height:1.55; margin-bottom:8px;">{strat_comment}</p>
                <p style="color:#e2e8f0; font-size:0.92rem; line-height:1.55; margin-bottom:10px;">{status_line}</p>
                <div style="font-size:0.86rem; color:#93a1bc; border-top:1px solid #263147; padding-top:10px; line-height:1.6;">
                    <strong>Wichtige Signal-Daten:</strong><br>
                    • Letztes Kaufsignal: <strong style="color:#4ade80;">{last_buy_str}</strong> &nbsp;|&nbsp;
                    Letztes Verkaufssignal: <strong style="color:#f87171;">{last_sell_str}</strong><br>
                    • Letztes ⭐ Golden Cross: <strong style="color:#fde047;">{last_gc_str}</strong> &nbsp;|&nbsp;
                    Letztes Death Cross: <strong style="color:#cbd5e1;">{last_dc_str}</strong><br>
                    • Vergleich ({bt_period}): Strategie kumuliert <strong>{fmt_signed_de(cum_strat_ret, 1, ' %')}</strong> vs.
                    Buy &amp; Hold <strong>{fmt_signed_de(buy_hold_ret, 1, ' %')}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        c_t1, c_t2 = st.columns([1.6, 1.0])
        with c_t1:
            st.markdown("### 📋 Abgeschlossene Kauf- & Verkaufssignale")
            if trades:
                st.dataframe(pd.DataFrame(trades), width="stretch", hide_index=True)
            else:
                st.info("Im gewählten Zeitraum wurden keine abgeschlossenen Trades ausgelöst.")

        with c_t2:
            st.markdown("### ⭐ Alle Golden-Cross-Daten")
            if golden_cross_pts:
                gc_df = pd.DataFrame(
                    [
                        {"Datum": g[0].strftime("%d.%m.%Y"), "Kurs (€)": round(g[1], 2), "Signal": "⭐ Golden Cross"}
                        for g in reversed(golden_cross_pts)
                    ]
                )
                st.dataframe(gc_df, width="stretch", hide_index=True)
            else:
                st.info("Kein Golden Cross im gewählten Zeitraum.")


# ==============================================================================
# VIEW 7: 📰 NEWS-FEED
# ==============================================================================
elif selected_view == "📰 News-Feed":
    st.title("📰 Finanz- & Börsen-News-Feed")
    st.caption("Aktuelle Markt-, Makro-, Tech- und Krypto-Schlagzeilen mit automatischer Sentiment-Einschätzung.")

    nf1, nf2 = st.columns([1.5, 2.0])
    with nf1:
        cat_filter = st.selectbox("Kategorie", ["Alle", "Aktien & Märkte", "Tech & KI", "Makro & Zinsen", "Krypto"])
    with nf2:
        kw_filter = st.text_input("Stichwort-Filter (z. B. Nvidia, Zinsen, Bitcoin, DAX)", value="")

    with st.spinner("Lade aktuelle Nachrichten-Feeds..."):
        df_news = fetch_rss_news()

    if df_news.empty:
        st.warning("Aktuell konnten keine RSS-Nachrichten abgerufen werden. Bitte in wenigen Minuten erneut versuchen.")
    else:
        view_news = df_news.copy()
        if cat_filter != "Alle":
            view_news = view_news[view_news["Kategorie"] == cat_filter]
        if kw_filter.strip():
            view_news = view_news[view_news["Titel"].str.contains(kw_filter.strip(), case=False, na=False, regex=False)]

        st.write(f"**{len(view_news)} Meldungen gefunden**")
        for _, row in view_news.iterrows():
            safe_title = html.escape(str(row["Titel"]))
            safe_source = html.escape(str(row["Quelle"]))
            safe_cat = html.escape(str(row["Kategorie"]))
            safe_date = html.escape(str(row["Datum"]))
            raw_link = str(row["Link"]).strip()
            safe_link = html.escape(raw_link, quote=True) if raw_link.startswith(("http://", "https://")) else "#"
            st.markdown(
                f"""
                <div style="background:#161b26; border:1px solid #262e3f; border-radius:8px; padding:12px 16px; margin-bottom:10px;">
                    <div style="font-size:0.78rem; color:#94a3b8; margin-bottom:4px;">
                        {row['Sentiment']} &nbsp;·&nbsp; <strong>{safe_cat}</strong> &nbsp;·&nbsp; {safe_source} &nbsp;·&nbsp; {safe_date}
                    </div>
                    <a href="{safe_link}" target="_blank" rel="noopener noreferrer" style="color:#f8fafc; font-size:1.0rem; font-weight:600; text-decoration:none;">
                        {safe_title} ↗
                    </a>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# VIEW 8: 📅 SAISONALITÄT (WELTWEITE LIVE-SUCHE + MONATSAUSWERTUNG)
# ==============================================================================
elif selected_view == "📅 Saisonalität":
    st.title("📅 Saisonalitäts-Analyse")
    st.caption("Durchschnittliche Monatsrenditen und Trefferquoten für jede Aktie, jeden Index oder Krypto weltweit.")

    sa_ticker = render_global_stock_selector(
        key_prefix="season",
        extra_presets={
            "S&P 500 (^GSPC)": "^GSPC",
            "Nasdaq 100 (^NDX)": "^NDX",
            "DAX (^GDAXI)": "^GDAXI",
            "Bitcoin (BTC-USD)": "BTC-USD",
        },
    )
    sa_years = st.selectbox("Auswertungszeitraum", ["5y", "10y", "15y"], index=1)

    with st.spinner(f"Lade Monatsdaten für {sa_ticker}..."):
        df_sa = fetch_price_history(sa_ticker, period=sa_years, interval="1mo")
        info_sa = fetch_ticker_info(sa_ticker)

    if df_sa.empty or len(df_sa) < 2:
        st.error("Keine ausreichenden Monatsdaten für die Saisonalitäts-Analyse verfügbar.")
    else:
        sa_name = resolve_stock_name(sa_ticker, info_sa)
        df_sa["Ret"] = df_sa["Close"].pct_change() * 100.0
        df_sa = df_sa.dropna().copy()
        if df_sa.empty:
            st.error("Nicht genügend Monatsrenditen für die Auswertung vorhanden.")
        else:
            df_sa["Month"] = df_sa.index.month

            month_names = ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"]
            stats = []
            for m in range(1, 13):
                sub = df_sa[df_sa["Month"] == m]["Ret"]
                avg_m = float(sub.mean()) if not sub.empty else 0.0
                win_m = float((sub > 0).mean() * 100.0) if not sub.empty else 0.0
                stats.append({"Monat": month_names[m - 1], "Ø Rendite (%)": round(avg_m, 2), "Win-Rate (%)": round(win_m, 1)})

            df_m = pd.DataFrame(stats)
            best_m = df_m.loc[df_m["Ø Rendite (%)"].idxmax()]
            worst_m = df_m.loc[df_m["Ø Rendite (%)"].idxmin()]

            c1, c2 = st.columns(2)
            c1.metric(
                "Stärkster Börsenmonat",
                f"{best_m['Monat']} ({fmt_signed_de(best_m['Ø Rendite (%)'], 2, ' %')})",
                f"Win-Rate: {best_m['Win-Rate (%)']} %",
            )
            c2.metric(
                "Schwächster Börsenmonat",
                f"{worst_m['Monat']} ({fmt_signed_de(worst_m['Ø Rendite (%)'], 2, ' %')})",
                f"Win-Rate: {worst_m['Win-Rate (%)']} %",
            )

            st.markdown(f"#### Durchschnittliche Monatsrendite – {sa_name} ({sa_ticker}, {sa_years})")
            fig_sa = go.Figure(
                go.Bar(
                    x=df_m["Monat"],
                    y=df_m["Ø Rendite (%)"],
                    marker_color=["#22c55e" if v >= 0 else "#ef4444" for v in df_m["Ø Rendite (%)"]],
                    text=[fmt_signed_de(v, 2, "%") for v in df_m["Ø Rendite (%)"]],
                    textposition="outside",
                )
            )
            apply_chart_layout(
                fig_sa,
                height=400,
                margin=dict(l=46, r=20, t=24, b=36),
                yaxis=dict(title="Ø Rendite (%)"),
            )
            st.plotly_chart(fig_sa, width="stretch", config=PLOTLY_CONFIG)
            st.dataframe(df_m, width="stretch", hide_index=True)


# ==============================================================================
# VIEW 9: 🗺️ SEKTOR-HEATMAP
# ==============================================================================
elif selected_view == "🗺️ Sektor-Heatmap":
    st.title("🗺️ Sektor-Heatmap & Marktrotation")
    st.caption("Performance-Vergleich der 11 globalen GICS-Sektoren über verschiedene Zeiträume.")

    sector_etfs = [
        ("XLK", "Technologie"),
        ("XLC", "Kommunikation"),
        ("XLY", "Zyklischer Konsum"),
        ("XLP", "Basiskonsum"),
        ("XLV", "Gesundheit"),
        ("XLF", "Finanzen"),
        ("XLI", "Industrie"),
        ("XLE", "Energie"),
        ("XLB", "Grundstoffe"),
        ("XLRE", "Immobilien"),
        ("XLU", "Versorger"),
    ]

    tf_sec = st.radio("Zeitraum wählen", ["1 Tag", "1 Woche", "1 Monat", "3 Monate", "1 Jahr"], horizontal=True, index=2)
    lookback_map = {"1 Tag": 2, "1 Woche": 6, "1 Monat": 22, "3 Monate": 65, "1 Jahr": 252}
    lb = lookback_map[tf_sec]

    sec_rows = []
    with st.spinner("Lade Sektor-Daten..."):
        for etf, sec_name in sector_etfs:
            df_sec = fetch_price_history(etf, period="2y", interval="1d")
            if df_sec.empty or len(df_sec) < lb:
                continue
            ref_close = float(df_sec["Close"].iloc[-lb])
            cur_close = float(df_sec["Close"].iloc[-1])
            if ref_close <= 0:
                continue
            perf = ((cur_close / ref_close) - 1.0) * 100.0
            sec_rows.append({"Sektor": sec_name, "ETF": etf, "Performance (%)": round(perf, 2), "Größe": 10})

    if sec_rows:
        df_sec_all = pd.DataFrame(sec_rows).sort_values("Performance (%)", ascending=False)
        st.markdown(f"#### Sektor-Heatmap ({tf_sec})")
        fig_tree = px.treemap(
            df_sec_all,
            path=["Sektor"],
            values="Größe",
            color="Performance (%)",
            color_continuous_scale=["#dc2626", "#1e293b", "#16a34a"],
            color_continuous_midpoint=0,
            custom_data=["ETF", "Performance (%)"],
        )
        fig_tree.update_traces(
            texttemplate="<b>%{label}</b><br>%{customdata[0]}: %{customdata[1]:+.2f}%",
            textfont=dict(size=15),
        )
        apply_chart_layout(fig_tree, height=450, margin=dict(l=10, r=10, t=16, b=10))
        st.plotly_chart(fig_tree, width="stretch", config=PLOTLY_CONFIG)

        st.dataframe(df_sec_all[["Sektor", "ETF", "Performance (%)"]], width="stretch", hide_index=True)
    else:
        st.warning("Aktuell konnten keine Sektor-ETF-Daten geladen werden.")
