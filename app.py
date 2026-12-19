import copy
import datetime as dt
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
    .crypto-signal-card {
        background-color: #161b26;
        border: 1px solid #283144;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
        min-height: 118px;
    }
    .crypto-explain-box {
        background-color: #141c2b;
        border-left: 4px solid #f59e0b;
        border-top: 1px solid #263147;
        border-right: 1px solid #263147;
        border-bottom: 1px solid #263147;
        border-radius: 8px;
        padding: 12px 16px;
        color: #dbe6f6;
        font-size: 0.89rem;
        line-height: 1.55;
        margin-top: 6px;
        margin-bottom: 14px;
    }
    .broker-order-card {
        background-color: #131c2e;
        border: 1px solid #334155;
        border-left: 5px solid #22c55e;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 8px;
        margin-bottom: 14px;
    }
    .top-pick-card {
        background-color: #151e2e;
        border: 1px solid #2c3a54;
        border-top: 4px solid #22c55e;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
        min-height: 218px;
    }
    .step-guide-box {
        background-color: #141c2c;
        border: 1px solid #26354d;
        border-left: 4px solid #38bdf8;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
        color: #dbe6f6;
        font-size: 0.89rem;
        line-height: 1.55;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d", "toImage"],
    "responsive": True,
}

CHART_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.76)",
    font=dict(color="#e2e8f0", size=12),
    margin=dict(l=22, r=78, t=38, b=38),
    xaxis=dict(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.16)",
        zeroline=False,
        showline=True,
        linecolor="rgba(148,163,184,0.28)",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="rgba(148,163,184,0.55)",
        spikedash="dot",
    ),
    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(148,163,184,0.16)",
        zeroline=False,
        showline=True,
        linecolor="rgba(148,163,184,0.28)",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikethickness=1,
        spikecolor="rgba(148,163,184,0.45)",
        spikedash="dot",
    ),
    hoverlabel=dict(
        bgcolor="#0f172a",
        bordercolor="#38bdf8",
        font=dict(color="#f8fafc", size=12),
    ),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
)


def _extract_timeseries_x_bounds(fig: go.Figure) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """Finds min and max datetime across Scatter/Candlestick traces (returns None for non-time charts)."""
    min_dt: Optional[pd.Timestamp] = None
    max_dt: Optional[pd.Timestamp] = None
    for tr in fig.data:
        tr_type = getattr(tr, "type", "")
        if tr_type not in ("scatter", "scattergl", "candlestick", "ohlc"):
            continue
        xs = getattr(tr, "x", None)
        if xs is None or len(xs) == 0:
            continue
        try:
            # Avoid converting plain numeric axes (e.g., BTC cycle Day 0..1460) or strings like "Jan"
            first_x = xs[0]
            if isinstance(first_x, (int, float, np.integer, np.floating)):
                continue
            if isinstance(first_x, str) and len(first_x) < 6:
                continue
            dt_idx = pd.to_datetime(xs, errors="coerce")
            dt_valid = dt_idx[~pd.isna(dt_idx)]
            if len(dt_valid) == 0:
                continue
            c_min = pd.Timestamp(dt_valid.min())
            c_max = pd.Timestamp(dt_valid.max())
            if min_dt is None or c_min < min_dt:
                min_dt = c_min
            if max_dt is None or c_max > max_dt:
                max_dt = c_max
        except Exception:
            continue
    return min_dt, max_dt


def _extract_primary_last_point(fig: go.Figure) -> Tuple[Optional[pd.Timestamp], Optional[float], str]:
    """Finds the latest timestamp & price/value on the primary y-axis (y or y1) for the live price badge."""
    for tr in fig.data:
        tr_type = getattr(tr, "type", "")
        if tr_type not in ("scatter", "scattergl", "candlestick", "ohlc"):
            continue
        yaxis_ref = getattr(tr, "yaxis", None) or "y"
        if yaxis_ref not in ("y", "y1"):
            continue
        xs = getattr(tr, "x", None)
        if xs is None or len(xs) == 0:
            continue
        ys = getattr(tr, "close", None) if tr_type in ("candlestick", "ohlc") else getattr(tr, "y", None)
        if ys is None or len(ys) == 0:
            continue
        # Walk backwards to find last finite value
        for k in range(len(ys) - 1, -1, -1):
            val = ys[k]
            if val is not None and pd.notna(val) and np.isfinite(float(val)):
                try:
                    dt_last = pd.Timestamp(xs[k])
                    if pd.isna(dt_last):
                        continue
                    col = "#38bdf8"
                    if tr_type == "candlestick":
                        opens = getattr(tr, "open", None)
                        if opens is not None and len(opens) > k and pd.notna(opens[k]):
                            col = "#22c55e" if float(val) >= float(opens[k]) else "#ef4444"
                        else:
                            col = "#38bdf8"
                    else:
                        ln = getattr(tr, "line", None)
                        if ln is not None and getattr(ln, "color", None):
                            col = str(ln.color)
                    return dt_last, float(val), col
                except Exception:
                    continue
    return None, None, "#38bdf8"


def apply_chart_layout(
    fig: go.Figure,
    pad_right: bool = True,
    right_pad_ratio: float = 0.11,
    right_y_axis: bool = True,
    price_tag: Optional[str] = None,
    price_tag_color: Optional[str] = None,
    price_tag_y: Optional[float] = None,
    price_tag_row: int = 1,
    **overrides,
) -> go.Figure:
    """
    Safely merges CHART_LAYOUT with overrides and upgrades all time-series charts:
    - Adds comfortable right-side X-axis padding (~11 %) so the latest candle/course
      never touches the right chart edge and remains clearly readable.
    - Moves single/subplot price Y-axes to the right (TradingView style) so values sit
      directly next to the latest course.
    - Optionally renders a crisp live price marker, subtle dashed current-price line,
      and high-contrast price badge in the open right padding area.
    """
    layout = copy.deepcopy(CHART_LAYOUT)
    for key, val in overrides.items():
        if isinstance(val, dict) and isinstance(layout.get(key), dict):
            layout[key] = {**layout[key], **val}
        else:
            layout[key] = val

    # Detect non-time charts (Gauges, Treemaps, Bar-only charts)
    trace_types = {getattr(tr, "type", "") for tr in fig.data}
    is_non_timeseries = bool(trace_types) and trace_types.issubset({"indicator", "treemap", "bar", "pie"})
    has_dual_y = any(
        getattr(getattr(fig.layout, f"yaxis{k if k > 1 else ''}", None), "overlaying", None) is not None
        for k in range(1, 6)
    )

    x_min, x_max = (None, None) if is_non_timeseries else _extract_timeseries_x_bounds(fig)
    is_timeseries = (x_min is not None) and (x_max is not None) and (x_max > x_min)

    if is_timeseries:
        # Ensure comfortable right margin for right-side price axis & badge
        cur_margin = dict(layout.get("margin", {}))
        if right_y_axis and not has_dual_y:
            cur_margin["r"] = max(int(cur_margin.get("r", 78)), 76)
            cur_margin["l"] = min(int(cur_margin.get("l", 22)), 36)
        layout["margin"] = cur_margin

        # Apply clean X-axis padding so the chart end sits comfortably away from the right border
        if pad_right and "range" not in layout.get("xaxis", {}):
            span = x_max - x_min
            min_pad = pd.Timedelta(hours=18) if span <= pd.Timedelta(days=45) else pd.Timedelta(days=4)
            pad_r = max(span * float(right_pad_ratio), min_pad)
            pad_l = max(span * 0.015, pd.Timedelta(hours=4))
            x_range = [x_min - pad_l, x_max + pad_r]
            layout["xaxis"] = {**layout.get("xaxis", {}), "range": x_range}

    fig.update_layout(**layout)

    if is_timeseries:
        # Sync right-side padding & crisp grid/crosshair styling across ALL subplot x-axes
        if pad_right and "range" in layout.get("xaxis", {}):
            fig.update_xaxes(
                range=layout["xaxis"]["range"],
                showgrid=True,
                gridcolor="rgba(148,163,184,0.16)",
                showline=True,
                linecolor="rgba(148,163,184,0.28)",
                showspikes=True,
                spikemode="across",
                spikesnap="cursor",
                spikethickness=1,
                spikecolor="rgba(148,163,184,0.55)",
                spikedash="dot",
            )
        # Put Y-axes on the right for TradingView-style readability (skip dual-Y overlays)
        if right_y_axis and not has_dual_y:
            fig.update_yaxes(
                side="right",
                showgrid=True,
                gridcolor="rgba(148,163,184,0.16)",
                showline=True,
                linecolor="rgba(148,163,184,0.28)",
            )

        # Render prominent current-price dot, dashed reference line & right-padding pill badge
        if price_tag is not None:
            dt_last, val_last, auto_col = _extract_primary_last_point(fig)
            y_val = float(price_tag_y) if price_tag_y is not None else val_last
            tag_col = price_tag_color or auto_col or "#38bdf8"
            if dt_last is not None and y_val is not None and np.isfinite(y_val):
                yref_str = "y" if price_tag_row == 1 else f"y{price_tag_row}"
                xref_str = "x" if price_tag_row == 1 else f"x{price_tag_row}"
                # Subtle dashed current-price line across the chart
                fig.add_shape(
                    type="line",
                    x0=0,
                    x1=1,
                    xref="paper",
                    y0=y_val,
                    y1=y_val,
                    yref=yref_str,
                    line=dict(color=tag_col, width=1.1, dash="dot"),
                    opacity=0.65,
                )
                # Highlighted endpoint dot directly on the last course
                fig.add_trace(
                    go.Scatter(
                        x=[dt_last],
                        y=[y_val],
                        mode="markers",
                        marker=dict(size=9, color="#ffffff", line=dict(width=2.5, color=tag_col)),
                        showlegend=False,
                        hoverinfo="skip",
                        xaxis=xref_str,
                        yaxis=yref_str,
                    )
                )
                # Crisp pill badge sitting cleanly inside the right padding area
                fig.add_annotation(
                    x=dt_last,
                    y=y_val,
                    xref=xref_str,
                    yref=yref_str,
                    text=f"<b>{price_tag}</b>",
                    showarrow=False,
                    xanchor="left",
                    yanchor="middle",
                    xshift=10,
                    font=dict(color="#ffffff", size=11),
                    bgcolor="rgba(15, 23, 42, 0.94)",
                    bordercolor=tag_col,
                    borderwidth=1.4,
                    borderpad=4,
                )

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


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_broker_extra_details(ticker: str) -> dict:
    """Fetches ISIN, exchange, and upcoming earnings date for a single stock in the Broker Order Card."""
    out = {"isin": None, "next_earnings": None, "days_to_earnings": None, "exchange": None}
    try:
        tk_obj = yf.Ticker(ticker)
        try:
            raw_isin = tk_obj.isin
            if raw_isin and str(raw_isin).strip() not in ("", "-", "N/A"):
                out["isin"] = str(raw_isin).strip()
        except Exception:
            pass

        try:
            info = tk_obj.info
            if isinstance(info, dict):
                out["exchange"] = info.get("exchange") or info.get("fullExchangeName")
        except Exception:
            pass

        try:
            cal = tk_obj.calendar
            earn_dt = None
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date")
                if isinstance(ed, (list, tuple)) and ed:
                    earn_dt = pd.to_datetime(ed[0], errors="coerce")
                elif ed is not None:
                    earn_dt = pd.to_datetime(ed, errors="coerce")
            elif isinstance(cal, pd.DataFrame) and not cal.empty:
                for row_k in cal.index:
                    if "earning" in str(row_k).lower():
                        earn_dt = pd.to_datetime(cal.loc[row_k].iloc[0], errors="coerce")
                        break
            if earn_dt is not None and pd.notna(earn_dt):
                if getattr(earn_dt, "tzinfo", None) is not None:
                    earn_dt = earn_dt.tz_localize(None)
                today_ts = pd.Timestamp.today().normalize()
                delta_days = int((earn_dt.normalize() - today_ts).days)
                if delta_days >= -1:
                    out["next_earnings"] = earn_dt.strftime("%d.%m.%Y")
                    out["days_to_earnings"] = delta_days
        except Exception:
            pass
    except Exception:
        pass
    return out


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
    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["SMA20"] = close.rolling(20).mean()
    out["SMA50"] = close.rolling(50).mean()
    out["SMA200"] = close.rolling(200).mean()
    out["BB_MID"] = out["SMA20"]
    std20 = close.rolling(20).std()
    out["BB_UPPER"] = out["BB_MID"] + 2.0 * std20
    out["BB_LOWER"] = out["BB_MID"] - 2.0 * std20

    # ATR (14) für präzise Volatilitäts-Stopps im Swing- & Trendfolge-Trading
    if {"High", "Low", "Close"}.issubset(out.columns):
        prev_close = close.shift(1)
        tr = pd.concat(
            [
                (out["High"] - out["Low"]).abs(),
                (out["High"] - prev_close).abs(),
                (out["Low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        out["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    else:
        out["ATR14"] = np.nan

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



# ==============================================================================
# 3A. SWING-TRADING & TRENDFOLGE SCANNER ENGINE (WOCHEN- + TAGESCHART IN EUR)
# ==============================================================================
def evaluate_swing_trend_setup(
    df_1d: pd.DataFrame,
    fx_to_eur: float,
    atr_swing_mult: float = 1.5,
    atr_trend_mult: float = 2.0,
    crv_target: float = 2.5,
    breakout_lookback: int = 20,
    require_weekly_trend: bool = True,
) -> Optional[dict]:
    """
    Prüft eine Aktie im Zwei-Zeitebenen-System (Wochenchart + Tageschart) auf konkrete
    Swing-Trading-Pullbacks (an EMA 20 / GD 50) und Trendfolge-Ausbrüche (20T/50T-Hoch)
    und berechnet exakte EUR-Ordermarken (Einstieg, Stop-Loss, Ziel 1/2, Trailing-Stop).
    """
    if df_1d is None or df_1d.empty or len(df_1d) < 210:
        return None

    d = add_technical_indicators(df_1d)
    if d["SMA200"].dropna().empty or d["ATR14"].dropna().empty:
        return None

    agg_w = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in d.columns:
        agg_w["Volume"] = "sum"
    df_w = d.resample("W-FRI").agg(agg_w).dropna(subset=["Close"])
    if len(df_w) < 45:
        return None

    df_w["W_SMA40"] = df_w["Close"].rolling(40).mean()
    w_close = float(df_w["Close"].iloc[-1])
    w_sma40 = float(df_w["W_SMA40"].iloc[-1])
    w_sma40_prev4 = float(df_w["W_SMA40"].iloc[-5]) if pd.notna(df_w["W_SMA40"].iloc[-5]) else w_sma40
    w_low_recent = float(df_w["Low"].tail(12).min())
    w_low_prior = float(df_w["Low"].tail(28).head(16).min()) if len(df_w) >= 28 else w_low_recent

    weekly_above_40 = w_close > w_sma40
    weekly_rising = w_sma40 >= w_sma40_prev4 * 0.998
    weekly_higher_low = w_low_recent >= w_low_prior * 0.975
    weekly_trend_ok = bool(weekly_above_40 and weekly_rising)

    last = d.iloc[-1]
    prev = d.iloc[-2]
    close_eur = float(last["Close"]) * fx_to_eur
    open_eur = float(last["Open"]) * fx_to_eur
    high_eur = float(last["High"]) * fx_to_eur
    low_eur = float(last["Low"]) * fx_to_eur
    prev_close_eur = float(prev["Close"]) * fx_to_eur
    prev_high_eur = float(prev["High"]) * fx_to_eur

    ema20_eur = float(last["EMA20"]) * fx_to_eur
    sma50_eur = float(last["SMA50"]) * fx_to_eur
    sma200_eur = float(last["SMA200"]) * fx_to_eur
    atr_eur = float(last["ATR14"]) * fx_to_eur
    rsi = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0
    chg_1d = ((close_eur / prev_close_eur) - 1.0) * 100.0 if prev_close_eur > 0 else 0.0

    if close_eur <= 0 or atr_eur <= 0:
        return None

    vol_today = float(last["Volume"]) if "Volume" in d.columns and pd.notna(last["Volume"]) else 0.0
    vol_ma20 = float(d["Volume"].tail(20).mean()) if "Volume" in d.columns else 0.0
    vol_ratio = (vol_today / vol_ma20) if vol_ma20 > 0 else 1.0

    lb = max(10, int(breakout_lookback))
    prior_window = d.iloc[-(lb + 1):-1]
    prior_high_n_eur = float(prior_window["High"].max()) * fx_to_eur
    high_60_eur = float(d["High"].tail(60).max()) * fx_to_eur
    high_252_eur = float(d["High"].tail(252).max()) * fx_to_eur
    low_10_eur = float(d["Low"].tail(10).min()) * fx_to_eur
    low_20_eur = float(d["Low"].tail(20).min()) * fx_to_eur

    daily_trend_ok = bool(close_eur > sma200_eur and sma50_eur > sma200_eur)
    base_trend_ok = (weekly_trend_ok and daily_trend_ok) if require_weekly_trend else daily_trend_ok

    dist_ema20_pct = ((close_eur / ema20_eur) - 1.0) * 100.0 if ema20_eur > 0 else 0.0
    dist_sma200_pct = ((close_eur / sma200_eur) - 1.0) * 100.0 if sma200_eur > 0 else 0.0
    dist_breakout_pct = ((close_eur / prior_high_n_eur) - 1.0) * 100.0 if prior_high_n_eur > 0 else 0.0
    atr_pct = (atr_eur / close_eur) * 100.0

    is_pullback_zone = (
        (-3.5 <= dist_ema20_pct <= 3.2)
        or (sma50_eur * 0.985 <= close_eur <= ema20_eur * 1.025)
    )
    swing_ok = bool(
        base_trend_ok
        and is_pullback_zone
        and close_eur >= sma50_eur * 0.98
        and 32.0 <= rsi <= 60.0
        and ((close_eur / high_60_eur) - 1.0) * 100.0 <= -1.8
    )

    swing_cand = None
    if swing_ok:
        is_green_rev = (close_eur > open_eur) and (close_eur > prev_high_eur)
        is_turning_up = (close_eur > prev_close_eur) and (close_eur >= ema20_eur * 0.992)

        if is_green_rev:
            status_sw = "🟢 Trigger aktiv (Umkehrkerze)"
            order_type_sw = "Limit / Stop-Buy knapp über Schluss"
            entry_sw = round(max(close_eur, high_eur * 0.999), 2)
        elif is_turning_up:
            status_sw = "🟡 Kurz vor Trigger (Dreht nach oben)"
            order_type_sw = "Stop-Buy über Tages-/Vortageshoch"
            entry_sw = round(max(high_eur, prev_high_eur) * 1.002, 2)
        else:
            status_sw = "🟡 In Pullback-Zone (Bestätigung abwarten)"
            order_type_sw = "Stop-Buy über Tages-/Vortageshoch"
            entry_sw = round(max(high_eur, prev_high_eur) * 1.002, 2)

        raw_stop_sw = min(low_10_eur * 0.993, entry_sw - atr_swing_mult * atr_eur)
        min_risk_sw = max(0.85 * atr_eur, entry_sw * 0.018)
        max_risk_sw = max(2.6 * atr_eur, entry_sw * 0.11)
        risk_sw = float(np.clip(entry_sw - raw_stop_sw, min_risk_sw, max_risk_sw))
        stop_sw = round(max(0.01, entry_sw - risk_sw), 2)
        risk_sw = round(entry_sw - stop_sw, 2)

        target1_sw = round(max(min(high_60_eur * 0.995, entry_sw + 2.0 * risk_sw), entry_sw + 1.5 * risk_sw), 2)
        target2_sw = round(entry_sw + crv_target * risk_sw, 2)
        if target2_sw <= target1_sw * 1.01:
            target2_sw = round(target1_sw + 0.75 * risk_sw, 2)

        sc_sw = 45
        if weekly_trend_ok:
            sc_sw += 15
        if weekly_higher_low:
            sc_sw += 8
        if is_green_rev:
            sc_sw += 14
        elif is_turning_up:
            sc_sw += 7
        if 40.0 <= rsi <= 54.0:
            sc_sw += 10
        elif 35.0 <= rsi < 40.0 or 54.0 < rsi <= 58.0:
            sc_sw += 5
        if vol_ratio >= 1.1:
            sc_sw += 5
        if 2.0 <= (risk_sw / entry_sw) * 100.0 <= 6.5:
            sc_sw += 5
        sc_sw = int(np.clip(sc_sw, 0, 100))

        swing_cand = {
            "strategie": "🔵 Swing (Pullback)",
            "strat_key": "swing",
            "status": status_sw,
            "order_type": order_type_sw,
            "score": sc_sw,
            "entry_eur": entry_sw,
            "stop_eur": stop_sw,
            "risk_per_share_eur": risk_sw,
            "stop_dist_pct": round(((stop_sw / entry_sw) - 1.0) * 100.0, 2),
            "target1_eur": target1_sw,
            "target2_eur": target2_sw,
            "crv": round((target2_sw - entry_sw) / risk_sw, 2) if risk_sw > 0 else crv_target,
            "exit_rule": (
                f"50 % Teilverkauf bei {fmt_de(target1_sw)} €, Stop für Rest auf Einstand "
                f"({fmt_de(entry_sw)} €), Ziel 2: {fmt_de(target2_sw)} €"
            ),
            "setup_reason": (
                f"Geordneter Rücksetzer im intakten Wochen-Aufwärtstrend nahe EMA 20 ({fmt_de(ema20_eur)} €) / "
                f"GD 50 ({fmt_de(sma50_eur)} €) bei abgekühltem RSI ({fmt_de(rsi, 1)})."
            ),
        }

    trend_ok = bool(
        base_trend_ok
        and close_eur > sma50_eur
        and close_eur >= ema20_eur * 0.995
        and dist_breakout_pct >= -3.0
        and 50.0 <= rsi <= 78.0
    )

    trend_cand = None
    if trend_ok:
        is_breakout_now = close_eur >= prior_high_n_eur * 0.998
        if is_breakout_now and vol_ratio >= 1.15:
            status_tr = "🟢 Ausbruch aktiv (starkes Volumen)"
            order_type_tr = "Limit / Stop-Buy an Ausbruchsmarke"
            entry_tr = round(max(close_eur, prior_high_n_eur) * 1.001, 2)
        elif is_breakout_now:
            status_tr = "🟢 Ausbruch aktiv (Volumen prüfen)"
            order_type_tr = "Limit / Stop-Buy an Ausbruchsmarke"
            entry_tr = round(max(close_eur, prior_high_n_eur) * 1.001, 2)
        else:
            status_tr = f"🟡 Kurz vor {lb}T-Ausbruch ({fmt_de(dist_breakout_pct, 1)} %)"
            order_type_tr = f"Stop-Buy über {lb}-Tage-Hoch"
            entry_tr = round(prior_high_n_eur * 1.002, 2)

        raw_stop_tr = min(entry_tr - atr_trend_mult * atr_eur, low_10_eur * 0.995)
        min_risk_tr = max(1.25 * atr_eur, entry_tr * 0.03)
        max_risk_tr = max(3.2 * atr_eur, entry_tr * 0.14)
        risk_tr = float(np.clip(entry_tr - raw_stop_tr, min_risk_tr, max_risk_tr))
        stop_tr = round(max(0.01, entry_tr - risk_tr), 2)
        risk_tr = round(entry_tr - stop_tr, 2)

        orient_2r = round(entry_tr + 2.0 * risk_tr, 2)
        orient_3r = round(entry_tr + 3.0 * risk_tr, 2)

        sc_tr = 45
        if weekly_trend_ok:
            sc_tr += 15
        if weekly_higher_low:
            sc_tr += 7
        if is_breakout_now:
            sc_tr += 13
        else:
            sc_tr += 6
        if vol_ratio >= 1.35:
            sc_tr += 12
        elif vol_ratio >= 1.05:
            sc_tr += 6
        if 54.0 <= rsi <= 68.0:
            sc_tr += 8
        sc_tr = int(np.clip(sc_tr, 0, 100))

        trend_cand = {
            "strategie": "🚀 Trendfolge (Ausbruch)",
            "strat_key": "trend",
            "status": status_tr,
            "order_type": order_type_tr,
            "score": sc_tr,
            "entry_eur": entry_tr,
            "stop_eur": stop_tr,
            "risk_per_share_eur": risk_tr,
            "stop_dist_pct": round(((stop_tr / entry_tr) - 1.0) * 100.0, 2),
            "target1_eur": orient_2r,
            "target2_eur": orient_3r,
            "crv": 3.0,
            "exit_rule": (
                f"Offen nach oben · Trailing-Stop bei Tagesschluss unter GD 50 ({fmt_de(sma50_eur)} €) "
                f"oder neuem Zwischentief (Orientierung 2R: {fmt_de(orient_2r)} € / 3R: {fmt_de(orient_3r)} €)"
            ),
            "setup_reason": (
                f"Starker Wochen- & Tagestrend über GD 50/200 nahe/über {lb}-Tage-Hoch "
                f"({fmt_de(prior_high_n_eur)} €) bei Volumen {fmt_de(vol_ratio, 2)}× 20T-Ø."
            ),
        }

    chosen = None
    if swing_cand and trend_cand:
        chosen = trend_cand if trend_cand["score"] >= swing_cand["score"] else swing_cand
    elif swing_cand:
        chosen = swing_cand
    elif trend_cand:
        chosen = trend_cand

    return {
        "has_setup": chosen is not None,
        "weekly_trend_ok": weekly_trend_ok,
        "daily_trend_ok": daily_trend_ok,
        "close_eur": round(close_eur, 2),
        "chg_1d": round(chg_1d, 2),
        "ema20_eur": round(ema20_eur, 2),
        "sma50_eur": round(sma50_eur, 2),
        "sma200_eur": round(sma200_eur, 2),
        "w_sma40_eur": round(w_sma40 * fx_to_eur, 2),
        "atr_eur": round(atr_eur, 2),
        "atr_pct": round(atr_pct, 2),
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_ratio, 2),
        "prior_high_n_eur": round(prior_high_n_eur, 2),
        "high_60_eur": round(high_60_eur, 2),
        "high_252_eur": round(high_252_eur, 2),
        "low_10_eur": round(low_10_eur, 2),
        "low_20_eur": round(low_20_eur, 2),
        "dist_sma200_pct": round(dist_sma200_pct, 1),
        "setup": chosen,
    }


@st.cache_data(ttl=900, show_spinner=False)
def run_parallel_swing_trend_scan(
    tickers_tuple: Tuple[str, ...],
    fx_rates: Dict[str, float],
    atr_swing_mult: float = 1.5,
    atr_trend_mult: float = 2.0,
    crv_target: float = 2.5,
    breakout_lookback: int = 20,
    require_weekly_trend: bool = True,
) -> dict:
    """Scans tickers in parallel for active Swing-Trading and Trendfolge setups in EUR."""

    def _scan_one(ticker: str) -> Optional[dict]:
        df_s = _download_history_plain(ticker, period="2y", interval="1d")
        if df_s.empty or len(df_s) < 210:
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

        orig_ccy, fx_eur = resolve_currency_and_fx(ticker, info_local if info_local else None, rates=fx_rates)
        ev = evaluate_swing_trend_setup(
            df_s,
            fx_to_eur=fx_eur,
            atr_swing_mult=atr_swing_mult,
            atr_trend_mult=atr_trend_mult,
            crv_target=crv_target,
            breakout_lookback=breakout_lookback,
            require_weekly_trend=require_weekly_trend,
        )
        if ev is None:
            return None

        return {
            "ticker": ticker,
            "name": name,
            "region": region,
            "sector": sector,
            "orig_ccy": orig_ccy,
            "fx_eur": fx_eur,
            **ev,
        }

    all_items: List[dict] = []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(_scan_one, t) for t in tickers_tuple]
        for fut in as_completed(futures):
            try:
                item = fut.result()
                if item is not None:
                    all_items.append(item)
            except Exception:
                continue

    total_scanned = len(all_items)
    weekly_ok_cnt = sum(1 for x in all_items if x["weekly_trend_ok"])
    filtered_out_cnt = total_scanned - weekly_ok_cnt

    rows = []
    for x in all_items:
        if not x["has_setup"] or x["setup"] is None:
            continue
        s = x["setup"]
        rows.append(
            {
                "Unternehmen": x["name"],
                "Ticker": x["ticker"],
                "Region": x["region"],
                "Sektor": x["sector"],
                "Währung": x["orig_ccy"],
                "Strategie": s["strategie"],
                "Status": s["status"],
                "Score": s["score"],
                "Kurs (€)": x["close_eur"],
                "1T (%)": x["chg_1d"],
                "Einstieg (€)": s["entry_eur"],
                "Stop-Loss (€)": s["stop_eur"],
                "Stop-Abstand (%)": s["stop_dist_pct"],
                "Risiko/Aktie (€)": s["risk_per_share_eur"],
                "Ziel 1 (€)": s["target1_eur"],
                "Ziel 2 / 3R (€)": s["target2_eur"],
                "CRV": s["crv"],
                "RSI (14)": x["rsi"],
                "Volumen (×Ø)": x["vol_ratio"],
                "ATR (€)": x["atr_eur"],
                "EMA 20 (€)": x["ema20_eur"],
                "GD 50 (€)": x["sma50_eur"],
                "GD 200 (€)": x["sma200_eur"],
                "_strat_key": s["strat_key"],
                "_order_type": s["order_type"],
                "_exit_rule": s["exit_rule"],
                "_setup_reason": s["setup_reason"],
                "_weekly_ok": x["weekly_trend_ok"],
                "_w_sma40_eur": x["w_sma40_eur"],
                "_prior_high_n_eur": x["prior_high_n_eur"],
            }
        )

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values(by=["Score", "Volumen (×Ø)"], ascending=[False, False]).reset_index(drop=True)

    return {
        "df": df_out,
        "total_scanned": total_scanned,
        "weekly_ok_cnt": weekly_ok_cnt,
        "filtered_out_cnt": filtered_out_cnt,
    }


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


def extract_recent_buy_signals(
    df_ind: pd.DataFrame,
    fx_to_eur: float,
    max_calendar_days: int = 365,
) -> List[dict]:
    """
    Scans historical indicator DataFrame for technical Buy Signals & Golden Cross events
    within the last `max_calendar_days` calendar days (relative to the latest bar).
    Signal categories:
      - 'golden_cross': ⭐ Golden Cross (GD 50 kreuzt über GD 200)
      - 'turnaround':   🔄 TFA-Turnaround-Kauf / ⚡ RSI-Swing-Kauf (<32 -> >=32)
      - 'trend':        📈 MACD-Kaufsignal (über GD 200) / 🚀 GD-50-Ausbruch (über GD 200)
    Returns list of dicts sorted newest-first.
    """
    if df_ind is None or df_ind.empty or len(df_ind) < 30:
        return []

    d = df_ind.copy()
    close_eur_s = d["Close"] * fx_to_eur
    high_252_s = d["Close"].rolling(252, min_periods=60).max()

    last_dt = d.index[-1]
    last_close_eur = float(close_eur_s.iloc[-1])
    sma50_now = float(d["SMA50"].iloc[-1]) if pd.notna(d["SMA50"].iloc[-1]) else np.nan
    sma200_now = float(d["SMA200"].iloc[-1]) if pd.notna(d["SMA200"].iloc[-1]) else np.nan
    gc_still_intact = bool(pd.notna(sma50_now) and pd.notna(sma200_now) and sma50_now > sma200_now)

    cutoff_dt = last_dt - pd.Timedelta(days=max_calendar_days)
    events: List[dict] = []

    for i in range(1, len(d)):
        dt_cur = d.index[i]
        if dt_cur < cutoff_dt:
            continue

        row = d.iloc[i]
        prev = d.iloc[i - 1]
        px_nat = float(row["Close"])
        px_eur = float(close_eur_s.iloc[i])
        days_ago = int((last_dt - dt_cur).days)
        date_str = dt_cur.strftime("%d.%m.%Y")
        perf_since = ((last_close_eur / px_eur) - 1.0) * 100.0 if px_eur > 0 else 0.0

        def _add_event(sig_type: str, category: str, intact: bool = True) -> None:
            events.append(
                {
                    "type": sig_type,
                    "category": category,
                    "days_ago": days_ago,
                    "date_str": date_str,
                    "price_eur": round(px_eur, 2),
                    "perf_pct": round(perf_since, 2),
                    "intact": intact,
                }
            )

        # 1. ⭐ Golden Cross (GD 50 kreuzt über GD 200)
        if (
            pd.notna(row["SMA50"])
            and pd.notna(row["SMA200"])
            and pd.notna(prev["SMA50"])
            and pd.notna(prev["SMA200"])
        ):
            if (prev["SMA50"] <= prev["SMA200"]) and (row["SMA50"] > row["SMA200"]):
                _add_event("⭐ Golden Cross", "golden_cross", intact=gc_still_intact)

        # 2. 🔄 TFA-Turnaround-Kauf (wie im Backtesting)
        h252 = high_252_s.iloc[i]
        if pd.notna(row["RSI14"]) and pd.notna(row["SMA20"]) and pd.notna(prev["SMA20"]) and pd.notna(h252) and h252 > 0:
            dd = ((px_nat / float(h252)) - 1.0) * 100.0
            if (dd <= -20.0) and (float(row["RSI14"]) < 42.0) and (px_nat > float(row["SMA20"])) and (float(prev["Close"]) <= float(prev["SMA20"])):
                _add_event("🔄 TFA-Turnaround", "turnaround", intact=(last_close_eur >= px_eur * 0.92))

        # 3. ⚡ RSI-Swing-Kauf (aus überverkauft < 32 zurück über 32)
        if pd.notna(row["RSI14"]) and pd.notna(prev["RSI14"]):
            if (float(prev["RSI14"]) < 32.0) and (float(row["RSI14"]) >= 32.0):
                _add_event("⚡ RSI-Swing", "turnaround", intact=(last_close_eur >= px_eur * 0.92))

        # 4. 📈 MACD-Kaufsignal (MACD kreuzt über Signal bei Kurs > GD 200)
        if (
            pd.notna(row["MACD"])
            and pd.notna(row["MACD_SIGNAL"])
            and pd.notna(prev["MACD"])
            and pd.notna(prev["MACD_SIGNAL"])
            and pd.notna(row["SMA200"])
        ):
            if (float(prev["MACD"]) <= float(prev["MACD_SIGNAL"])) and (float(row["MACD"]) > float(row["MACD_SIGNAL"])) and (px_nat > float(row["SMA200"])):
                _add_event("📈 MACD-Kauf", "trend", intact=(last_close_eur >= float(d["SMA200"].iloc[-1]) * fx_to_eur if pd.notna(d["SMA200"].iloc[-1]) else True))

        # 5. 🚀 GD-50-Ausbruch (Kurs kreuzt über GD 50 im Aufwärtstrend über GD 200)
        if pd.notna(row["SMA50"]) and pd.notna(prev["SMA50"]) and pd.notna(row["SMA200"]):
            if (float(prev["Close"]) <= float(prev["SMA50"])) and (px_nat > float(row["SMA50"])) and (px_nat > float(row["SMA200"])):
                _add_event("🚀 GD-50-Ausbruch", "trend", intact=(last_close_eur >= float(d["SMA50"].iloc[-1]) * fx_to_eur if pd.notna(d["SMA50"].iloc[-1]) else True))

    # Sort newest first (smallest days_ago); on same day prioritize Golden Cross
    prio = {"golden_cross": 0, "turnaround": 1, "trend": 2}
    events.sort(key=lambda e: (e["days_ago"], prio.get(e["category"], 9)))
    return events


def filter_scan_by_signals(
    df_scan: pd.DataFrame,
    signal_mode: str,
    max_days: int,
    only_intact_gc: bool = False,
) -> pd.DataFrame:
    """
    Filters `df_scan` for stocks with matching Buy Signals or Golden Cross events
    within `max_days` calendar days and enriches each row with exact signal details.
    """
    if df_scan is None or df_scan.empty:
        return pd.DataFrame()

    mode_cats = {
        "🟢 Alle Kaufsignale": {"golden_cross", "turnaround", "trend"},
        "⭐ Nur Golden Cross": {"golden_cross"},
        "🔄 Nur Turnaround-Signale (TFA & RSI)": {"turnaround"},
        "📈 Nur Trend-Kaufsignale (MACD & GD 50)": {"trend"},
    }
    allowed = mode_cats.get(signal_mode)
    if allowed is None:
        return df_scan.copy()

    matched_rows = []
    for _, row in df_scan.iterrows():
        evs = row.get("_signals") or []
        valid = [
            e
            for e in evs
            if (e["category"] in allowed)
            and (e["days_ago"] <= max_days)
            and (not only_intact_gc or e["category"] != "golden_cross" or e["intact"])
        ]
        if not valid:
            continue

        # Bei "Alle Kaufsignale": Wenn im Zeitraum ein Golden Cross dabei ist, das neueste Signal anzeigen
        # und alle gefundenen Signale kompakt listen
        newest = valid[0]
        unique_types = list(dict.fromkeys(e["type"] for e in valid))
        gc_in_window = next((e for e in valid if e["category"] == "golden_cross"), None)

        row_dict = row.to_dict()
        row_dict["Signal-Typ"] = newest["type"]
        row_dict["Alle Signale im Zeitraum"] = ", ".join(unique_types)
        row_dict["Signal-Datum"] = newest["date_str"]
        row_dict["Vor (Tagen)"] = int(newest["days_ago"])
        row_dict["Kurs bei Signal (€)"] = newest["price_eur"]
        row_dict["Seit Signal (%)"] = newest["perf_pct"]
        row_dict["GC-Status"] = (
            ("🟢 Aktiv (GD50 > GD200)" if gc_in_window["intact"] else "🟡 Später gekreuzt")
            if gc_in_window
            else "—"
        )
        matched_rows.append(row_dict)

    if not matched_rows:
        return pd.DataFrame()

    out = pd.DataFrame(matched_rows).sort_values(
        by=["Vor (Tagen)", "Trend-Score", "TFA-Score"],
        ascending=[True, False, False],
    )
    return out.reset_index(drop=True)


@st.cache_data(ttl=900, show_spinner=False)
def run_parallel_stock_scan(
    tickers_tuple: Tuple[str, ...],
    fx_rates: Dict[str, float],
) -> pd.DataFrame:
    """
    Scans a batch of tickers in parallel using threads (2y history so GD 200 & Golden Cross
    can be detected across up to 1 full year!) and returns a EUR DataFrame.
    """

    def _scan_one(ticker: str) -> Optional[dict]:
        # 2y abrufen, damit GD 200 für Golden-Cross-Signale bis zu 12 Monate rückwirkend verfügbar ist
        df_s = _download_history_plain(ticker, period="2y", interval="1d")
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
        dist_sma200 = ((res["close_eur"] / res["sma200"]) - 1.0) * 100.0 if res["sma200"] > 0 else 0.0

        signals = extract_recent_buy_signals(res["df"], fx_eur, max_calendar_days=365)
        latest_sig = signals[0] if signals else None
        latest_gc = next((e for e in signals if e["category"] == "golden_cross"), None)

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
            "Abstand GD 200 (%)": round(dist_sma200, 1),
            "Abstand 52W-Hoch (%)": round(res["dist_52w_high"], 1),
            "Letztes Signal": f"{latest_sig['type']} ({latest_sig['date_str']})" if latest_sig else "—",
            "Letztes Golden Cross": f"⭐ {latest_gc['date_str']}" if latest_gc else "—",
            "Einstiegszone (EUR)": f"{fmt_de(res['entry_low'])} – {fmt_de(res['entry_high'])} €",
            "Kursziel 1 (EUR)": round(res["target_1"], 2),
            "Begründung": res["verdict"],
            "_signals": signals,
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
# 3B. PANIK-WELLE, QUALITÄTS-FILTER (3 FRAGEN), S&P GD200 SEIT 1950 & BTC PANIK
# ==============================================================================
def evaluate_quality_and_panic(df: pd.DataFrame, info: dict, fx_to_eur: float) -> dict:
    """
    Evaluates a stock on the 'Panik ist der Rabatt – aber nur auf Qualität' framework:
    1. 3 Quality Questions: Umsatzwachstum, Gewinnwachstum, Operative Marge / ROE (+ Cash-Polster)
    2. Distance to 200-day SMA (GD 200) & 52W high
    3. Volume anomaly check: Echter Schaden vs. dünne Panik (23h-Nachthandel-Schutz)
    """
    d = add_technical_indicators(df)
    last = d.iloc[-1]
    prev = d.iloc[-2] if len(d) >= 2 else last
    p5 = d.iloc[-6] if len(d) >= 6 else prev

    close_nat = float(last["Close"])
    close_eur = close_nat * fx_to_eur
    sma200_nat = float(last["SMA200"]) if pd.notna(last["SMA200"]) else close_nat
    sma200_eur = sma200_nat * fx_to_eur
    dist_sma200_pct = ((close_nat / sma200_nat) - 1.0) * 100.0 if sma200_nat > 0 else 0.0

    high_52w_nat = float(d["High"].tail(252).max())
    dist_52w_pct = ((close_nat / high_52w_nat) - 1.0) * 100.0 if high_52w_nat > 0 else 0.0
    rsi = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0

    chg_1d = ((close_nat / float(prev["Close"])) - 1.0) * 100.0 if float(prev["Close"]) > 0 else 0.0
    chg_5d = ((close_nat / float(p5["Close"])) - 1.0) * 100.0 if float(p5["Close"]) > 0 else 0.0

    # Fundamentaldaten aus yfinance .info (sauber abgesichert gegen None/NaN)
    def _clean_pct(key: str) -> Optional[float]:
        v = info.get(key)
        if isinstance(v, (int, float)) and not np.isnan(v) and np.isfinite(v):
            return float(v) * 100.0
        return None

    rev_g = _clean_pct("revenueGrowth")
    earn_g = _clean_pct("earningsGrowth")
    if earn_g is None:
        earn_g = _clean_pct("earningsQuarterlyGrowth")
    op_margin = _clean_pct("operatingMargins")
    roe = _clean_pct("returnOnEquity")

    total_cash = info.get("totalCash")
    total_debt = info.get("totalDebt")
    fcf = info.get("freeCashflow")
    cash_eur_bn = (float(total_cash) * fx_to_eur / 1e9) if isinstance(total_cash, (int, float)) and not np.isnan(total_cash) else None
    debt_eur_bn = (float(total_debt) * fx_to_eur / 1e9) if isinstance(total_debt, (int, float)) and not np.isnan(total_debt) else None
    fcf_eur_bn = (float(fcf) * fx_to_eur / 1e9) if isinstance(fcf, (int, float)) and not np.isnan(fcf) else None

    # Punktevergabe 3-Fragen-Qualitätscheck (0 - 100)
    q_points = 0.0
    q_max = 0.0

    # Frage 1: Wächst der Umsatz? (30 Pkt.)
    if rev_g is not None:
        q_max += 30.0
        if rev_g >= 8.0:
            q_points += 30.0
            q1_icon, q1_txt = "✅", f"+{fmt_de(rev_g, 1)} % (Stark)"
        elif rev_g >= 2.0:
            q_points += 20.0
            q1_icon, q1_txt = "🟡", f"+{fmt_de(rev_g, 1)} % (Moderat)"
        else:
            q_points += 5.0
            q1_icon, q1_txt = "🔴", f"{fmt_signed_de(rev_g, 1, ' %')} (Schwach)"
    else:
        q1_icon, q1_txt = "⚪", "Keine Angabe"

    # Frage 2: Wächst der Gewinn? (30 Pkt.)
    if earn_g is not None:
        q_max += 30.0
        if earn_g >= 10.0:
            q_points += 30.0
            q2_icon, q2_txt = "✅", f"+{fmt_de(earn_g, 1)} % (Stark)"
        elif earn_g >= 0.0:
            q_points += 18.0
            q2_icon, q2_txt = "🟡", f"+{fmt_de(earn_g, 1)} % (Stabil)"
        else:
            q_points += 4.0
            q2_icon, q2_txt = "🔴", f"{fmt_signed_de(earn_g, 1, ' %')} (Rückläufig)"
    else:
        q2_icon, q2_txt = "⚪", "Keine Angabe"

    # Frage 3: Hohe operative Marge & Kapitalrendite? (30 Pkt.)
    if op_margin is not None or roe is not None:
        q_max += 30.0
        m_val = op_margin if op_margin is not None else -999.0
        r_val = roe if roe is not None else -999.0
        if m_val >= 18.0 or (m_val >= 12.0 and r_val >= 15.0):
            q_points += 30.0
            q3_icon = "✅"
        elif m_val >= 8.0 or r_val >= 10.0:
            q_points += 18.0
            q3_icon = "🟡"
        else:
            q_points += 4.0
            q3_icon = "🔴"
        m_str = f"{fmt_de(op_margin, 1)} % Marge" if op_margin is not None else "—"
        r_str = f" · ROE {fmt_de(roe, 1)} %" if roe is not None else ""
        q3_txt = f"{m_str}{r_str}"
    else:
        q3_icon, q3_txt = "⚪", "Keine Angabe"

    # Bonus Bilanz / Cash-Polster (10 Pkt.)
    if cash_eur_bn is not None or fcf_eur_bn is not None:
        q_max += 10.0
        if cash_eur_bn is not None and debt_eur_bn is not None and cash_eur_bn >= debt_eur_bn * 0.5:
            q_points += 10.0
            cash_icon = "✅"
        elif fcf_eur_bn is not None and fcf_eur_bn > 0:
            q_points += 7.0
            cash_icon = "🟡"
        else:
            q_points += 2.0
            cash_icon = "🔴"
        c_part = f"{fmt_de(cash_eur_bn, 1)} Mrd. € Cash" if cash_eur_bn is not None else "—"
        d_part = f" / {fmt_de(debt_eur_bn, 1)} Mrd. € Schulden" if debt_eur_bn is not None else ""
        cash_txt = f"{c_part}{d_part}"
    else:
        cash_icon, cash_txt = "⚪", "Keine Bilanzdaten"

    quality_score = int(round((q_points / q_max) * 100.0)) if q_max > 0 else 50
    has_fundamentals = q_max >= 30.0

    if not has_fundamentals:
        q_label, q_badge = "⚪ Keine Fundamentaldaten", "badge-blue"
    elif quality_score >= 75:
        q_label, q_badge = "🟢 Top-Qualität", "badge-green"
    elif quality_score >= 52:
        q_label, q_badge = "🟡 Solide Qualität", "badge-yellow"
    else:
        q_label, q_badge = "🔴 Schwache Qualität", "badge-red"

    # Volumen-Anomalie-Check: Echter Schaden vs. dünne Panik (23h-Börsen-Schutz)
    vol_series = d["Volume"].fillna(0) if "Volume" in d.columns else pd.Series([0.0])
    vol_today = float(vol_series.iloc[-1]) if len(vol_series) > 0 else 0.0
    vol_avg20 = float(vol_series.tail(20).mean()) if len(vol_series) > 0 else 0.0
    vol_ratio = (vol_today / vol_avg20) if vol_avg20 > 0 else 1.0

    is_drop = (chg_1d <= -2.0) or (chg_5d <= -5.0)
    if is_drop and vol_ratio >= 1.45:
        vol_panic_status = "🔴 Echter Verkaufsdruck (Hohes Volumen)"
        vol_panic_badge = "badge-red"
        vol_panic_note = (
            f"Rückgang ({fmt_signed_de(chg_1d, 1, ' %')} 1T / {fmt_signed_de(chg_5d, 1, ' %')} 5T) bei "
            f"{fmt_de(vol_ratio, 2)}× normalem Volumen: Große Adressen verkaufen aktiv – Nachrichten prüfen, nicht blind sofort kaufen!"
        )
    elif is_drop and vol_ratio < 0.85:
        vol_panic_status = "🟡 Dünnes Volumen (Panik / Illiquide)"
        vol_panic_badge = "badge-yellow"
        vol_panic_note = (
            f"Kursrückgang bei dünnem Volumen ({fmt_de(vol_ratio, 2)}× Ø): Typisch für nervöse Übertreibungen "
            "oder dünnen Handel (z. B. 23h-Nachthandel). Ruhe bewahren und auf reguläre US/Xetra-Schlusskurse achten."
        )
    elif is_drop:
        vol_panic_status = "🟡 Geordneter Rücksetzer"
        vol_panic_badge = "badge-yellow"
        vol_panic_note = (
            f"Rücksetzer ({fmt_signed_de(chg_5d, 1, ' %')} 5T) bei normalem Volumen ({fmt_de(vol_ratio, 2)}× Ø) – "
            "keine panikartige Kapitulation, sondern normale Konsolidierung."
        )
    else:
        vol_panic_status = "🟢 Kein akuter Panik-Abverkauf"
        vol_panic_badge = "badge-green"
        vol_panic_note = (
            f"Kurs stabil ({fmt_signed_de(chg_1d, 1, ' %')} 1T · Volumen {fmt_de(vol_ratio, 2)}× Ø). "
            "Keine außergewöhnliche Verkaufs-Panik erkennbar."
        )

    # Panik-Rabatt-Score (0 - 100): Kombiniert Rabatt nahe/unter GD 200 + 52W-Hoch-Abschlag + RSI
    disc_pts = 0
    if dist_sma200_pct <= -10.0:
        disc_pts += 45
    elif dist_sma200_pct <= 0.0:
        disc_pts += 35
    elif dist_sma200_pct <= 4.0:
        disc_pts += 22
    elif dist_sma200_pct <= 10.0:
        disc_pts += 10

    if dist_52w_pct <= -25.0:
        disc_pts += 35
    elif dist_52w_pct <= -15.0:
        disc_pts += 25
    elif dist_52w_pct <= -8.0:
        disc_pts += 15

    if rsi <= 35:
        disc_pts += 20
    elif rsi <= 46:
        disc_pts += 12
    discount_score = int(np.clip(disc_pts, 0, 100))

    # Kombiniertes Urteil: "Panik ist der Rabatt – aber nur auf Qualität!"
    if has_fundamentals and quality_score >= 70 and dist_sma200_pct <= 2.0 and dist_52w_pct <= -12.0:
        combo_verdict = "🦊 Top-Qualität im Panik-Rabatt (GD-200-Chance)"
        combo_badge = "badge-green"
        combo_detail = (
            f"Starkes Geschäftsmodell (Qualität {quality_score}/100) handelt {fmt_signed_de(dist_sma200_pct, 1, ' %')} "
            f"zur 200-Tage-Linie ({fmt_de(sma200_eur)} €) und {fmt_de(dist_52w_pct, 1, ' %')} unter 52W-Hoch. "
            "Genau das Muster, bei dem langfristige Staffelkäufe historisch lohnen."
        )
    elif has_fundamentals and quality_score >= 65 and dist_sma200_pct <= 8.0 and dist_52w_pct <= -8.0:
        combo_verdict = "🟢 Qualität im Rücksetzer – Marke beobachten"
        combo_badge = "badge-green"
        combo_detail = (
            f"Hohe Qualität ({quality_score}/100) mit erstem Rabatt ({fmt_de(dist_52w_pct, 1, ' %')} vom Hoch). "
            f"Wichtige Ziel-Kaufmarke nahe der 200-Tage-Linie bei {fmt_de(sma200_eur)} € im Blick behalten."
        )
    elif has_fundamentals and quality_score >= 65:
        combo_verdict = "🔵 Top-Qualität – aktuell ohne Panik-Rabatt"
        combo_badge = "badge-blue"
        combo_detail = (
            f"Starkes Unternehmen ({quality_score}/100), notiert aber {fmt_signed_de(dist_sma200_pct, 1, ' %')} "
            "über der GD 200. Kein Rabatt-Einstieg – lieber auf die nächste Marktkorrektur warten."
        )
    elif has_fundamentals and quality_score < 50 and dist_52w_pct <= -15.0:
        combo_verdict = "🔴 Vorsicht: Billig, aber schwache Qualität!"
        combo_badge = "badge-red"
        combo_detail = (
            f"Trotz {fmt_de(dist_52w_pct, 1, ' %')} Abschlag überzeugt die fundamentale Qualität ({quality_score}/100) "
            "nicht (schwaches Wachstum oder niedrige Marge). Panik-Rabatt gilt nur für Qualitätsfirmen – Finger weg!"
        )
    else:
        combo_verdict = "🟡 Gemischt / Beobachten"
        combo_badge = "badge-yellow"
        combo_detail = (
            f"Qualität {quality_score}/100, Abstand zur GD 200: {fmt_signed_de(dist_sma200_pct, 1, ' %')}. "
            "Kein eindeutiger Qualitäts-Panik-Rabatt."
        )

    return {
        "has_fundamentals": has_fundamentals,
        "quality_score": quality_score,
        "q_label": q_label,
        "q_badge": q_badge,
        "discount_score": discount_score,
        "dist_sma200_pct": dist_sma200_pct,
        "sma200_eur": sma200_eur,
        "dist_52w_pct": dist_52w_pct,
        "rev_g": rev_g,
        "earn_g": earn_g,
        "op_margin": op_margin,
        "roe": roe,
        "q1_icon": q1_icon,
        "q1_txt": q1_txt,
        "q2_icon": q2_icon,
        "q2_txt": q2_txt,
        "q3_icon": q3_icon,
        "q3_txt": q3_txt,
        "cash_icon": cash_icon,
        "cash_txt": cash_txt,
        "vol_ratio": vol_ratio,
        "vol_panic_status": vol_panic_status,
        "vol_panic_badge": vol_panic_badge,
        "vol_panic_note": vol_panic_note,
        "combo_verdict": combo_verdict,
        "combo_badge": combo_badge,
        "combo_detail": combo_detail,
    }


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_fundamentals_batch(tickers_tuple: Tuple[str, ...]) -> Dict[str, dict]:
    """Fetches yfinance .info fundamentals in parallel for pre-filtered scanner candidates."""

    def _one_info(t: str) -> Tuple[str, dict]:
        try:
            raw = yf.Ticker(t).info
            return t, raw if isinstance(raw, dict) else {}
        except Exception:
            return t, {}

    out: Dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_one_info, t) for t in tickers_tuple]
        for f in as_completed(futs):
            try:
                tk, inf = f.result()
                out[tk] = inf
            except Exception:
                continue
    return out


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_panic_wave_bundle() -> dict:
    """Loads 5y daily data for S&P 500 (^GSPC), VIX (^VIX), and 3M VIX (^VIX3M) in parallel."""
    tickers = {"SPX": "^GSPC", "VIX": "^VIX", "VIX3M": "^VIX3M"}
    out: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_download_history_plain, tk, "5y", "1d"): k for k, tk in tickers.items()}
        for f in as_completed(futs):
            k = futs[f]
            try:
                out[k] = f.result()
            except Exception:
                out[k] = pd.DataFrame()
    return out


def compute_panic_wave(bundle: dict) -> dict:
    """
    Computes a daily 0–100 Market Panic Wave (Panik-Welle) from VIX, VIX/VIX3M term structure,
    S&P 500 distance to GD 200, and S&P 500 drawdown from 52W high, plus current wave phase.
    """
    df_spx = bundle.get("SPX", pd.DataFrame())
    df_vix = bundle.get("VIX", pd.DataFrame())
    df_vix3m = bundle.get("VIX3M", pd.DataFrame())

    if df_spx.empty or df_vix.empty:
        return {"ok": False}

    spx = df_spx["Close"].rename("SPX")
    spx_h = df_spx["High"].rename("SPX_HIGH")
    vix = df_vix["Close"].rename("VIX")

    parts = [spx, spx_h, vix]
    has_vix3m = not df_vix3m.empty
    if has_vix3m:
        parts.append(df_vix3m["Close"].rename("VIX3M"))

    df = pd.concat(parts, axis=1).sort_index()
    df["SPX"] = df["SPX"].ffill()
    df["SPX_HIGH"] = df["SPX_HIGH"].ffill()
    df["VIX"] = df["VIX"].ffill()
    if has_vix3m:
        df["VIX3M"] = df["VIX3M"].ffill()
    df = df.dropna(subset=["SPX", "VIX"]).copy()

    if len(df) < 60:
        return {"ok": False}

    df["SMA200"] = df["SPX"].rolling(200, min_periods=50).mean()
    df["DIST_SMA200"] = ((df["SPX"] / df["SMA200"]) - 1.0) * 100.0
    df["HIGH_52W"] = df["SPX_HIGH"].rolling(252, min_periods=40).max()
    df["DD_52W"] = ((df["SPX"] / df["HIGH_52W"]) - 1.0) * 100.0

    # 4 Komponenten (je 0-100)
    vix_score = np.clip(((df["VIX"] - 12.0) / (40.0 - 12.0)) * 100.0, 0.0, 100.0)
    if has_vix3m and "VIX3M" in df.columns and not df["VIX3M"].dropna().empty:
        df["VIX_RATIO"] = df["VIX"] / df["VIX3M"].replace(0, np.nan)
        term_score = np.clip(((df["VIX_RATIO"].fillna(0.92) - 0.84) / (1.12 - 0.84)) * 100.0, 0.0, 100.0)
    else:
        df["VIX_RATIO"] = np.nan
        term_score = vix_score

    gd200_score = np.clip(((6.0 - df["DIST_SMA200"].fillna(0.0)) / 18.0) * 100.0, 0.0, 100.0)
    dd_score = np.clip(((-df["DD_52W"].fillna(0.0)) / 22.0) * 100.0, 0.0, 100.0)

    df["PANIC_RAW"] = (0.45 * vix_score + 0.20 * term_score + 0.20 * gd200_score + 0.15 * dd_score).round(1)
    df["PANIC_WAVE"] = df["PANIC_RAW"].ewm(span=4, adjust=False).mean().round(1)

    cur_wave = float(df["PANIC_WAVE"].iloc[-1])
    cur_raw = float(df["PANIC_RAW"].iloc[-1])
    prev_5d = float(df["PANIC_WAVE"].iloc[-6]) if len(df) >= 6 else cur_wave
    delta_5d = cur_wave - prev_5d
    peak_15d = float(df["PANIC_WAVE"].tail(15).max())
    peak_60d = float(df["PANIC_WAVE"].tail(60).max())

    cur_vix = float(df["VIX"].iloc[-1])
    cur_ratio = float(df["VIX_RATIO"].iloc[-1]) if pd.notna(df["VIX_RATIO"].iloc[-1]) else None
    cur_spx = float(df["SPX"].iloc[-1])
    cur_sma200 = float(df["SMA200"].iloc[-1]) if pd.notna(df["SMA200"].iloc[-1]) else cur_spx
    cur_dist_200 = float(df["DIST_SMA200"].iloc[-1]) if pd.notna(df["DIST_SMA200"].iloc[-1]) else 0.0
    cur_dd_52w = float(df["DD_52W"].iloc[-1]) if pd.notna(df["DD_52W"].iloc[-1]) else 0.0

    # Automatische Wellen-Phasen-Erkennung ("Wo stehen wir in der Welle?")
    if peak_15d >= 62.0 and cur_wave <= peak_15d - 7.0 and cur_wave >= 30.0:
        phase_num = 4
        phase_title = "🎯 Goldener Einstiegs-Moment (Panik-Welle knickt ab!)"
        phase_badge = "badge-green"
        phase_color = "#22c55e"
        phase_action = (
            f"Die Panik-Welle erreichte kürzlich einen Peak von <strong>{fmt_de(peak_15d, 1)} Punkten</strong> "
            f"und fällt nun spürbar zurück (aktuell {fmt_de(cur_wave, 1)}). Historisch ist genau das Abknicken nach "
            "einer Panik-Spitze oft der <strong>beste Einstiegszeitpunkt für gestaffelte Käufe auf Qualitätsaktien</strong>."
        )
    elif cur_wave >= 70.0:
        phase_num = 3
        phase_title = "🔴 Große Panik / Kapitulation (Historische Rabatt-Zone)"
        phase_badge = "badge-red"
        phase_color = "#ef4444"
        phase_action = (
            "Akute Angst am Markt (Welle ≥ 70): Erzwungene Verkäufe drücken oft auch erstklassige Firmen stark nach unten. "
            "<strong>Strategie:</strong> Erste kleine Staffel-Tranche auf Top-Qualität (siehe Scanner-Tab „Panik-Rabatt auf Qualität“) – "
            "Haupt-Pulver bereithalten, bis die Welle oben abknickt!"
        )
    elif cur_wave >= 50.0 and delta_5d > 2.0:
        phase_num = 2
        phase_title = "🟠 Aufziehender Sturm (Panik baut sich auf)"
        phase_badge = "badge-yellow"
        phase_color = "#f97316"
        phase_action = (
            f"Die Panik-Welle steigt spürbar an ({fmt_signed_de(delta_5d, 1)} Pkt. in 5 Tagen). "
            "<strong>Strategie:</strong> Nicht aus Angst verkaufen, aber auch noch nicht zu früh alles investieren. "
            "Wunschliste mit Qualitätsaktien nahe der 200-Tage-Linie vorbereiten."
        )
    elif cur_wave >= 50.0:
        phase_num = 2
        phase_title = "🟡 Erhöhte Angst / Erste Rabatte"
        phase_badge = "badge-yellow"
        phase_color = "#eab308"
        phase_action = (
            "Deutliche Nervosität am Markt (50–69 Punkte). Erste Qualitätsaktien fallen an ihre 200-Tage-Linie zurück. "
            "<strong>Strategie:</strong> Erste gezielte Beobachtung oder kleine Einstiegstranchen bei Top-Qualität."
        )
    elif cur_wave >= 25.0:
        phase_num = 1
        phase_title = "🔵 Normale Unruhe / Gesunder Markt"
        phase_badge = "badge-blue"
        phase_color = "#38bdf8"
        phase_action = (
            "Normale Marktbewegung ohne echte Panik (25–49 Punkte). "
            "<strong>Strategie:</strong> Reguläre Trendfolge-Strategien laufen lassen, selektiv einzelne Rücksetzer prüfen."
        )
    else:
        phase_num = 0
        phase_title = "🟢 Keine Panik / Ruhige See (Sorglosigkeit)"
        phase_badge = "badge-green"
        phase_color = "#22c55e"
        phase_action = (
            "Sehr geringe Angst am Markt (Welle < 25). Viele Aktien sind bereits gut gelaufen und bieten kaum Rabatt. "
            "<strong>Strategie:</strong> Bestehende Positionen halten, Cash-Reserve für die nächste Panik-Welle ansparen – nicht euphorisch hinterherlaufen."
        )

    return {
        "ok": True,
        "df": df,
        "cur_wave": cur_wave,
        "cur_raw": cur_raw,
        "delta_5d": delta_5d,
        "peak_15d": peak_15d,
        "peak_60d": peak_60d,
        "cur_vix": cur_vix,
        "cur_ratio": cur_ratio,
        "cur_spx": cur_spx,
        "cur_sma200": cur_sma200,
        "cur_dist_200": cur_dist_200,
        "cur_dd_52w": cur_dd_52w,
        "phase_num": phase_num,
        "phase_title": phase_title,
        "phase_badge": phase_badge,
        "phase_color": phase_color,
        "phase_action": phase_action,
    }


@st.cache_data(ttl=86400, show_spinner=False)
def compute_spx_gd200_since_1950() -> dict:
    """
    Live historical study on S&P 500 (^GSPC) since 1950:
    Finds every breach below the 200-day SMA after >= 60 trading days (~3 months) above it,
    and measures the forward 1-year (~252 trading days) return.
    """
    df = _download_history_plain("^GSPC", period="max", interval="1d")
    if df.empty or len(df) < 500:
        return {"ok": False}

    df = df[df.index >= pd.Timestamp("1950-01-01")].copy()
    if len(df) < 500:
        return {"ok": False}

    df["SMA200"] = df["Close"].rolling(200).mean()
    df = df.dropna(subset=["SMA200"]).copy()
    closes = df["Close"].values
    smas = df["SMA200"].values
    dates = df.index
    n = len(df)

    consec_above = 0
    events = []
    for i in range(n):
        if closes[i] > smas[i]:
            consec_above += 1
        else:
            if consec_above >= 60:
                if i + 252 < n:
                    fwd_1y = ((closes[i + 252] / closes[i]) - 1.0) * 100.0
                    events.append(
                        {
                            "Datum Bruch": dates[i].strftime("%d.%m.%Y"),
                            "Jahr": dates[i].year,
                            "S&P 500 Stand": round(float(closes[i]), 1),
                            "Tage vorher > GD200": consec_above,
                            "Rendite nach 1 Jahr (%)": round(float(fwd_1y), 1),
                            "Ergebnis": "🟢 Höher" if fwd_1y > 0 else "🔴 Tiefer",
                        }
                    )
            consec_above = 0

    if not events:
        return {"ok": False}

    ev_df = pd.DataFrame(events)
    total = len(ev_df)
    wins = int((ev_df["Rendite nach 1 Jahr (%)"] > 0).sum())
    losses = total - wins
    win_rate = (wins / total) * 100.0
    avg_ret = float(ev_df["Rendite nach 1 Jahr (%)"].mean())
    med_ret = float(ev_df["Rendite nach 1 Jahr (%)"].median())
    avg_loss = float(ev_df[ev_df["Rendite nach 1 Jahr (%)"] <= 0]["Rendite nach 1 Jahr (%)"].mean()) if losses > 0 else 0.0

    return {
        "ok": True,
        "start_year": int(dates[0].year),
        "total": total,
        "wins": wins,
        "losses": losses,
        "win_rate": round(win_rate, 1),
        "avg_ret": round(avg_ret, 1),
        "med_ret": round(med_ret, 1),
        "avg_loss": round(avg_loss, 1),
        "events_df": ev_df,
    }




# ==============================================================================
# 3C. GLOBALE MARKTBREITEN-REGEL (BOFA GLOBAL BREADTH RULE – 36 LÄNDER-MÄRKTE)
# ==============================================================================
GLOBAL_BREADTH_MARKETS = [
    {"ticker": "SPY", "country": "USA (S&P 500)", "region": "Nordamerika"},
    {"ticker": "EWC", "country": "Kanada", "region": "Nordamerika"},
    {"ticker": "EWW", "country": "Mexiko", "region": "Nordamerika"},
    {"ticker": "EWG", "country": "Deutschland", "region": "Europa"},
    {"ticker": "EWU", "country": "Großbritannien", "region": "Europa"},
    {"ticker": "EWQ", "country": "Frankreich", "region": "Europa"},
    {"ticker": "EWL", "country": "Schweiz", "region": "Europa"},
    {"ticker": "EWN", "country": "Niederlande", "region": "Europa"},
    {"ticker": "EWI", "country": "Italien", "region": "Europa"},
    {"ticker": "EWP", "country": "Spanien", "region": "Europa"},
    {"ticker": "EWD", "country": "Schweden", "region": "Europa"},
    {"ticker": "ENOR", "country": "Norwegen", "region": "Europa"},
    {"ticker": "EDEN", "country": "Dänemark", "region": "Europa"},
    {"ticker": "EFNL", "country": "Finnland", "region": "Europa"},
    {"ticker": "EWO", "country": "Österreich", "region": "Europa"},
    {"ticker": "EWK", "country": "Belgien", "region": "Europa"},
    {"ticker": "EPOL", "country": "Polen", "region": "Europa"},
    {"ticker": "EWJ", "country": "Japan", "region": "Asien-Pazifik"},
    {"ticker": "MCHI", "country": "China", "region": "Asien-Pazifik"},
    {"ticker": "EWH", "country": "Hongkong", "region": "Asien-Pazifik"},
    {"ticker": "EWT", "country": "Taiwan", "region": "Asien-Pazifik"},
    {"ticker": "EWY", "country": "Südkorea", "region": "Asien-Pazifik"},
    {"ticker": "INDA", "country": "Indien", "region": "Asien-Pazifik"},
    {"ticker": "EWA", "country": "Australien", "region": "Asien-Pazifik"},
    {"ticker": "EWS", "country": "Singapur", "region": "Asien-Pazifik"},
    {"ticker": "EWM", "country": "Malaysia", "region": "Asien-Pazifik"},
    {"ticker": "EIDO", "country": "Indonesien", "region": "Asien-Pazifik"},
    {"ticker": "THD", "country": "Thailand", "region": "Asien-Pazifik"},
    {"ticker": "EWZ", "country": "Brasilien", "region": "Schwellenländer"},
    {"ticker": "ECH", "country": "Chile", "region": "Schwellenländer"},
    {"ticker": "EZA", "country": "Südafrika", "region": "Schwellenländer"},
    {"ticker": "TUR", "country": "Türkei", "region": "Schwellenländer"},
    {"ticker": "EIS", "country": "Israel", "region": "Schwellenländer"},
    {"ticker": "KSA", "country": "Saudi-Arabien", "region": "Schwellenländer"},
    {"ticker": "UAE", "country": "Vereinigte Arabische Emirate", "region": "Schwellenländer"},
    {"ticker": "EPHE", "country": "Philippinen", "region": "Schwellenländer"},
]


def compute_global_breadth_from_dfs(market_dfs: Dict[str, pd.DataFrame]) -> dict:
    """
    Computes the BofA Global Breadth Rule across worldwide MSCI country markets:
    Measures what percentage of global country markets trade simultaneously BELOW BOTH
    their 50-day SMA (GD 50) and 200-day SMA (GD 200).
    Trigger threshold: >= 88 % -> Rare contrarian buy signal.
    """
    country_rows = []
    hist_below_both_series = []

    for item in GLOBAL_BREADTH_MARKETS:
        tk = item["ticker"]
        df = market_dfs.get(tk)
        if df is None or df.empty or len(df) < 205:
            continue

        close = df["Close"].dropna()
        if len(close) < 205:
            continue

        sma50 = close.rolling(50).mean()
        sma200 = close.rolling(200).mean()

        c_now = float(close.iloc[-1])
        s50_now = float(sma50.iloc[-1])
        s200_now = float(sma200.iloc[-1])
        if np.isnan(s50_now) or np.isnan(s200_now) or s50_now <= 0 or s200_now <= 0:
            continue

        p_1m = float(close.iloc[-22]) if len(close) >= 22 else float(close.iloc[0])
        ret_1m = ((c_now / p_1m) - 1.0) * 100.0 if p_1m > 0 else 0.0
        dist_50 = ((c_now / s50_now) - 1.0) * 100.0
        dist_200 = ((c_now / s200_now) - 1.0) * 100.0

        below_50 = c_now < s50_now
        below_200 = c_now < s200_now
        below_both = below_50 and below_200

        if below_both:
            status_lbl = "🔴 Unter GD 50 & GD 200"
        elif below_50 and not below_200:
            status_lbl = "🟡 Unter GD 50 (über GD 200)"
        elif (not below_50) and below_200:
            status_lbl = "🔵 Erholung (über GD 50, unter GD 200)"
        else:
            status_lbl = "🟢 Aufwärtstrend (über beiden)"

        country_rows.append(
            {
                "Land / Markt": item["country"],
                "Region": item["region"],
                "ETF-Ticker": tk,
                "1M (%)": round(ret_1m, 2),
                "Abstand GD 50 (%)": round(dist_50, 2),
                "Abstand GD 200 (%)": round(dist_200, 2),
                "Status": status_lbl,
                "_below_50": below_50,
                "_below_200": below_200,
                "_below_both": below_both,
                "_uptrend": (not below_50) and (not below_200),
            }
        )

        valid_mask = sma50.notna() & sma200.notna()
        flags = ((close < sma50) & (close < sma200)).where(valid_mask).astype(float).rename(tk)
        hist_below_both_series.append(flags)

    if not country_rows:
        return {"ok": False}

    df_countries = pd.DataFrame(country_rows)
    n_total = len(df_countries)
    cnt_below_both = int(df_countries["_below_both"].sum())
    cnt_below_50 = int(df_countries["_below_50"].sum())
    cnt_below_200 = int(df_countries["_below_200"].sum())
    cnt_uptrend = int(df_countries["_uptrend"].sum())

    pct_below_both = round((cnt_below_both / n_total) * 100.0, 1)
    pct_below_50 = round((cnt_below_50 / n_total) * 100.0, 1)
    pct_below_200 = round((cnt_below_200 / n_total) * 100.0, 1)
    pct_uptrend = round((cnt_uptrend / n_total) * 100.0, 1)

    hist_df = pd.DataFrame()
    if hist_below_both_series:
        mat = pd.concat(hist_below_both_series, axis=1).sort_index().ffill()
        valid_counts = mat.notna().sum(axis=1)
        mat = mat[valid_counts >= max(10, int(n_total * 0.6))]
        if not mat.empty:
            hist_pct = (mat.mean(axis=1) * 100.0).round(1).tail(252)
            hist_df = pd.DataFrame({"DATE": hist_pct.index, "PCT_BELOW_BOTH": hist_pct.values})

    reg_rows = []
    for reg_name in ["Nordamerika", "Europa", "Asien-Pazifik", "Schwellenländer"]:
        sub = df_countries[df_countries["Region"] == reg_name]
        if not sub.empty:
            b_cnt = int(sub["_below_both"].sum())
            reg_rows.append(
                {
                    "Region": reg_name,
                    "Märkte": len(sub),
                    "Unter GD50 & GD200": b_cnt,
                    "Quote (%)": round((b_cnt / len(sub)) * 100.0, 1),
                }
            )
    df_regions = pd.DataFrame(reg_rows)

    if pct_below_both >= 88.0:
        signal_active = True
        status_title = "🟢 SELTENES KAUFSIGNAL (BofA ≥ 88 % ausgelöst!)"
        badge_cls = "badge-green"
        bar_color = "#22c55e"
        advice = (
            f"<strong>{fmt_de(pct_below_both, 1)} %</strong> ({cnt_below_both} von {n_total}) der weltweiten Länder-Märkte "
            "handeln gleichzeitig unter GD 50 und GD 200 – damit ist die seltene <strong>BofA Global Breadth Rule (≥ 88 %)</strong> aktiv! "
            "Historisch folgte in <strong>75 % der Fälle</strong> binnen 4 Wochen eine Gegenbewegung (Ø +2,1 % gesamt; +4,6 % bis +9,4 % bei Treffern über 1–4 Monate). "
            "<strong>Wichtig:</strong> Bei straffer Notenbank/Rezessionsgefahr (wie Ende 2018) kann erst noch eine zweite Welle nach unten folgen – daher immer gestaffelt in Qualität kaufen!"
        )
    elif pct_below_both >= 70.0:
        signal_active = False
        status_title = "🟡 Breiter Welt-Ausverkauf (Kurz vor 88-%-Signal)"
        badge_cls = "badge-yellow"
        bar_color = "#eab308"
        advice = (
            f"<strong>{fmt_de(pct_below_both, 1)} %</strong> ({cnt_below_both} von {n_total}) der Weltmärkte liegen unter GD 50 &amp; GD 200. "
            "Der globale Verkaufsdruck ist bereits hoch und nähert sich der extremen 88-%-Marke. "
            "Wunschliste mit Qualitätsaktien bereithalten – erste kleine Tranchen vorbereiten."
        )
    elif pct_below_both >= 40.0:
        signal_active = False
        status_title = "🔵 Gemischte Weltmärkte (Selektive Korrektur)"
        badge_cls = "badge-blue"
        bar_color = "#38bdf8"
        advice = (
            f"<strong>{fmt_de(pct_below_both, 1)} %</strong> ({cnt_below_both} von {n_total}) der Länder notieren unter beiden Linien. "
            "Einzelne Regionen korrigieren, aber es liegt kein synchroner globaler Ausverkauf vor – selektiv vorgehen."
        )
    else:
        signal_active = False
        status_title = "⚪ Breite Stärke (Kein globales Panik-Signal)"
        badge_cls = "badge-blue"
        bar_color = "#60a5fa"
        advice = (
            f"Nur <strong>{fmt_de(pct_below_both, 1)} %</strong> ({cnt_below_both} von {n_total}) der weltweiten Aktienmärkte liegen unter GD 50 &amp; GD 200 "
            f"(<strong>{fmt_de(pct_uptrend, 1)} %</strong> laufen im klaren Aufwärtstrend). "
            "Kein globales Kapitulations-Kaufsignal – reguläre Trendfolge- und Swing-Strategien bevorzugen."
        )

    return {
        "ok": True,
        "signal_active": signal_active,
        "n_total": n_total,
        "cnt_below_both": cnt_below_both,
        "cnt_below_50": cnt_below_50,
        "cnt_below_200": cnt_below_200,
        "cnt_uptrend": cnt_uptrend,
        "pct_below_both": pct_below_both,
        "pct_below_50": pct_below_50,
        "pct_below_200": pct_below_200,
        "pct_uptrend": pct_uptrend,
        "status_title": status_title,
        "badge_cls": badge_cls,
        "bar_color": bar_color,
        "advice": advice,
        "df_countries": df_countries.sort_values(by=["_below_both", "Abstand GD 200 (%)"], ascending=[False, True]).reset_index(drop=True),
        "df_regions": df_regions,
        "hist_df": hist_df,
    }


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_and_compute_global_breadth() -> dict:
    """Fetches 2y daily data for ~36 global country ETFs in parallel and evaluates BofA Global Breadth."""
    market_dfs: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = {
            ex.submit(_download_history_plain, item["ticker"], "2y", "1d"): item["ticker"]
            for item in GLOBAL_BREADTH_MARKETS
        }
        for f in as_completed(futs):
            tk = futs[f]
            try:
                market_dfs[tk] = f.result()
            except Exception:
                market_dfs[tk] = pd.DataFrame()
    return compute_global_breadth_from_dfs(market_dfs)


def analyze_btc_panic_setup(df_btc: pd.DataFrame, df_fg: pd.DataFrame, usd_to_eur: float) -> dict:
    """
    Computes a dedicated Bitcoin Panic Wave & GD-200 Overreaction Check:
    - Distance to Bitcoin's own 200-day SMA (GD 200)
    - Drawdown from 52W/cycle high
    - Volume liquidation spikes (> 1.8x 20D avg)
    - Hard tactical stop / invalidation level (recent 14-day low) in USD & EUR
    """
    if df_btc is None or df_btc.empty or len(df_btc) < 60:
        return {"ok": False}

    d = add_technical_indicators(df_btc).copy()
    d["HIGH_52W"] = d["High"].rolling(252, min_periods=40).max()
    d["DD_52W"] = ((d["Close"] / d["HIGH_52W"]) - 1.0) * 100.0
    d["DIST_200"] = ((d["Close"] / d["SMA200"]) - 1.0) * 100.0
    d["VOL_MA20"] = d["Volume"].rolling(20, min_periods=5).mean()
    d["VOL_RATIO"] = d["Volume"] / d["VOL_MA20"].replace(0, np.nan)

    # Bitcoin-Panik-Welle (0-100) pro Tag
    gd_comp = np.clip(((5.0 - d["DIST_200"].fillna(0.0)) / 38.0) * 100.0, 0.0, 100.0)
    dd_comp = np.clip(((-d["DD_52W"].fillna(0.0)) / 55.0) * 100.0, 0.0, 100.0)
    rsi_comp = np.clip(((55.0 - d["RSI14"].fillna(50.0)) / 35.0) * 100.0, 0.0, 100.0)
    vol_spike = np.where((d["Close"] < d["Open"]) & (d["VOL_RATIO"].fillna(1.0) >= 1.5), 85.0, np.clip((d["VOL_RATIO"].fillna(1.0) - 0.8) * 40.0, 0.0, 65.0))

    d["BTC_PANIC_RAW"] = (0.35 * gd_comp + 0.30 * dd_comp + 0.25 * rsi_comp + 0.10 * vol_spike).round(1)
    d["BTC_PANIC_WAVE"] = d["BTC_PANIC_RAW"].ewm(span=4, adjust=False).mean().round(1)

    last = d.iloc[-1]
    close_usd = float(last["Close"])
    close_eur = close_usd * usd_to_eur
    sma200_usd = float(last["SMA200"]) if pd.notna(last["SMA200"]) else close_usd
    sma200_eur = sma200_usd * usd_to_eur
    dist_200 = float(last["DIST_200"]) if pd.notna(last["DIST_200"]) else 0.0
    dd_52w = float(last["DD_52W"]) if pd.notna(last["DD_52W"]) else 0.0
    rsi_now = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0

    cur_wave = float(last["BTC_PANIC_WAVE"])
    peak_15d = float(d["BTC_PANIC_WAVE"].tail(15).max())
    vol_ratio_now = float(last["VOL_RATIO"]) if pd.notna(last["VOL_RATIO"]) else 1.0
    max_vol_14d = float(d["VOL_RATIO"].tail(14).max()) if not d["VOL_RATIO"].tail(14).dropna().empty else 1.0

    # Harte Invalidierungsmarke = Tief der letzten 14 Tage (taktischer Schutz vor weiterem Panik-Rutsch)
    low_14d_usd = float(d["Low"].tail(14).min())
    low_14d_eur = low_14d_usd * usd_to_eur
    dist_to_stop_pct = ((low_14d_usd / close_usd) - 1.0) * 100.0 if close_usd > 0 else 0.0

    fg_now = int(df_fg["VALUE"].iloc[-1]) if (df_fg is not None and not df_fg.empty) else None

    # Liquidation / Kapitulations-Check
    if max_vol_14d >= 1.80 and dd_52w <= -15.0:
        liq_status, liq_badge = "⚡ Kapitulations-Volumen erkannt", "badge-yellow"
        liq_note = (
            f"Volumen-Spitze von {fmt_de(max_vol_14d, 2)}× 20T-Ø in den letzten 14 Tagen – "
            "typisches Zeichen für erzwungene Liquidationen/Margin Calls. Sobald die Welle abebbt, schnellen Kurse oft stark zurück."
        )
    elif vol_ratio_now >= 1.40:
        liq_status, liq_badge = "🔵 Erhöhte Aktivität", "badge-blue"
        liq_note = f"Aktuelles Volumen {fmt_de(vol_ratio_now, 2)}× Ø – spürbare Bewegung im Markt."
    else:
        liq_status, liq_badge = "🟢 Kein akuter Zwangsverkauf", "badge-green"
        liq_note = f"Volumen ruhig ({fmt_de(vol_ratio_now, 2)}× Ø) – aktuell keine panikartige Liquidationswelle."

    # BTC Panik-Phase
    if peak_15d >= 62.0 and cur_wave <= peak_15d - 6.0:
        btc_phase = "🎯 Panik-Peak überschritten – Taktische Rebound-Chance"
        btc_badge = "badge-green"
        btc_color = "#22c55e"
        btc_advice = (
            f"Bitcoin-Panik-Welle fiel vom 15T-Peak ({fmt_de(peak_15d, 1)}) auf {fmt_de(cur_wave, 1)}. "
            f"Gutes Setup für gestaffelte Einstiege – aber <strong>harte Risikogrenze am 14T-Tief ({fmt_de(low_14d_usd, 0)} $ / {fmt_de(low_14d_eur, 0)} €)</strong> beachten!"
        )
    elif cur_wave >= 70.0 or dist_200 <= -25.0:
        btc_phase = "🔴 Extreme Übertreibung / Große Panik"
        btc_badge = "badge-red"
        btc_color = "#ef4444"
        btc_advice = (
            f"Bitcoin notiert {fmt_de(dist_200, 1, ' %')} zur GD 200 und {fmt_de(dd_52w, 1, ' %')} unter dem 52W-Hoch. "
            f"Historisch attraktive Panik-Rabatt-Zone – bei taktischen Käufen zwingend das 14T-Tief ({fmt_de(low_14d_usd, 0)} $ / {fmt_de(low_14d_eur, 0)} €) als Stop im Blick behalten."
        )
    elif cur_wave >= 48.0:
        btc_phase = "🟡 Erhöhte Krypto-Angst / Korrektur-Zone"
        btc_badge = "badge-yellow"
        btc_color = "#eab308"
        btc_advice = (
            f"Spürbare Verunsicherung (Welle {fmt_de(cur_wave, 1)}/100). Für langfristige Sparpläne/Staffeln interessant; "
            "bei kurzfristigen Wetten auf eine Stabilisierung über der GD 200 oder ein Abknicken der Panik-Welle warten."
        )
    else:
        btc_phase = "🟢 Keine Panik / Normales Umfeld"
        btc_badge = "badge-green"
        btc_color = "#22c55e"
        btc_advice = (
            f"Bitcoin handelt entspannt ({fmt_signed_de(dist_200, 1, ' %')} zur GD 200, Welle {fmt_de(cur_wave, 1)}/100). "
            "Kein Panik-Rabatt – Trend laufen lassen und auf Rücksetzer warten."
        )

    return {
        "ok": True,
        "df": d,
        "close_usd": close_usd,
        "close_eur": close_eur,
        "sma200_usd": sma200_usd,
        "sma200_eur": sma200_eur,
        "dist_200": dist_200,
        "dd_52w": dd_52w,
        "rsi_now": rsi_now,
        "cur_wave": cur_wave,
        "peak_15d": peak_15d,
        "low_14d_usd": low_14d_usd,
        "low_14d_eur": low_14d_eur,
        "dist_to_stop_pct": dist_to_stop_pct,
        "fg_now": fg_now,
        "liq_status": liq_status,
        "liq_badge": liq_badge,
        "liq_note": liq_note,
        "btc_phase": btc_phase,
        "btc_badge": btc_badge,
        "btc_color": btc_color,
        "btc_advice": btc_advice,
    }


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

    if sid == "DGS2":
        try:
            df_fvx = yf.Ticker("^FVX").history(period="5y", interval="1wk")
            if not df_fvx.empty:
                idx_dt = df_fvx.index.tz_localize(None) if df_fvx.index.tz is not None else df_fvx.index
                out = pd.DataFrame({"DATE": idx_dt, "VALUE": df_fvx["Close"].values})
                out = out.dropna().reset_index(drop=True)
                if not out.empty:
                    return out, "US 5J-Rendite Proxy (Yahoo Live)"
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

CRYPTO_FRED_SPECS = [
    {
        "id": "PCEPILFE",
        "title": "US Core-PCE Inflation (YoY)",
        "short": "Core-PCE",
        "unit": " %",
        "decimals": 2,
        "is_yoy": True,
        "fallback_series": [
            ("2025-07-01", 2.8), ("2025-10-01", 2.9), ("2026-01-01", 3.0),
            ("2026-04-01", 3.1), ("2026-08-01", 3.1), ("2026-10-01", 3.3),
        ],
        "explain": "Das bevorzugte Inflationsmaß der US-Notenbank Fed (ohne Energie & Lebensmittel). Sinkende Werte öffnen die Tür für Zinssenkungen (bullisch für Krypto).",
    },
    {
        "id": "PCEPI",
        "title": "US Headline-PCE Inflation (YoY)",
        "short": "Headline-PCE",
        "unit": " %",
        "decimals": 2,
        "is_yoy": True,
        "fallback_series": [
            ("2025-07-01", 2.7), ("2025-10-01", 3.0), ("2026-01-01", 3.2),
            ("2026-04-01", 3.4), ("2026-08-01", 3.6), ("2026-10-01", 3.8),
        ],
        "explain": "Gesamt-PCE-Inflation inklusive Energie- und Lebensmittelpreisen. Ein sinkender Ölpreis entlastet diesen Wert typischerweise mit 1–3 Monaten Verzögerung.",
    },
    {
        "id": "A191RL1Q225SBEA",
        "title": "US-Wirtschaftswachstum (BIP QoQ ann.)",
        "short": "US-BIP",
        "unit": " %",
        "decimals": 1,
        "is_yoy": False,
        "fallback_series": [
            ("2025-07-01", 2.4), ("2025-10-01", 2.6), ("2026-01-01", 2.5),
            ("2026-04-01", 2.2), ("2026-07-01", 3.4),
        ],
        "explain": "Solides Wachstum ohne Überhitzung stützt Aktien und Krypto. Zu heißes Wachstum (> 3,5 %) macht die Fed jedoch oft strenger (hawkish).",
    },
    {
        "id": "UNRATE",
        "title": "US-Arbeitslosenquote",
        "short": "Arbeitsmarkt",
        "unit": " %",
        "decimals": 1,
        "is_yoy": False,
        "fallback_series": [
            ("2025-07-01", 4.2), ("2025-10-01", 4.1), ("2026-01-01", 4.1),
            ("2026-04-01", 4.2), ("2026-08-01", 4.2), ("2026-10-01", 4.3),
        ],
        "explain": "Steigt die Arbeitslosigkeit moderat, erhöht das den Druck auf die Fed für Zinssenkungen. Ein sprunghafter Anstieg warnt dagegen vor Rezession.",
    },
    {
        "id": "DGS2",
        "title": "US 2-Jahres-Rendite (Zins-Vorbote)",
        "short": "US 2J",
        "unit": " %",
        "decimals": 2,
        "is_yoy": False,
        "fallback_series": [
            ("2025-07-01", 4.15), ("2025-10-01", 4.05), ("2026-01-01", 4.00),
            ("2026-04-01", 3.95), ("2026-08-01", 4.05), ("2026-10-01", 4.10),
        ],
        "explain": "Die 2-jährige US-Anleihe nimmt künftige Fed-Zinsentscheide vorweg. Liegt sie unter dem Leitzins, erwartet der Markt Zinssenkungen.",
    },
    {
        "id": "FEDFUNDS",
        "title": "US-Leitzins (Fed Funds Rate)",
        "short": "Fed Leitzins",
        "unit": " %",
        "decimals": 2,
        "is_yoy": False,
        "fallback_series": [
            ("2025-07-01", 4.25), ("2025-10-01", 4.00), ("2026-01-01", 3.88),
            ("2026-06-01", 3.88), ("2026-10-01", 3.88),
        ],
        "explain": "Der aktuelle US-Leitzins. Sinkende Zinsen erhöhen die globale Liquidität – historisch der stärkste Treibstoff für Bitcoin & Altcoins.",
    },
]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_crypto_macro_bundle() -> dict:
    """
    Loads all live crypto-macro market charts (DXY, US 10Y, Brent Oil, EUR/USD, Dow Jones,
    Nasdaq 100, BTC, ETH, SOL) and Fed/Inflation FRED series in parallel.
    """
    try:
        fred_api_key = st.secrets.get("FRED_API_KEY", None)
    except Exception:
        fred_api_key = None

    market_tickers = {
        "DXY": "DX-Y.NYB",
        "EURUSD": "EURUSD=X",
        "US10Y": "^TNX",
        "BRENT": "BZ=F",
        "DOW": "^DJI",
        "NDX": "^NDX",
        "BTC": "BTC-USD",
        "ETH": "ETH-USD",
        "SOL": "SOL-USD",
    }

    market_dfs: Dict[str, pd.DataFrame] = {}
    fred_map: Dict[str, dict] = {}

    with ThreadPoolExecutor(max_workers=12) as executor:
        mkt_futures = {
            executor.submit(_download_history_plain, ticker, "2y", "1d"): key
            for key, ticker in market_tickers.items()
        }
        fred_futures = {
            executor.submit(_fetch_single_fred_fast, sp, fred_api_key): sp
            for sp in CRYPTO_FRED_SPECS
        }

        for fut in as_completed(mkt_futures):
            key = mkt_futures[fut]
            try:
                market_dfs[key] = fut.result()
            except Exception:
                market_dfs[key] = pd.DataFrame()

        for fut in as_completed(fred_futures):
            sp = fred_futures[fut]
            sid = sp["id"]
            try:
                df_raw, src_lbl = fut.result()
            except Exception:
                df_raw, src_lbl = _make_fallback_df(sp), "Referenzstand (Fallback)"

            df = df_raw.copy()
            if sp["is_yoy"] and not df.empty and float(df["VALUE"].iloc[-1]) > 50.0:
                df_yoy = df.copy()
                df_yoy["VALUE"] = df_yoy["VALUE"].pct_change(12) * 100.0
                df_yoy = df_yoy.dropna().reset_index(drop=True)
                if not df_yoy.empty:
                    df = df_yoy
                else:
                    df = _make_fallback_df(sp)
                    src_lbl = "Referenzstand (zu wenige Datenpunkte)"

            if df.empty:
                df = _make_fallback_df(sp)
                src_lbl = "Referenzstand (Fallback)"

            val_now = float(df["VALUE"].iloc[-1])
            val_prev = float(df["VALUE"].iloc[-2]) if len(df) >= 2 else val_now
            fred_map[sid] = {
                **sp,
                "value": val_now,
                "prev": val_prev,
                "delta": val_now - val_prev,
                "date": df["DATE"].iloc[-1].strftime("%d.%m.%Y"),
                "source": src_lbl,
                "df": df,
            }

    # Fallback for DXY if DX-Y.NYB returned empty
    if market_dfs.get("DXY", pd.DataFrame()).empty:
        market_dfs["DXY"] = _download_history_plain("DX=F", "2y", "1d")

    return {"markets": market_dfs, "fred": fred_map}


def evaluate_crypto_macro_ampel(bundle: dict, fg_value: Optional[int] = None) -> dict:
    """
    Computes the 0–100 Krypto-Rückenwind-Score (higher = better tailwind for Crypto)
    with plain-German traffic lights for DXY, Fed/Inflation, 10Y/Oil, US Equities & Sentiment.
    """
    mkts = bundle["markets"]
    fred = bundle["fred"]

    def _stats(df: pd.DataFrame) -> dict:
        if df is None or df.empty:
            return {"ok": False, "val": None, "sma50": None, "sma200": None, "chg_1m": 0.0, "chg_1d": 0.0, "dist_h52": 0.0}
        close = df["Close"].dropna()
        if close.empty:
            return {"ok": False, "val": None, "sma50": None, "sma200": None, "chg_1m": 0.0, "chg_1d": 0.0, "dist_h52": 0.0}
        val = float(close.iloc[-1])
        sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else float(close.mean())
        sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma50
        p_1d = float(close.iloc[-2]) if len(close) >= 2 else val
        p_1m = float(close.iloc[-22]) if len(close) >= 22 else float(close.iloc[0])
        h52 = float(df["High"].tail(252).max()) if "High" in df.columns else float(close.tail(252).max())
        return {
            "ok": True,
            "val": val,
            "sma50": sma50,
            "sma200": sma200,
            "chg_1d": ((val / p_1d) - 1.0) * 100.0 if p_1d > 0 else 0.0,
            "chg_1m": ((val / p_1m) - 1.0) * 100.0 if p_1m > 0 else 0.0,
            "dist_h52": ((val / h52) - 1.0) * 100.0 if h52 > 0 else 0.0,
        }

    st_dxy = _stats(mkts.get("DXY"))
    st_10y = _stats(mkts.get("US10Y"))
    st_oil = _stats(mkts.get("BRENT"))
    st_eur = _stats(mkts.get("EURUSD"))
    st_dow = _stats(mkts.get("DOW"))
    st_ndx = _stats(mkts.get("NDX"))

    # 1. DXY Score (30% Weight — Wichtigster Krypto-Treiber)
    if st_dxy["ok"]:
        dxy_v, dxy_50, dxy_1m = st_dxy["val"], st_dxy["sma50"], st_dxy["chg_1m"]
        if dxy_v < dxy_50 and dxy_1m <= -0.8:
            dxy_score = 88.0
            dxy_status, dxy_badge = "🟢 Starker Rückenwind", "badge-green"
            dxy_note = "Dollar fällt klar unter GD 50 – typischer Liquiditäts-Schub für Bitcoin & Altcoins."
        elif dxy_v < dxy_50:
            dxy_score = 72.0
            dxy_status, dxy_badge = "🟢 Rückenwind", "badge-green"
            dxy_note = "DXY notiert unter der 50-Tage-Linie – entspannte Dollar-Lage für Krypto."
        elif dxy_v >= dxy_50 and dxy_1m >= 1.5:
            dxy_score = 15.0
            dxy_status, dxy_badge = "🔴 Krypto-Killer aktiv", "badge-red"
            dxy_note = "Stark steigender US-Dollar über GD 50 entzieht Risikokapital und bremst Krypto massiv."
        elif dxy_v >= dxy_50 and dxy_1m > 0:
            dxy_score = 30.0
            dxy_status, dxy_badge = "🔴 Gegenwind", "badge-red"
            dxy_note = "DXY steigt über GD 50 – solange der Dollar nicht nach unten dreht, bleibt Krypto gebremst."
        else:
            dxy_score = 52.0
            dxy_status, dxy_badge = "🟡 Abkühlung / Test", "badge-yellow"
            dxy_note = "DXY noch leicht über GD 50, verliert aber Momentum – Bruch darunter wäre bullisch."
    else:
        dxy_score, dxy_status, dxy_badge, dxy_note = 50.0, "🟡 Keine Live-Daten", "badge-yellow", "DXY aktuell nicht abrufbar."

    # 2. Fed-Zinserwartung & Core-PCE (25% Weight)
    core_pce = fred["PCEPILFE"]["value"]
    core_delta = fred["PCEPILFE"]["delta"]
    dgs2_val = fred["DGS2"]["value"]
    fed_val = fred["FEDFUNDS"]["value"]
    rate_spread = dgs2_val - fed_val

    if rate_spread <= -0.25:
        rate_score = 82.0
        fed_stance = "🟢 Markt preist Zinssenkungen ein (Dovish)"
        fed_badge = "badge-green"
    elif rate_spread <= 0.15:
        rate_score = 55.0
        fed_stance = "🟡 Markt erwartet Zinspause (Neutral)"
        fed_badge = "badge-yellow"
    else:
        rate_score = 22.0
        fed_stance = "🔴 Markt preist hohe / steigende Zinsen ein (Hawkish)"
        fed_badge = "badge-red"

    if core_pce <= 2.3:
        inf_score = 85.0
    elif core_pce <= 2.8:
        inf_score = 65.0
    elif core_pce <= 3.2:
        inf_score = 40.0
    else:
        inf_score = 20.0
    if core_delta > 0.05:
        inf_score = max(10.0, inf_score - 8.0)
    elif core_delta < -0.05:
        inf_score = min(95.0, inf_score + 8.0)

    fed_score = round((rate_score + inf_score) / 2.0, 1)
    if fed_score >= 65:
        fed_card_status, fed_card_badge = "🟢 Lockerer Kurs", "badge-green"
    elif fed_score >= 42:
        fed_card_status, fed_card_badge = "🟡 Abwartend", "badge-yellow"
    else:
        fed_card_status, fed_card_badge = "🔴 Restriktiv / Hawkish", "badge-red"

    # 3. US 10Y & Brent Öl (20% Weight)
    if st_10y["ok"]:
        if st_10y["val"] < st_10y["sma50"] and st_10y["chg_1m"] <= 0:
            s10_score, s10_status, s10_badge = 80.0, "🟢 Entspannung", "badge-green"
            s10_note = "Fallende 10J-Renditen entlasten Tech-Aktien und Krypto spürbar."
        elif st_10y["val"] > st_10y["sma50"] and (st_10y["val"] >= 4.4 or st_10y["chg_1m"] >= 4.0):
            s10_score, s10_status, s10_badge = 24.0, "🔴 Zinsdruck", "badge-red"
            s10_note = "Hohe bzw. steigende 10J-Renditen machen sichere Anleihen attraktiver und belasten Krypto."
        else:
            s10_score, s10_status, s10_badge = 55.0, "🟡 Neutral", "badge-yellow"
            s10_note = "10J-Renditen im Seitwärtsbereich – aktuell kein extremer Druck."
    else:
        s10_score, s10_status, s10_badge, s10_note = 50.0, "🟡 Keine Daten", "badge-yellow", "US 10Y nicht verfügbar."

    if st_oil["ok"]:
        if st_oil["val"] < st_oil["sma50"]:
            oil_score, oil_status, oil_badge = 78.0, "🟢 Inflations-Entlastung", "badge-green"
            oil_note = "Sinkender Ölpreis unter GD 50 drückt die künftige Inflation – positiv für Zinshoffnungen."
        elif st_oil["chg_1m"] >= 8.0:
            oil_score, oil_status, oil_badge = 25.0, "🔴 Inflations-Treiber", "badge-red"
            oil_note = "Stark steigender Ölpreis heizt Inflationssorgen an und bremst Zinssenkungsfantasie."
        else:
            oil_score, oil_status, oil_badge = 52.0, "🟡 Neutral", "badge-yellow"
            oil_note = "Ölpreis moderat über GD 50 – Inflationseffekt im Blick behalten."
    else:
        oil_score, oil_status, oil_badge, oil_note = 50.0, "🟡 Keine Daten", "badge-yellow", "Brent Öl nicht verfügbar."

    macro_duo_score = round((s10_score + oil_score) / 2.0, 1)
    if macro_duo_score >= 65:
        duo_status, duo_badge = "🟢 Rückenwind", "badge-green"
    elif macro_duo_score >= 42:
        duo_status, duo_badge = "🟡 Neutral", "badge-yellow"
    else:
        duo_status, duo_badge = "🔴 Gegenwind", "badge-red"

    # 4. US-Aktienmarkt-Taktgeber (Dow Jones & Nasdaq 100 — 15% Weight)
    if st_dow["ok"] and st_ndx["ok"]:
        dow_up = st_dow["val"] > st_dow["sma50"] and st_dow["val"] > st_dow["sma200"]
        ndx_up = st_ndx["val"] > st_ndx["sma50"] and st_ndx["val"] > st_ndx["sma200"]
        both_above_200 = st_dow["val"] > st_dow["sma200"] and st_ndx["val"] > st_ndx["sma200"]
        if dow_up and ndx_up:
            eq_score, eq_status, eq_badge = 85.0, "🟢 Risk-On Intakt", "badge-green"
            eq_note = "Dow Jones & Nasdaq 100 im Aufwärtstrend über GD 50 & GD 200 – starker Taktgeber für Krypto."
        elif both_above_200:
            eq_score, eq_status, eq_badge = 58.0, "🟡 Konsolidierung", "badge-yellow"
            eq_note = "Langfristiger US-Aufwärtstrend über GD 200 intakt, kurzfristig Verschnaufpause."
        else:
            eq_score, eq_status, eq_badge = 22.0, "🔴 Risk-Off", "badge-red"
            eq_note = "US-Leitindizes unter GD 200 angeschlagen – Risikoappetit an der Wall Street gering."
    else:
        eq_score, eq_status, eq_badge, eq_note = 50.0, "🟡 Keine Daten", "badge-yellow", "US-Indizes nicht abrufbar."

    # 5. Fear & Greed Kontraindikator (10% Weight)
    if fg_value is not None:
        if fg_value <= 24:
            fg_score, fg_status, fg_badge = 78.0, "🟢 Antizyklische Chance", "badge-green"
        elif fg_value <= 44:
            fg_score, fg_status, fg_badge = 68.0, "🟢 Gesunde Angst", "badge-green"
        elif fg_value <= 55:
            fg_score, fg_status, fg_badge = 55.0, "🟡 Neutral", "badge-yellow"
        elif fg_value <= 74:
            fg_score, fg_status, fg_badge = 45.0, "🟡 Gier / Warmgelaufen", "badge-yellow"
        else:
            fg_score, fg_status, fg_badge = 24.0, "🔴 Überhitzt", "badge-red"
    else:
        fg_score, fg_status, fg_badge = 50.0, "🟡 Neutral", "badge-yellow"

    total_score = round(
        dxy_score * 0.30
        + fed_score * 0.25
        + macro_duo_score * 0.20
        + eq_score * 0.15
        + fg_score * 0.10,
        1,
    )

    if total_score >= 65:
        overall_label = "🟢 Rückenwind für Bitcoin & Altcoins"
        overall_color = "#22c55e"
        overall_text = (
            "Das makroökonomische Umfeld unterstützt Krypto: Der US-Dollar (DXY), die Zins-/Inflationslage "
            "und der US-Aktienmarkt liefern mehrheitlich grünes Licht. Rücksetzer bieten gute Chancen."
        )
    elif total_score >= 42:
        overall_label = "🟡 Übergangsphase / Gemischte Signale"
        overall_color = "#eab308"
        overall_text = (
            "Einzelne Faktoren stützen bereits (z. B. US-Aktien oder Ölpreis), während andere wie der DXY "
            "oder die Fed-Zinsangst noch bremsen. Gestaffelt vorgehen und besonders auf einen fallenden DXY achten."
        )
    else:
        overall_label = "🔴 Makro-Gegenwind – Geduld gefragt"
        overall_color = "#ef4444"
        overall_text = (
            "Ein starker US-Dollar (DXY) und/oder hawkische Fed-Erwartungen drücken aktuell auf Bitcoin & Altcoins. "
            "Nicht blind ins fallende Messer greifen – erst eine Trendwende beim DXY und bei den Renditen abwarten."
        )

    return {
        "total_score": total_score,
        "overall_label": overall_label,
        "overall_color": overall_color,
        "overall_text": overall_text,
        "dxy": {"stats": st_dxy, "score": dxy_score, "status": dxy_status, "badge": dxy_badge, "note": dxy_note},
        "us10y": {"stats": st_10y, "score": s10_score, "status": s10_status, "badge": s10_badge, "note": s10_note},
        "brent": {"stats": st_oil, "score": oil_score, "status": oil_status, "badge": oil_badge, "note": oil_note},
        "eurusd": {"stats": st_eur},
        "fed": {
            "score": fed_score,
            "status": fed_card_status,
            "badge": fed_card_badge,
            "stance": fed_stance,
            "stance_badge": fed_badge,
            "rate_spread": rate_spread,
        },
        "duo": {"score": macro_duo_score, "status": duo_status, "badge": duo_badge},
        "equities": {
            "dow": st_dow,
            "ndx": st_ndx,
            "score": eq_score,
            "status": eq_status,
            "badge": eq_badge,
            "note": eq_note,
        },
        "sentiment": {"value": fg_value, "score": fg_score, "status": fg_status, "badge": fg_badge},
    }

@st.cache_data(ttl=900, show_spinner=False)
def fetch_xrp_special_data() -> dict:
    """Fetches live XRP-USD daily (1y) and 4H (resampled from 60d 1h) OHLCV data."""
    df_1d = _download_history_plain("XRP-USD", period="1y", interval="1d")
    df_1h = _download_history_plain("XRP-USD", period="60d", interval="1h")

    df_4h = pd.DataFrame()
    if not df_1h.empty:
        agg_dict = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
        if "Volume" in df_1h.columns:
            agg_dict["Volume"] = "sum"
        df_4h = df_1h.resample("4h").agg(agg_dict).dropna(subset=["Open", "High", "Low", "Close"])

    usd_to_eur = get_fx_rates_to_eur().get("USD", 0.925)
    return {"df_1d": df_1d, "df_4h": df_4h, "usd_to_eur": usd_to_eur}


def detect_rsi_divergence(df: pd.DataFrame, lookback: int = 120) -> dict:
    """
    Detects bullish or bearish RSI(14) divergence on recent swing lows/highs
    (typically used on the 4H chart for early reversal detection).
    """
    empty_res = {
        "type": "none",
        "badge": "badge-blue",
        "status": "⚪ Keine klare Divergenz",
        "detail": "Preis und RSI(14) laufen im 4H-Chart aktuell weitgehend im Gleichschritt.",
        "points": None,
    }
    if df is None or df.empty or len(df) < 35:
        return empty_res

    d = add_technical_indicators(df).tail(lookback).copy()
    if len(d) < 30 or d["RSI14"].dropna().empty:
        return empty_res

    lows = d["Low"].values
    highs = d["High"].values
    rsis = d["RSI14"].values
    idx = d.index
    n = len(d)
    win = 3

    swing_lows = []
    swing_highs = []
    for i in range(win, n - win):
        if np.isnan(rsis[i]):
            continue
        if lows[i] == np.min(lows[i - win : i + win + 1]):
            swing_lows.append((i, idx[i], float(lows[i]), float(rsis[i])))
        if highs[i] == np.max(highs[i - win : i + win + 1]):
            swing_highs.append((i, idx[i], float(highs[i]), float(rsis[i])))

    # Check bullish divergence on most recent pair of swing lows (at least 6 bars apart)
    if len(swing_lows) >= 2:
        p2 = swing_lows[-1]
        for p1 in reversed(swing_lows[:-1]):
            if p2[0] - p1[0] >= 6:
                if (p2[2] <= p1[2] * 1.006) and (p2[3] >= p1[3] + 2.5) and (p1[3] <= 45.0):
                    return {
                        "type": "bullish",
                        "badge": "badge-green",
                        "status": "🟢 Bullische 4H-RSI-Divergenz aktiv",
                        "detail": (
                            f"Tieferes/gleiches Kurstief ({fmt_de(p1[2], 3)} $ → {fmt_de(p2[2], 3)} $), "
                            f"aber höheres RSI-Tief ({fmt_de(p1[3], 1)} → {fmt_de(p2[3], 1)}). "
                            "Der Verkaufsdruck lässt spürbar nach – frühes Trendwende-Indiz."
                        ),
                        "points": (p1[1], p1[2], p1[3], p2[1], p2[2], p2[3]),
                    }
                break

    # Check bearish divergence on most recent pair of swing highs
    if len(swing_highs) >= 2:
        h2 = swing_highs[-1]
        for h1 in reversed(swing_highs[:-1]):
            if h2[0] - h1[0] >= 6:
                if (h2[2] >= h1[2] * 0.994) and (h2[3] <= h1[3] - 2.5) and (h1[3] >= 55.0):
                    return {
                        "type": "bearish",
                        "badge": "badge-red",
                        "status": "🔴 Bärische 4H-RSI-Divergenz aktiv",
                        "detail": (
                            f"Höheres/gleiches Kurshoch ({fmt_de(h1[2], 3)} $ → {fmt_de(h2[2], 3)} $), "
                            f"aber schwächerer RSI ({fmt_de(h1[3], 1)} → {fmt_de(h2[3], 1)}). "
                            "Aufwärtsdynamik schwächt sich ab – Vorsicht vor Rücksetzern."
                        ),
                        "points": (h1[1], h1[2], h1[3], h2[1], h2[2], h2[3]),
                    }
                break

    return empty_res


def analyze_xrp_special(df_1d: pd.DataFrame, df_4h: pd.DataFrame, usd_to_eur: float) -> dict:
    """
    Comprehensive XRP technical setup analysis inspired by multi-timeframe orderbook analysis:
    - Volatility compression (Tauziehen / Squeeze)
    - Daily & 4H RSI + 4H RSI divergence
    - Overarching trend channel & moving averages (GD 50 / GD 200)
    - Lower wick defense detection (Docht-Käufer)
    - 3-point breakout/fakeout protection (Kerzenschluss, Volumen, Rücktest)
    - Dynamic USD & EUR breakout/risk levels + Video reference levels
    """
    d1 = add_technical_indicators(df_1d)
    d4 = add_technical_indicators(df_4h) if (df_4h is not None and not df_4h.empty) else pd.DataFrame()

    last = d1.iloc[-1]
    prev = d1.iloc[-2] if len(d1) >= 2 else last
    close_usd = float(last["Close"])
    close_eur = close_usd * usd_to_eur
    prev_usd = float(prev["Close"])
    chg_24h = ((close_usd / prev_usd) - 1.0) * 100.0 if prev_usd > 0 else 0.0
    p7 = float(d1["Close"].iloc[-8]) if len(d1) >= 8 else prev_usd
    chg_7d = ((close_usd / p7) - 1.0) * 100.0 if p7 > 0 else 0.0

    sma20 = float(last["SMA20"]) if pd.notna(last["SMA20"]) else close_usd
    sma50 = float(last["SMA50"]) if pd.notna(last["SMA50"]) else close_usd
    sma200 = float(last["SMA200"]) if pd.notna(last["SMA200"]) else close_usd
    rsi_1d = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0
    rsi_1d_min30 = float(d1["RSI14"].tail(30).min()) if not d1["RSI14"].tail(30).dropna().empty else rsi_1d
    rsi_4h = float(d4["RSI14"].iloc[-1]) if (not d4.empty and pd.notna(d4["RSI14"].iloc[-1])) else rsi_1d

    # 1. Volatilitäts-Kompression ("Tauziehen / Squeeze")
    tail14 = d1.tail(14)
    range_high_14 = float(tail14["High"].max())
    range_low_14 = float(tail14["Low"].min())
    range_width_14_pct = ((range_high_14 - range_low_14) / close_usd) * 100.0 if close_usd > 0 else 0.0

    bb_width = ((d1["BB_UPPER"] - d1["BB_LOWER"]) / d1["BB_MID"].replace(0, np.nan)) * 100.0
    cur_bb_w = float(bb_width.iloc[-1]) if pd.notna(bb_width.iloc[-1]) else range_width_14_pct
    med_bb_w = float(bb_width.tail(90).median()) if not bb_width.tail(90).dropna().empty else max(cur_bb_w, 1.0)
    squeeze_ratio = cur_bb_w / med_bb_w if med_bb_w > 0 else 1.0

    if squeeze_ratio < 0.72 or range_width_14_pct < 12.0:
        comp_status = "⚡ Extreme Kompression (Tauziehen)"
        comp_badge = "badge-yellow"
        comp_note = (
            f"14-Tage-Spanne beträgt nur {fmt_de(range_width_14_pct, 1)} % (BB-Breite {fmt_de(squeeze_ratio * 100, 0)} % vom 90T-Schnitt). "
            "Beide Seiten bauen Druck auf – eine kräftige Richtungsbewegung steht typischerweise bevor."
        )
    elif squeeze_ratio <= 1.15:
        comp_status = "🔵 Normale Schwankungsbreite"
        comp_badge = "badge-blue"
        comp_note = (
            f"14-Tage-Spanne bei {fmt_de(range_width_14_pct, 1)} %. Der Markt konsolidiert geordnet ohne extreme Enge."
        )
    else:
        comp_status = "🚀 Hohe Volatilität (Bewegung läuft)"
        comp_badge = "badge-green"
        comp_note = (
            f"14-Tage-Spanne ausgeweitet auf {fmt_de(range_width_14_pct, 1)} % – eine dynamische Richtungsbewegung ist bereits im Gange."
        )

    # 2. RSI-Status (Tageschart) + 4H Divergenz
    if rsi_1d < 30:
        rsi_status, rsi_badge = "🟢 Stark überverkauft (< 30)", "badge-green"
        rsi_note = f"Tages-RSI bei {fmt_de(rsi_1d, 1)} – Verkäufer erschöpft, hohes Gegenbewegungspotenzial."
    elif rsi_1d < 50:
        rsi_status, rsi_badge = "🟡 Erholung unter 50er-Hürde", "badge-yellow"
        rsi_note = (
            f"Tages-RSI bei {fmt_de(rsi_1d, 1)} (30T-Tief: {fmt_de(rsi_1d_min30, 1)}). Verkaufsdruck lässt nach, "
            "aber erst über 50 übernehmen die Käufer klar das Momentum."
        )
    elif rsi_1d <= 70:
        rsi_status, rsi_badge = "🟢 Bullisches Momentum (> 50)", "badge-green"
        rsi_note = f"Tages-RSI bei {fmt_de(rsi_1d, 1)} – Käufer haben die Kontrolle, noch nicht überhitzt."
    else:
        rsi_status, rsi_badge = "🔴 Kurzfristig überkauft (> 70)", "badge-red"
        rsi_note = f"Tages-RSI bei {fmt_de(rsi_1d, 1)} – heiß gelaufen, Risiko für Gewinnmitnahmen steigt."

    div_4h = detect_rsi_divergence(df_4h, lookback=120)

    # 3. Übergeordneter Trendkanal (60-Tage-Steigung + GD 50 / GD 200)
    tail60 = d1.tail(60)
    x_reg = np.arange(len(tail60), dtype=float)
    slope_60 = float(np.polyfit(x_reg, tail60["Close"].values, 1)[0]) if len(tail60) >= 15 else 0.0
    slope_pct_60 = (slope_60 * len(tail60) / float(tail60["Close"].iloc[0])) * 100.0 if len(tail60) >= 15 and tail60["Close"].iloc[0] > 0 else 0.0

    if close_usd > sma50 and close_usd > sma200:
        chan_status, chan_badge = "🟢 Ausbruch / Aufwärtstrend", "badge-green"
        chan_note = f"Kurs über GD 50 ({fmt_de(sma50, 3)} $) und GD 200 ({fmt_de(sma200, 3)} $) – Bullen dominieren das Gesamtbild."
    elif slope_pct_60 < -4.0:
        chan_status, chan_badge = "🔴 Übergeordneter Abwärtskanal", "badge-red"
        chan_note = f"60-Tage-Trend noch abwärts gerichtet ({fmt_signed_de(slope_pct_60, 1, ' %')}). Erst ein Ausbruch über GD 50 ({fmt_de(sma50, 3)} $) beendet die Korrektur."
    else:
        chan_status, chan_badge = "🟡 Seitwärts / Bodenbildung", "badge-yellow"
        chan_note = f"Übergeordnete Stabilisierungsphase nahe GD 20 ({fmt_de(sma20, 3)} $) – Entscheidung am nächsten Ausbruch."

    # 4. Lange untere Kerzendochte (Käufer-Verteidigung)
    wick_count = 0
    lowest_wick_usd = float(tail14["Low"].min())
    for _, r in tail14.iterrows():
        tot_r = float(r["High"] - r["Low"])
        if tot_r > 0 and (tot_r / max(float(r["Close"]), 1e-6)) >= 0.015:
            body_low = float(min(r["Open"], r["Close"]))
            lower_wick = body_low - float(r["Low"])
            if (lower_wick / tot_r) >= 0.50 and float(r["Close"]) >= float(r["Low"]) + 0.55 * tot_r:
                wick_count += 1

    # 5. Volumen-Check (Kriterium 2 gegen Falschausbrüche)
    vol_now = float(d1["Volume"].iloc[-1]) if "Volume" in d1.columns else 0.0
    vol_avg20 = float(d1["Volume"].tail(20).mean()) if "Volume" in d1.columns else 1.0
    vol_ratio = vol_now / vol_avg20 if vol_avg20 > 0 else 1.0

    if vol_ratio >= 1.30:
        vol_status, vol_badge = f"🟢 Starkes Volumen ({fmt_de(vol_ratio, 2)}× Ø)", "badge-green"
        vol_note = "Spürbar anziehende Umsätze – echte Marktteilnehmer bewegen den Kurs (geringeres Fakeout-Risiko)."
    elif vol_ratio >= 0.85:
        vol_status, vol_badge = f"🟡 Normales Volumen ({fmt_de(vol_ratio, 2)}× Ø)", "badge-yellow"
        vol_note = "Durchschnittliches Handelsvolumen – bei einem Ausbruch auf einen deutlichen Volumenschub (> 1,3× Ø) achten."
    else:
        vol_status, vol_badge = f"🔴 Ausgetrocknetes Volumen ({fmt_de(vol_ratio, 2)}× Ø)", "badge-red"
        vol_note = "Dünnes Volumen (typisch mitten in einer engen Spanne). Ausbrüche bei dünnem Volumen sind oft Bullen- oder Bärenfallen!"

    # 6. Dynamische Live-Kursmarken (USD -> auch in EUR angezeigt)
    high_90 = float(d1["High"].tail(90).max())
    low_90 = float(d1["Low"].tail(90).min())

    # Psychologische 1,00-USD-Marke automatisch berücksichtigen, wenn XRP knapp darunter handelt
    breakout_usd = max(range_high_14, close_usd * 1.02)
    if 0.88 <= close_usd < 1.00 and breakout_usd < 1.03:
        breakout_usd = 1.00

    target1_usd = max(sma50, breakout_usd * 1.18)
    if target1_usd < breakout_usd * 1.08:
        target1_usd = breakout_usd * 1.18
    target2_usd = max(high_90 * 0.92, target1_usd * 1.16)

    demand_low_usd = min(range_low_14, close_usd * 0.96)
    breakdown_usd = demand_low_usd * 0.975
    risk1_usd = min(lowest_wick_usd, breakdown_usd * 0.97)
    risk2_usd = min(low_90 * 0.98, breakdown_usd * 0.93)

    # Kriterium 1 (Kerzenschluss) & Kriterium 3 (Rücktest-Status)
    last_closed_usd = float(d1["Close"].iloc[-2]) if len(d1) >= 2 else close_usd
    if last_closed_usd > breakout_usd:
        close_crit_status, close_crit_badge = "🟢 Ausbruch per Tagesschluss", "badge-green"
        retest_status, retest_badge = "🔵 Rücktest-Zone aktiv", "badge-blue"
        retest_note = f"Prüfe, ob die durchbrochene Marke bei {fmt_de(breakout_usd, 3)} $ von oben als neuer Boden hält."
    elif last_closed_usd < breakdown_usd:
        close_crit_status, close_crit_badge = "🔴 Bruch per Tagesschluss", "badge-red"
        retest_status, retest_badge = "🔴 Boden gebrochen", "badge-red"
        retest_note = f"Tagesschluss unter {fmt_de(breakdown_usd, 3)} $ – erst eine schnelle Rückeroberung entschärft das Risikoszenario."
    else:
        close_crit_status, close_crit_badge = "🟡 Noch innerhalb der Spanne", "badge-yellow"
        retest_status, retest_badge = "⚪ Warten auf Ausbruch", "badge-blue"
        retest_note = (
            f"Kurs pendelt zwischen {fmt_de(demand_low_usd, 3)} $ und {fmt_de(breakout_usd, 3)} $. "
            "Kein hektisches Handeln in der Mitte der Spanne – sauberen Kerzenschluss abwarten."
        )

    # Trendkanal-Linien (60T Regression +/- Kanalbreite für den Chart)
    x_arr = np.arange(len(tail60), dtype=float)
    if len(tail60) >= 15:
        m_ch, b_ch = np.polyfit(x_arr, tail60["Close"].values, 1)
        mid_line = m_ch * x_arr + b_ch
        upper_offset = float(np.percentile(tail60["High"].values - mid_line, 95))
        lower_offset = float(np.percentile(mid_line - tail60["Low"].values, 95))
        channel_df = pd.DataFrame(
            {
                "UPPER": mid_line + upper_offset,
                "LOWER": mid_line - lower_offset,
            },
            index=tail60.index,
        )
    else:
        channel_df = pd.DataFrame()

    return {
        "d1": d1,
        "d4": d4,
        "channel_df": channel_df,
        "usd_to_eur": usd_to_eur,
        "close_usd": close_usd,
        "close_eur": close_eur,
        "chg_24h": chg_24h,
        "chg_7d": chg_7d,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "rsi_1d": rsi_1d,
        "rsi_4h": rsi_4h,
        "rsi_status": rsi_status,
        "rsi_badge": rsi_badge,
        "rsi_note": rsi_note,
        "div_4h": div_4h,
        "range_high_14": range_high_14,
        "range_low_14": range_low_14,
        "range_width_14_pct": range_width_14_pct,
        "comp_status": comp_status,
        "comp_badge": comp_badge,
        "comp_note": comp_note,
        "chan_status": chan_status,
        "chan_badge": chan_badge,
        "chan_note": chan_note,
        "wick_count": wick_count,
        "lowest_wick_usd": lowest_wick_usd,
        "vol_ratio": vol_ratio,
        "vol_status": vol_status,
        "vol_badge": vol_badge,
        "vol_note": vol_note,
        "close_crit_status": close_crit_status,
        "close_crit_badge": close_crit_badge,
        "retest_status": retest_status,
        "retest_badge": retest_badge,
        "retest_note": retest_note,
        "levels": {
            "breakout_usd": breakout_usd,
            "target1_usd": target1_usd,
            "target2_usd": target2_usd,
            "demand_low_usd": demand_low_usd,
            "breakdown_usd": breakdown_usd,
            "risk1_usd": risk1_usd,
            "risk2_usd": risk2_usd,
        },
    }




# ==============================================================================
# 5B. BITCOIN 4-JAHRES-ZYKLUS, HALVING-COUNTDOWN, VERGLEICH & PROGNOSE
# ==============================================================================
BTC_HALVING_SCHEDULE = [
    {"cycle": 1, "date": dt.date(2012, 11, 28), "block": 210_000, "reward": 25.0, "exact": True},
    {"cycle": 2, "date": dt.date(2016, 7, 9), "block": 420_000, "reward": 12.5, "exact": True},
    {"cycle": 3, "date": dt.date(2020, 5, 11), "block": 630_000, "reward": 6.25, "exact": True},
    {"cycle": 4, "date": dt.date(2024, 4, 20), "block": 840_000, "reward": 3.125, "exact": True},
    {"cycle": 5, "date": dt.date(2028, 4, 15), "block": 1_050_000, "reward": 1.5625, "exact": False},
    {"cycle": 6, "date": dt.date(2032, 4, 10), "block": 1_260_000, "reward": 0.78125, "exact": False},
    {"cycle": 7, "date": dt.date(2036, 4, 5), "block": 1_470_000, "reward": 0.390625, "exact": False},
]


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_btc_block_height() -> Optional[int]:
    """Fetches current Bitcoin block height via mempool.space (fast timeout, safe fallback)."""
    headers = {"User-Agent": "Mozilla/5.0"}
    for url in (
        "https://mempool.space/api/blocks/tip/height",
        "https://blockchain.info/q/getblockcount",
    ):
        try:
            r = requests.get(url, headers=headers, timeout=(2.0, 3.0))
            if r.status_code == 200:
                val = int(r.text.strip())
                if val > 840_000:
                    return val
        except Exception:
            continue
    return None


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_btc_cycle_history() -> pd.DataFrame:
    """Fetches full daily BTC-USD history (2014–heute) for multi-cycle comparison & drawdown."""
    df = _download_history_plain("BTC-USD", period="max", interval="1d")
    if df.empty:
        df = _download_history_plain("BTC-USD", period="5y", interval="1d")
    return df


def analyze_btc_4y_cycle(
    df_btc: pd.DataFrame,
    usd_to_eur: float,
    macro_ampel: Optional[dict] = None,
    fg_value: Optional[int] = None,
) -> dict:
    today = dt.date.today()
    live_height = fetch_btc_block_height()

    cur_idx = 3
    if live_height is not None:
        for i, h in enumerate(BTC_HALVING_SCHEDULE):
            if live_height >= h["block"]:
                cur_idx = i
    else:
        for i, h in enumerate(BTC_HALVING_SCHEDULE):
            if today >= h["date"]:
                cur_idx = i

    cur_idx = min(cur_idx, len(BTC_HALVING_SCHEDULE) - 2)
    cur_halving = BTC_HALVING_SCHEDULE[cur_idx]
    next_halving = BTC_HALVING_SCHEDULE[cur_idx + 1]

    last_halving_date = cur_halving["date"]
    next_halving_date = next_halving["date"]
    blocks_remaining: Optional[int] = None
    halving_source = "Kalender-Schätzung (~4 Jahre)"

    if live_height is not None and live_height < next_halving["block"]:
        blocks_remaining = next_halving["block"] - live_height
        est_days = max(1, int(round(blocks_remaining * 10.0 / 1440.0)))
        next_halving_date = today + dt.timedelta(days=est_days)
        halving_source = f"Live-Blockhöhe #{live_height:,}".replace(",", ".")

    days_since_halving = max(0, (today - last_halving_date).days)
    days_to_next_halving = max(0, (next_halving_date - today).days)
    total_cycle_days = max(1, (next_halving_date - last_halving_date).days)
    cycle_progress = float(np.clip(days_since_halving / total_cycle_days, 0.0, 1.0))

    if days_since_halving < 270:
        phase_num = 1
        phase_name = "Phase 1: Halving & Vorlauf"
        phase_badge = "badge-blue"
        phase_short = "Angebotsverknappung setzt ein; Kurs stabilisiert sich und testet das alte Rekordhoch."
    elif days_since_halving < 560:
        phase_num = 2
        phase_name = "Phase 2: Bullenmarkt & Parabolik"
        phase_badge = "badge-green"
        phase_short = "Historisches Kernfenster (12–18 Monate nach Halving) für neue Allzeithochs und starke Trendphasen."
    elif days_since_halving < 950:
        phase_num = 3
        phase_name = "Phase 3: Bärenmarkt & Kapitulation"
        phase_badge = "badge-red"
        phase_short = "Starke Korrekturphase über ~12–14 Monate nach dem Zyklus-Hoch bis in den Bodenbereich."
    else:
        phase_num = 4
        phase_name = "Phase 4: Bodenbildung & Akkumulation"
        phase_badge = "badge-yellow"
        phase_short = "Zähe Seitwärts- und Bodenbildungsphase vor dem nächsten Halving – historisch attraktivstes Kauffester."

    d = add_technical_indicators(df_btc)
    last = d.iloc[-1]
    prev = d.iloc[-2] if len(d) >= 2 else last
    close_usd = float(last["Close"])
    close_eur = close_usd * usd_to_eur
    prev_usd = float(prev["Close"])
    chg_24h = ((close_usd / prev_usd) - 1.0) * 100.0 if prev_usd > 0 else 0.0

    sma50 = float(last["SMA50"]) if pd.notna(last["SMA50"]) else close_usd
    sma200 = float(last["SMA200"]) if pd.notna(last["SMA200"]) else close_usd
    rsi14 = float(last["RSI14"]) if pd.notna(last["RSI14"]) else 50.0
    is_golden_cross = sma50 > sma200
    above_sma200 = close_usd > sma200
    dist_sma200_pct = ((close_usd / sma200) - 1.0) * 100.0 if sma200 > 0 else 0.0

    cycle_start_ts = pd.Timestamp(last_halving_date)
    d_cycle = d[d.index >= cycle_start_ts].copy()
    if d_cycle.empty:
        d_cycle = d.tail(500).copy()

    ath_col = "High" if "High" in d_cycle.columns else "Close"
    low_col = "Low" if "Low" in d_cycle.columns else "Close"
    cycle_ath_idx = d_cycle[ath_col].idxmax()
    cycle_ath_usd = float(d_cycle.loc[cycle_ath_idx, ath_col])
    cycle_ath_eur = cycle_ath_usd * usd_to_eur
    cycle_ath_date = cycle_ath_idx.date()
    days_halving_to_ath = max(0, (cycle_ath_date - last_halving_date).days)

    drawdown_pct = ((close_usd / cycle_ath_usd) - 1.0) * 100.0 if cycle_ath_usd > 0 else 0.0
    needed_gain_pct = ((cycle_ath_usd / close_usd) - 1.0) * 100.0 if close_usd > 0 else 0.0

    d_post_ath = d_cycle[d_cycle.index >= cycle_ath_idx]
    if not d_post_ath.empty:
        post_low_idx = d_post_ath[low_col].idxmin()
        post_low_usd = float(d_post_ath.loc[post_low_idx, low_col])
        post_low_date = post_low_idx.date()
        days_ath_to_low = max(0, (post_low_date - cycle_ath_date).days)
        max_drawdown_pct = ((post_low_usd / cycle_ath_usd) - 1.0) * 100.0 if cycle_ath_usd > 0 else 0.0
    else:
        post_low_usd = close_usd
        post_low_date = today
        days_ath_to_low = 0
        max_drawdown_pct = drawdown_pct

    macro_score = float(macro_ampel["total_score"]) if macro_ampel else 50.0
    in_acc_window = (days_since_halving >= 900) or (phase_num == 3 and drawdown_pct <= -55.0)
    checks = [
        ("Zyklus-Zeitfenster (Später Bärenmarkt / Akkumulation)", in_acc_window),
        ("Attraktiver Abschlag (Drawdown mind. −55 % vom Zyklus-ATH)", drawdown_pct <= -55.0),
        ("Keine Überhitzung (Tages-RSI 14 unter 55)", rsi14 < 55.0),
        ("Langfristiger Trend dreht (Kurs über GD 200)", above_sma200),
        ("Trendbestätigung aktiv (Golden Cross: GD 50 > GD 200)", is_golden_cross),
        ("Makro-Ampel konstruktiv (Krypto-Rückenwind ≥ 45 / 100)", macro_score >= 45.0),
    ]
    check_score = sum(1 for _, ok in checks if ok)

    if phase_num in (3, 4) and drawdown_pct <= -55.0:
        if above_sma200 and is_golden_cross:
            eval_title = "🟢 Bodenbildung bestätigt – Trendwende Richtung nächstes Halving"
            eval_badge = "badge-green"
            eval_text = (
                f"Bitcoin notiert rund <strong>{fmt_de(abs(drawdown_pct), 1)} %</strong> unter dem Zyklus-Hoch "
                f"({fmt_de(cycle_ath_usd, 0)} $), hat aber bereits GD 200 und Golden Cross zurückerobert. "
                "Historisch markiert diese Kombination den Übergang von der Akkumulation in die frühe Erholungsphase."
            )
        elif above_sma200:
            eval_title = "🔵 Frühe Erholung – Akkumulationszone mit Rückenwind"
            eval_badge = "badge-blue"
            eval_text = (
                f"Mit <strong>{fmt_de(drawdown_pct, 1)} %</strong> Abschlag zum ATH liegt Bitcoin im historischen "
                "Value-Bereich und handelt wieder über der 200-Tage-Linie. Gestaffelte Käufe (DCA / Tranchen) "
                "bleiben im Vorfeld des nächsten Halvings statistisch attraktiv."
            )
        else:
            eval_title = "🟡 Akkumulationszone aktiv – Trend noch abwärts, Staffelkäufe sinnvoll"
            eval_badge = "badge-yellow"
            eval_text = (
                f"Bitcoin liegt <strong>{fmt_de(abs(drawdown_pct), 1)} %</strong> unter seinem Zyklus-ATH "
                f"({fmt_de(cycle_ath_usd, 0)} $ vom {cycle_ath_date.strftime('%d.%m.%Y')}) – historisch genau im "
                "klassischen Bodenbildungs-Fenster. Da der Kurs noch unter der 200-Tage-Linie "
                f"({fmt_de(sma200, 0)} $) notiert, sind weitere Rücksetzer jederzeit möglich: "
                "<strong>Nicht alles auf einmal investieren</strong>, sondern über Sparplan (DCA) oder Tranchen gestaffelt aufbauen."
            )
    elif phase_num == 2 and rsi14 >= 72.0:
        eval_title = "🔴 Späte Bullenmarkt-Phase / Überhitzung – Vorsicht vor Rücksetzern"
        eval_badge = "badge-red"
        eval_text = (
            f"Wir befinden uns im historischen Bullenmarkt-Fenster (Tag {days_since_halving} nach Halving) "
            f"bei einem überkauften RSI von <strong>{fmt_de(rsi14, 1)}</strong>. Neue Einmalkäufe bergen "
            "erhöhtes Rückschlagsrisiko – bestehende Gewinne schrittweise absichern."
        )
    elif phase_num in (1, 2) and above_sma200:
        eval_title = "🟢 Konstruktive Aufwärtsphase im 4-Jahres-Takt"
        eval_badge = "badge-green"
        eval_text = (
            f"Bitcoin bewegt sich oberhalb der 200-Tage-Linie ({fmt_de(sma200, 0)} $) in {phase_name}. "
            "Solange der übergeordnete Trend intakt bleibt, sprechen Zyklus-Struktur und Technik für Halten "
            "und selektive Nachkäufe bei Rücksetzern."
        )
    else:
        eval_title = "🟡 Übergangsphase – Abwarten & Schlüsselmarken beobachten"
        eval_badge = "badge-yellow"
        eval_text = (
            f"Aktuell gemischtes Bild in {phase_name} (Drawdown {fmt_de(drawdown_pct, 1)} %, "
            f"RSI {fmt_de(rsi14, 1)}). Erst ein tieferer Rücksetzer in die Akkumulationszone (ab −60 %) "
            "oder eine klare Rückeroberung der 200-Tage-Linie liefert ein starkes Chance-Risiko-Verhältnis."
        )

    if macro_ampel:
        eval_text += (
            f"<br><span style='color:#93a1bc; font-size:0.86rem;'>Makro-Abgleich: Krypto-Rückenwind-Score aktuell bei "
            f"<strong>{fmt_de(macro_score, 1)} / 100</strong> ({macro_ampel['overall_label']}).</span>"
        )

    next_cycle_num = next_halving["cycle"]
    next_bull_start = next_halving_date + dt.timedelta(days=365)
    next_bull_end = next_halving_date + dt.timedelta(days=560)
    next_bear_start = next_halving_date + dt.timedelta(days=580)
    next_bear_end = next_halving_date + dt.timedelta(days=960)

    anchor_low_date = post_low_date if drawdown_pct <= -35.0 else today
    ath_rec_opt = anchor_low_date + dt.timedelta(days=469)
    ath_rec_base = anchor_low_date + dt.timedelta(days=650)
    ath_rec_cons = anchor_low_date + dt.timedelta(days=771)

    roadmap_rows = [
        {
            "Zeitraum": f"Jetzt – {next_halving_date.strftime('%b %Y')}",
            "Zyklus & Phase": f"Zyklus {cur_halving['cycle']} · Ende Bärenmarkt & Akkumulation",
            "Typisches Marktverhalten": "Hohe Unsicherheit, zähe Bodenbildung, nochmalige Tief-Tests möglich",
            "Einordnung": "🟢 Beste Kauf- & Aufbauzone (DCA / Tranchen)",
        },
        {
            "Zeitraum": f"ca. {next_halving_date.strftime('%d.%m.%Y')}",
            "Zyklus & Phase": f"Start Zyklus {next_cycle_num} · {next_cycle_num}. Halving ({next_halving['reward']} BTC/Block)",
            "Typisches Marktverhalten": "Halbierung der Neuausgabe; historisch Startschuss für nachhaltige Erholung",
            "Einordnung": "🔵 Letzte Nachkäufe vor Trendbeschleunigung",
        },
        {
            "Zeitraum": f"{ath_rec_opt.strftime('%b %Y')} – {ath_rec_cons.strftime('%b %Y')}",
            "Zyklus & Phase": f"Zyklus {next_cycle_num} · Rückkehr zum alten ATH",
            "Typisches Marktverhalten": f"Überwinden der alten Rekordmarke (~{fmt_de(cycle_ath_usd, 0)} $) je nach Makrolage",
            "Einordnung": "🟡 Halten & Positionen laufen lassen",
        },
        {
            "Zeitraum": f"{next_bull_start.strftime('%b %Y')} – {next_bull_end.strftime('%b %Y')}",
            "Zyklus & Phase": f"Zyklus {next_cycle_num} · Historisches Bullenmarkt-Fenster",
            "Typisches Marktverhalten": "12–18 Monate nach Halving; starke Kapitalzuflüsse & mediale Euphorie",
            "Einordnung": "🟠 Schrittweise Teilgewinnmitnahmen prüfen",
        },
        {
            "Zeitraum": f"{next_bear_start.strftime('%b %Y')} – {next_bear_end.strftime('%b %Y')}",
            "Zyklus & Phase": f"Zyklus {next_cycle_num} · Nächstes Bärenmarkt-Risiko",
            "Typisches Marktverhalten": "Historisch 55–75 % Korrektur nach dem Zyklus-Hoch",
            "Einordnung": "🔴 Kapital sichern & Cash für nächsten Zyklus halten",
        },
    ]

    scenarios_rows = [
        {
            "Szenario": "🟢 Optimistisch (Schnelle Erholung)",
            "Historische Referenz": "Zyklus 2022 (~469 Tage Tief → ATH)",
            "Erwartetes neues ATH": f"ca. {ath_rec_opt.strftime('%b %Y')}",
            "Potenzielles Hoch (USD)": f"{fmt_de(cycle_ath_usd * 1.50, 0)} – {fmt_de(cycle_ath_usd * 1.85, 0)} $",
            "Potenzielles Hoch (EUR)": f"{fmt_de(cycle_ath_eur * 1.50, 0)} – {fmt_de(cycle_ath_eur * 1.85, 0)} €",
            "Wahrscheinlichkeit": "ca. 20–25 %",
        },
        {
            "Szenario": "🔵 Basisszenario (4-Jahres-Rhythmus)",
            "Historische Referenz": "Zyklus 2018/2022 (~600–716 Tage)",
            "Erwartetes neues ATH": f"ca. {ath_rec_base.strftime('%b %Y')}",
            "Potenzielles Hoch (USD)": f"{fmt_de(cycle_ath_usd * 1.25, 0)} – {fmt_de(cycle_ath_usd * 1.55, 0)} $",
            "Potenzielles Hoch (EUR)": f"{fmt_de(cycle_ath_eur * 1.25, 0)} – {fmt_de(cycle_ath_eur * 1.55, 0)} €",
            "Wahrscheinlichkeit": "ca. 50–60 %",
        },
        {
            "Szenario": "🟡 Konservativ / Verzögert",
            "Historische Referenz": "Zyklus 2014 (~771 Tage) / Makro-Bremse",
            "Erwartetes neues ATH": f"ab {ath_rec_cons.strftime('%b %Y')} oder später",
            "Potenzielles Hoch (USD)": f"{fmt_de(cycle_ath_usd * 1.05, 0)} – {fmt_de(cycle_ath_usd * 1.28, 0)} $",
            "Potenzielles Hoch (EUR)": f"{fmt_de(cycle_ath_eur * 1.05, 0)} – {fmt_de(cycle_ath_eur * 1.28, 0)} €",
            "Wahrscheinlichkeit": "ca. 20–25 %",
        },
    ]

    bear_history_rows = [
        {
            "Bärenmarkt": "2014 (Zyklus 1)",
            "Vorheriges ATH": "~1.130 $ (Dez. 2013)",
            "Tiefpunkt": "~170 $ (Jan. 2015)",
            "Max. Verlust": "−84 bis −85 %",
            "Dauer Hoch → Tief": "~410 Tage",
            "Erholung Tief → ATH": "771 Tage (Feb. 2017)",
        },
        {
            "Bärenmarkt": "2018 (Zyklus 2)",
            "Vorheriges ATH": "~19.800 $ (Dez. 2017)",
            "Tiefpunkt": "~3.200 $ (Dez. 2018)",
            "Max. Verlust": "−83 %",
            "Dauer Hoch → Tief": "364 Tage",
            "Erholung Tief → ATH": "716 Tage (Dez. 2020)",
        },
        {
            "Bärenmarkt": "2022 (Zyklus 3)",
            "Vorheriges ATH": "67.600 $ (Nov. 2021)",
            "Tiefpunkt": "15.800 $ (Nov. 2022)",
            "Max. Verlust": "−77 %",
            "Dauer Hoch → Tief": "378 Tage",
            "Erholung Tief → ATH": "469 Tage (März 2024)",
        },
        {
            "Bärenmarkt": f"Aktuell (Zyklus {cur_halving['cycle']} · Live)",
            "Vorheriges ATH": f"{fmt_de(cycle_ath_usd, 0)} $ ({cycle_ath_date.strftime('%d.%m.%Y')})",
            "Tiefpunkt": f"{fmt_de(post_low_usd, 0)} $ ({post_low_date.strftime('%d.%m.%Y')}, vorl.)",
            "Max. Verlust": f"{fmt_de(max_drawdown_pct, 1)} % (aktuell {fmt_de(drawdown_pct, 1)} %)",
            "Dauer Hoch → Tief": f"{days_ath_to_low} Tage",
            "Erholung Tief → ATH": f"offen (Modell: {ath_rec_opt.strftime('%b %Y')}–{ath_rec_cons.strftime('%b %Y')})",
        },
    ]

    cycle_curves: Dict[str, pd.DataFrame] = {}
    compare_defs = [
        ("Zyklus 2 (2016–2020)", dt.date(2016, 7, 9), dt.date(2020, 5, 11)),
        ("Zyklus 3 (2020–2024)", dt.date(2020, 5, 11), dt.date(2024, 4, 20)),
        (f"Zyklus {cur_halving['cycle']} (Aktuell · Live)", last_halving_date, next_halving_date),
    ]
    for label_c, start_d, end_d in compare_defs:
        sub = d[(d.index >= pd.Timestamp(start_d)) & (d.index <= pd.Timestamp(end_d))].copy()
        if not sub.empty and len(sub) >= 5:
            base_px = float(sub["Close"].iloc[0])
            if base_px > 0:
                sub["DAY"] = (sub.index - pd.Timestamp(start_d)).days
                sub["MULT"] = sub["Close"] / base_px
                cycle_curves[label_c] = sub[["DAY", "MULT", "Close"]]

    return {
        "df": d,
        "cycle_num": cur_halving["cycle"],
        "next_cycle_num": next_cycle_num,
        "cur_reward": cur_halving["reward"],
        "next_reward": next_halving["reward"],
        "last_halving_date": last_halving_date,
        "next_halving_date": next_halving_date,
        "halving_source": halving_source,
        "live_height": live_height,
        "blocks_remaining": blocks_remaining,
        "days_since_halving": days_since_halving,
        "days_to_next_halving": days_to_next_halving,
        "total_cycle_days": total_cycle_days,
        "cycle_progress": cycle_progress,
        "phase_num": phase_num,
        "phase_name": phase_name,
        "phase_badge": phase_badge,
        "phase_short": phase_short,
        "close_usd": close_usd,
        "close_eur": close_eur,
        "chg_24h": chg_24h,
        "sma50": sma50,
        "sma200": sma200,
        "rsi14": rsi14,
        "is_golden_cross": is_golden_cross,
        "above_sma200": above_sma200,
        "dist_sma200_pct": dist_sma200_pct,
        "cycle_ath_usd": cycle_ath_usd,
        "cycle_ath_eur": cycle_ath_eur,
        "cycle_ath_date": cycle_ath_date,
        "days_halving_to_ath": days_halving_to_ath,
        "post_low_usd": post_low_usd,
        "post_low_date": post_low_date,
        "days_ath_to_low": days_ath_to_low,
        "max_drawdown_pct": max_drawdown_pct,
        "drawdown_pct": drawdown_pct,
        "needed_gain_pct": needed_gain_pct,
        "checks": checks,
        "check_score": check_score,
        "eval_title": eval_title,
        "eval_badge": eval_badge,
        "eval_text": eval_text,
        "roadmap_df": pd.DataFrame(roadmap_rows),
        "scenarios_df": pd.DataFrame(scenarios_rows),
        "bear_history_df": pd.DataFrame(bear_history_rows),
        "cycle_curves": cycle_curves,
    }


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
# 7. SIDEBAR NAVIGATION (12 ANSICHTEN – V11 MIT OPTIMIERTER CHART-DARSTELLUNG)
# ==============================================================================
NAV_OPTIONS = [
    "📊 Einzelanalyse",
    "🌊 Panik-Welle & Einstieg",
    "🌐 Index-Scanner",
    "🧭 Rezessions-Barometer",
    "🔍 Scanner",
    "🎯 Swing & Trend Trading",
    "₿ Krypto Makro & ETF Flows",
    "⏳ BTC 4-Jahres-Zyklus",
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
1. **Panik-Welle** → Marktphase, globale Marktbreite (88 %) & Einstieg  
2. **Scanner** → Kaufsignale, Golden Cross & Qualität im Rabatt  
3. **Swing & Trend Trading** → Tägliche Setups & fertige Broker-Orderdaten  
4. **Einzelanalyse** → 3-Fragen-Qualität, Chart & Kursmarken  
5. **Makro & Krypto** → DXY, Fed, BTC- & XRP-Checks  
6. **BTC 4-Jahres-Zyklus** → Phase, Fortschritt, Vergleich & Prognose  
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
                        annotation_bgcolor="rgba(15, 23, 42, 0.88)",
                    )

            raw_y = [float(df_plot["Low"].min()), float(df_plot["High"].max())]
            if show_levels_on_chart:
                raw_y.extend([res["stop_loss"], res["target_1"], res["resistance_key"]])
            y_vals = [v for v in raw_y if pd.notna(v) and np.isfinite(v)]
            y_axis_cfg = dict(title="Kurs in EUR (€)")
            if y_vals:
                y_span = max(max(y_vals) - min(y_vals), max(y_vals) * 0.04)
                y_axis_cfg["range"] = [min(y_vals) - y_span * 0.08, max(y_vals) + y_span * 0.08]

            apply_chart_layout(
                fig,
                height=520,
                right_pad_ratio=0.12,
                price_tag=f"{fmt_de(res['close_eur'])} €",
                price_tag_color="#38bdf8",
                price_tag_y=res["close_eur"],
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
            p_min = float(df_plot["Low"].min())
            p_max = float(df_plot["High"].max())
            p_span = max(p_max - p_min, p_max * 0.04)
            apply_chart_layout(
                fig,
                height=710,
                right_pad_ratio=0.12,
                price_tag=f"{fmt_de(res['close_eur'])} €",
                price_tag_color="#22c55e" if res["chg_1d"] >= 0 else "#ef4444",
                price_tag_y=res["close_eur"],
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
            )
            fig.update_yaxes(title_text="Kurs (€)", range=[p_min - p_span * 0.08, p_max + p_span * 0.08], row=1, col=1)
            fig.update_yaxes(title_text="RSI", range=[10, 90], row=2, col=1)
            fig.update_yaxes(title_text="MACD", row=3, col=1)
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

        # 🦊 Qualitäts- & Panik-Check (3-Fragen-Filter + Echter Schaden vs. dünne Panik)
        qp = evaluate_quality_and_panic(df_raw, info, fx_eur)
        st.markdown("### 🦊 Qualitäts- & Panik-Check (Panik ist nur bei Qualität ein Rabatt!)")
        st.markdown(
            f"""
            <div class="judgment-box">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                    <span style="font-size:1.03rem; font-weight:700; color:#ffffff;">Qualitäts-Rabatt-Urteil: {qp['combo_verdict']}</span>
                    <span class="{qp['q_badge']}">Qualitäts-Score: {qp['quality_score']} / 100 · GD200-Abstand: {fmt_signed_de(qp['dist_sma200_pct'], 1, ' %')}</span>
                </div>
                <div style="color:#cbd5e1; font-size:0.90rem; line-height:1.55;">
                    {qp['combo_detail']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        qc1, qc2, qc3, qc4 = st.columns(4)
        with qc1:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">1️⃣ Wächst der Umsatz?</div>
                    <div style="font-size:1.12rem; font-weight:700; color:#fff; margin-bottom:4px;">{qp['q1_icon']} {qp['q1_txt']}</div>
                    <div class="fred-card-sub">Umsatzwachstum (YoY) laut letztem Quartalsbericht</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with qc2:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">2️⃣ Wächst der Gewinn?</div>
                    <div style="font-size:1.12rem; font-weight:700; color:#fff; margin-bottom:4px;">{qp['q2_icon']} {qp['q2_txt']}</div>
                    <div class="fred-card-sub">Gewinnwachstum – schützt vor schrumpfenden Firmen</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with qc3:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">3️⃣ Profitabilität &amp; Cash</div>
                    <div style="font-size:1.02rem; font-weight:700; color:#fff; margin-bottom:4px;">{qp['q3_icon']} {qp['q3_txt']}</div>
                    <div class="fred-card-sub">{qp['cash_icon']} {qp['cash_txt']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with qc4:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">🌙 Echter Schaden vs. Panik</div>
                    <span class="{qp['vol_panic_badge']}">{qp['vol_panic_status']}</span>
                    <div class="fred-card-sub">{qp['vol_panic_note']}</div>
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
# VIEW 1B: 🌊 PANIK-WELLE & EINSTIEGS-TIMING (WELLENVERLAUF + S&P GD200 SEIT 1950)
# ==============================================================================
elif selected_view == "🌊 Panik-Welle & Einstieg":
    st.title("🌊 Markt-Panik-Welle & Einstiegs-Timing")

    pw_h1, pw_h2 = st.columns([3.6, 1.0])
    with pw_h1:
        st.caption(
            "Zeigt die aktuelle Markt-Angst als klaren Wellenverlauf (Keine Panik → Große Panik), prüft die "
            "globale Marktbreite (BofA 88-%-Regel über 36 Länder) und die historische S&P-500-GD-200-Statistik seit 1950."
        )
    with pw_h2:
        if st.button("🔄 Welle aktualisieren", width="stretch"):
            fetch_panic_wave_bundle.clear()
            compute_spx_gd200_since_1950.clear()
            fetch_and_compute_global_breadth.clear()
            st.rerun()

    with st.spinner("Berechne Live-Panik-Welle (VIX, VIX3M, S&P 500 & GD 200)..."):
        pw_bundle = fetch_panic_wave_bundle()
        pw = compute_panic_wave(pw_bundle)

    if not pw.get("ok"):
        st.error("Aktuell konnten keine VIX- und S&P-500-Daten für die Panik-Welle geladen werden.")
    else:
        # Kopfzeile: Live-Panik-Tacho + Phasen-Einordnung
        top_l, top_r = st.columns([1.15, 1.45])
        with top_l:
            fig_pw_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pw["cur_wave"],
                    number={"suffix": " / 100", "font": {"size": 36, "color": "#ffffff"}},
                    title={"text": "<b>AKTUELLE PANIK-WELLE</b>", "font": {"size": 15}},
                    gauge={
                        "axis": {"range": [0, 100], "tickvals": [0, 25, 50, 70, 100]},
                        "bar": {"color": pw["phase_color"], "thickness": 0.28},
                        "steps": [
                            {"range": [0, 25], "color": "rgba(34, 197, 94, 0.28)"},
                            {"range": [25, 50], "color": "rgba(56, 189, 248, 0.24)"},
                            {"range": [50, 70], "color": "rgba(234, 179, 8, 0.28)"},
                            {"range": [70, 100], "color": "rgba(239, 68, 68, 0.32)"},
                        ],
                    },
                )
            )
            apply_chart_layout(fig_pw_g, height=255, margin=dict(l=20, r=20, t=48, b=10))
            st.plotly_chart(fig_pw_g, width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                "0–24 🟢 Keine Panik · 25–49 🔵 Normale Unruhe · 50–69 🟡 Erhöhte Angst · 70–100 🔴 Große Panik (Rabatt-Zone)"
            )

        with top_r:
            st.markdown(
                f"""
                <div class="judgment-box" style="margin-top: 10px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                        <span style="font-size:1.06rem; font-weight:700; color:#ffffff;">Aktuelle Phase: {pw['phase_title']}</span>
                        <span class="{pw['phase_badge']}">5T-Trend: {fmt_signed_de(pw['delta_5d'], 1)} Pkt.</span>
                    </div>
                    <div style="color:#cbd5e1; font-size:0.92rem; line-height:1.55;">
                        {pw['phase_action']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # 4 kompakte Wellen-Treiber-Karten
            wc1, wc2 = st.columns(2)
            with wc1:
                vix_b = "badge-red" if pw["cur_vix"] >= 25 else ("badge-yellow" if pw["cur_vix"] >= 18 else "badge-green")
                vix_t = "Hohe Angst" if pw["cur_vix"] >= 25 else ("Leicht erhöht" if pw["cur_vix"] >= 18 else "Entspannt")
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">😱 VIX Angst-Barometer (45 %)</div>
                        <div style="font-size:1.20rem; font-weight:700; color:#fff; margin-bottom:4px;">{fmt_de(pw['cur_vix'], 2)} Pkt.</div>
                        <span class="{vix_b}">{vix_t}</span>
                        <div class="fred-card-sub">15T-Wellen-Peak: {fmt_de(pw['peak_15d'], 1)} · 60T-Peak: {fmt_de(pw['peak_60d'], 1)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with wc2:
                r_v = pw["cur_ratio"]
                if r_v is not None:
                    r_b = "badge-red" if r_v >= 1.0 else ("badge-yellow" if r_v >= 0.93 else "badge-green")
                    r_t = "Akute Panik-Inversion (>1,0)!" if r_v >= 1.0 else ("Anspannung" if r_v >= 0.93 else "Normal")
                    r_val_s = fmt_de(r_v, 3)
                else:
                    r_b, r_t, r_val_s = "badge-blue", "Proxy aktiv", "—"
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">⚡ Akut-Stress VIX / VIX3M (20 %)</div>
                        <div style="font-size:1.20rem; font-weight:700; color:#fff; margin-bottom:4px;">{r_val_s}</div>
                        <span class="{r_b}">{r_t}</span>
                        <div class="fred-card-sub">&gt; 1,00 = kurzfristige Panik größer als 3M-Erwartung (Kapitulation)</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            wc3, wc4 = st.columns(2)
            with wc3:
                g_b = "badge-red" if pw["cur_dist_200"] < 0 else ("badge-yellow" if pw["cur_dist_200"] < 3.0 else "badge-green")
                g_t = "Unter GD 200 (Rabatt/Warnung)" if pw["cur_dist_200"] < 0 else ("Nahe GD 200" if pw["cur_dist_200"] < 3.0 else "Über GD 200")
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">📉 S&amp;P 500 vs. GD 200 (20 %)</div>
                        <div style="font-size:1.20rem; font-weight:700; color:#fff; margin-bottom:4px;">{fmt_signed_de(pw['cur_dist_200'], 2, ' %')}</div>
                        <span class="{g_b}">{g_t}</span>
                        <div class="fred-card-sub">S&amp;P: {fmt_de(pw['cur_spx'], 0)} Pkt. · GD 200: {fmt_de(pw['cur_sma200'], 0)} Pkt.</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with wc4:
                d_b = "badge-red" if pw["cur_dd_52w"] <= -10.0 else ("badge-yellow" if pw["cur_dd_52w"] <= -5.0 else "badge-green")
                d_t = "Korrektur (≤ −10 %)" if pw["cur_dd_52w"] <= -10.0 else ("Rücksetzer" if pw["cur_dd_52w"] <= -5.0 else "Nahe Hoch")
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">🔻 Abstand 52W-Hoch (15 %)</div>
                        <div style="font-size:1.20rem; font-weight:700; color:#fff; margin-bottom:4px;">{fmt_de(pw['cur_dd_52w'], 1, ' %')}</div>
                        <span class="{d_b}">{d_t}</span>
                        <div class="fred-card-sub">Zeigt den aktuellen Marktrabatt vom Jahreshoch</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # ----------------------------------------------------------------------
        # DER WELLENVERLAUF: PANIK-WELLE (0-100) + S&P 500 (GD 200) SYNCHRON
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 🌊 Panik-Wellenverlauf: Von „Keine Panik“ bis „Große Panik“ (Einstiegs-Kompass)")

        pw_tf = st.radio(
            "Zeitraum für den Wellenverlauf",
            ["6 Monate", "1 Jahr", "2 Jahre", "5 Jahre"],
            horizontal=True,
            index=2,
            key="panic_wave_tf",
        )
        pw_days = {"6 Monate": 130, "1 Jahr": 252, "2 Jahre": 504, "5 Jahre": 1260}[pw_tf]
        df_pw_plot = pw["df"].tail(pw_days).copy()

        fig_wave = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.07,
            row_heights=[0.56, 0.44],
            subplot_titles=(
                "Panik-Welle (0 = Keine Panik · 100 = Große Panik / Kapitulation)",
                "S&P 500 Kursverlauf vs. 200-Tage-Linie (GD 200) – Vergleich historischer Einstiegspunkte",
            ),
        )

        # Farbig hinterlegte Panik-Zonen im Wellen-Chart
        fig_wave.add_hrect(y0=0, y1=25, fillcolor="rgba(34, 197, 94, 0.10)", line_width=0, row=1, col=1)
        fig_wave.add_hrect(y0=25, y1=50, fillcolor="rgba(56, 189, 248, 0.08)", line_width=0, row=1, col=1)
        fig_wave.add_hrect(y0=50, y1=70, fillcolor="rgba(234, 179, 8, 0.12)", line_width=0, row=1, col=1)
        fig_wave.add_hrect(y0=70, y1=100, fillcolor="rgba(239, 68, 68, 0.16)", line_width=0, row=1, col=1)

        # Klare Zonen-Beschriftungen direkt im Chart
        for y_line, lbl_txt, col_hex in [
            (70, "🔴 Große Panik (≥ 70) – Historische Rabatt- & Einstiegs-Zone", "#f87171"),
            (50, "🟡 Erhöhte Angst (50–69) – Erste Qualitäts-Rabatte prüfen", "#facc15"),
            (25, "🟢 Keine Panik (< 25) – Ruhige See / Halten", "#4ade80"),
        ]:
            fig_wave.add_hline(
                y=y_line,
                line_dash="dot",
                line_color=col_hex,
                line_width=1.1,
                annotation_text=f" {lbl_txt}",
                annotation_position="top left",
                annotation_font=dict(color=col_hex, size=10),
                annotation_bgcolor="rgba(15, 23, 42, 0.78)",
                row=1,
                col=1,
            )

        # Rohe Panik-Spitzen leicht transparent + geglättete Panik-Welle markant
        fig_wave.add_trace(
            go.Scatter(
                x=df_pw_plot.index,
                y=df_pw_plot["PANIC_RAW"],
                mode="lines",
                name="Tages-Panik (Rohwert)",
                line=dict(color="rgba(248, 113, 113, 0.35)", width=1.1),
                hovertemplate="Tages-Panik: %{y:.1f} / 100<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig_wave.add_trace(
            go.Scatter(
                x=df_pw_plot.index,
                y=df_pw_plot["PANIC_WAVE"],
                mode="lines",
                name="🌊 Panik-Welle (geglättet)",
                line=dict(color="#f97316", width=2.8),
                fill="tozeroy",
                fillcolor="rgba(249, 115, 22, 0.16)",
                hovertemplate="<b>Panik-Welle</b>: %{y:.1f} / 100<extra></extra>",
            ),
            row=1,
            col=1,
        )



        # Lokale große Panik-Peaks (>= 65) im Chart als Einstiegs-Referenz hervorheben
        wave_vals = df_pw_plot["PANIC_WAVE"].values
        wave_idx = df_pw_plot.index
        peak_xs, peak_ys, peak_spx = [], [], []
        last_pk_i = -35
        for i in range(5, len(wave_vals) - 5):
            if wave_vals[i] >= 65.0 and wave_vals[i] == np.max(wave_vals[i - 5 : i + 6]) and (i - last_pk_i) >= 30:
                peak_xs.append(wave_idx[i])
                peak_ys.append(float(wave_vals[i]))
                peak_spx.append(float(df_pw_plot["SPX"].iloc[i]))
                last_pk_i = i

        if peak_xs:
            fig_wave.add_trace(
                go.Scatter(
                    x=peak_xs,
                    y=peak_ys,
                    mode="markers",
                    name="⚡ Historischer Panik-Peak",
                    marker=dict(symbol="diamond", size=10, color="#ef4444", line=dict(width=1.5, color="#ffffff")),
                    hovertemplate="<b>Panik-Peak</b><br>Datum: %{x|%d.%m.%Y}<br>Welle: %{y:.1f}/100<extra></extra>",
                ),
                row=1,
                col=1,
            )

        # Row 2: S&P 500 + GD 200
        fig_wave.add_trace(
            go.Scatter(
                x=df_pw_plot.index,
                y=df_pw_plot["SPX"],
                mode="lines",
                name="S&P 500",
                line=dict(color="#38bdf8", width=2.2),
                hovertemplate="<b>S&P 500</b>: %{y:,.0f} Pkt.<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig_wave.add_trace(
            go.Scatter(
                x=df_pw_plot.index,
                y=df_pw_plot["SMA200"],
                mode="lines",
                name="GD 200 (200-Tage-Linie)",
                line=dict(color="#a855f7", width=1.8, dash="dot"),
                hovertemplate="GD 200: %{y:,.0f} Pkt.<extra></extra>",
            ),
            row=2,
            col=1,
        )
        if peak_xs:
            fig_wave.add_trace(
                go.Scatter(
                    x=peak_xs,
                    y=peak_spx,
                    mode="markers",
                    name="S&P-Stand am Panik-Peak",
                    marker=dict(symbol="triangle-up", size=12, color="#22c55e", line=dict(width=1.2, color="#ffffff")),
                    hovertemplate="<b>Einstieg am Panik-Peak</b><br>Datum: %{x|%d.%m.%Y}<br>S&P 500: %{y:,.0f} Pkt.<extra></extra>",
                ),
                row=2,
                col=1,
            )

        apply_chart_layout(
            fig_wave,
            height=660,
            right_pad_ratio=0.11,
            price_tag=f"Welle: {fmt_de(pw['cur_wave'], 1)}",
            price_tag_color=pw["phase_color"],
            price_tag_y=pw["cur_wave"],
            price_tag_row=1,
            hovermode="x unified",
        )
        # Aktueller S&P-500-Stand zusätzlich sauber im 2. Panel rechts markieren
        fig_wave.add_annotation(
            x=df_pw_plot.index[-1],
            y=pw["cur_spx"],
            xref="x2",
            yref="y2",
            text=f"<b>{fmt_de(pw['cur_spx'], 0)} Pkt.</b>",
            showarrow=False,
            xanchor="left",
            yanchor="middle",
            xshift=10,
            font=dict(color="#ffffff", size=11),
            bgcolor="rgba(15, 23, 42, 0.94)",
            bordercolor="#38bdf8",
            borderwidth=1.4,
            borderpad=4,
        )
        fig_wave.add_trace(
            go.Scatter(
                x=[df_pw_plot.index[-1]],
                y=[pw["cur_spx"]],
                mode="markers",
                marker=dict(size=9, color="#ffffff", line=dict(width=2.5, color="#38bdf8")),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )
        spx_min = float(df_pw_plot["SPX"].min())
        spx_max = float(df_pw_plot["SPX"].max())
        spx_sp = max(spx_max - spx_min, spx_max * 0.04)
        fig_wave.update_yaxes(title_text="Panik-Welle (0–100)", range=[0, 102], row=1, col=1)
        fig_wave.update_yaxes(title_text="S&P 500 (Pkt.)", range=[spx_min - spx_sp * 0.08, spx_max + spx_sp * 0.08], row=2, col=1)
        st.plotly_chart(fig_wave, width="stretch", config=PLOTLY_CONFIG)

        st.markdown(
            """
            <div class="crypto-explain-box">
                <strong>🧭 So nutzt du die Panik-Welle für dein Einstiegs-Timing:</strong><br>
                • <strong>Welle unten (🟢 0–24, Keine Panik):</strong> Der Markt ist sorglos – laufende Positionen halten, Cash aufbauen.<br>
                • <strong>Welle steigt (🟠 50–69, Aufziehender Sturm):</strong> Die Angst nimmt zu – schau in den <strong>🔍 Scanner → Tab „🦊 Panik-Rabatt auf Qualität“</strong>, welche Qualitätsfirmen an ihre GD 200 fallen.<br>
                • <strong>Welle ganz oben &amp; knickt ab (🔴 → 🎯 70+):</strong> Historisch entstehen genau bei den roten Diamanten (und den grünen Dreiecken im S&amp;P 500 darunter) die besten mehrjährigen Einstiegsrabatte – <strong>aber nur bei Qualitätsunternehmen mit echtem Wachstum &amp; hohen Margen!</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # ----------------------------------------------------------------------
        # HISTORISCHE S&P-500-GD-200-STATISTIK SEIT 1950 + REZESSIONS-ABGLEICH
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 📊 Live-Studie: Was passiert, wenn der S&P 500 unter die 200-Tage-Linie fällt?")

        with st.spinner("Berechne S&P-500-GD-200-Statistik seit 1950..."):
            gd_stats = compute_spx_gd200_since_1950()
            try:
                rec_score_now, _ = compute_recession_indicators()
            except Exception:
                rec_score_now = None

        if gd_stats.get("ok"):
            gs1, gs2, gs3, gs4 = st.columns(4)
            gs1.metric(
                f"GD-200-Brüche seit {gd_stats['start_year']}",
                f"{gd_stats['total']} Fälle",
                "Nach ≥ 3 Monaten über GD 200",
            )
            gs2.metric(
                "1 Jahr später im Plus",
                f"{gd_stats['wins']} von {gd_stats['total']} ({fmt_de(gd_stats['win_rate'], 1)} %)",
                "Historische Trefferquote",
            )
            gs3.metric(
                "Ø Rendite nach 12 Monaten",
                fmt_signed_de(gd_stats["avg_ret"], 1, " %"),
                f"Median: {fmt_signed_de(gd_stats['med_ret'], 1, ' %')}",
            )
            gs4.metric(
                f"Bärenmarkt-Fälle ({gd_stats['losses']}×)",
                fmt_signed_de(gd_stats["avg_loss"], 1, " %"),
                "z. B. 2000, 2007, 2022",
            )

            # Automatischer Abgleich mit dem Rezessions-Barometer
            if rec_score_now is not None:
                if rec_score_now >= 50:
                    rec_hint = (
                        f"⚠️ <strong>Rezessions-Abgleich (Score {fmt_de(rec_score_now, 1)}/100 – Erhöht/Hoch):</strong> "
                        "Da das Rezessions-Barometer bereits Warnsignale sendet, besteht ein höheres Risiko, dass ein GD-200-Bruch "
                        "zu den selteneren Bärenmarkt-Fällen gehört → <strong>besonders langsam staffeln (z. B. 3–4 Tranchen) und streng auf Qualität achten!</strong>"
                    )
                else:
                    rec_hint = (
                        f"✅ <strong>Rezessions-Abgleich (Score {fmt_de(rec_score_now, 1)}/100 – Entspannt/Moderat):</strong> "
                        "Das Rezessions-Barometer zeigt aktuell keine akute Wirtschaftskrise – historisch endeten GD-200-Rücksetzer "
                        "ohne Rezession überwiegend in der positiven Mehrheit (+10 % nach 12 Monaten)."
                    )
                st.markdown(
                    f'<div class="info-callout" style="margin-top:8px; margin-bottom:12px;">{rec_hint}</div>',
                    unsafe_allow_html=True,
                )

            with st.expander("📋 Alle historischen S&P-500-GD-200-Brüche und 1-Jahres-Ergebnisse ansehen", expanded=False):
                st.dataframe(
                    gd_stats["events_df"].iloc[::-1],
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.info("Die langfristige S&P-500-Historie ab 1950 konnte aktuell nicht vollständig geladen werden.")

        # ----------------------------------------------------------------------
        # NEU (V10/V11): 🌍 GLOBALE MARKTBREITEN-AMPEL (BOFA GLOBAL BREADTH RULE)
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.markdown("### 🌍 Globale Marktbreite (BofA Global Breadth Rule – 36 Länder weltweit)")
        st.caption(
            "Ergänzt den US-Fokus der Panik-Welle um die gesamte Welt: Misst live, wie viel Prozent von 36 weltweiten "
            "Länder-Aktienmärkten (Nordamerika, Europa, Asien-Pazifik & Schwellenländer) gleichzeitig unter GD 50 und GD 200 handeln."
        )

        with st.spinner("Prüfe globale Marktbreite über 36 weltweite Länder-Märkte (parallel)..."):
            gb = fetch_and_compute_global_breadth()

        if not gb.get("ok"):
            st.warning("Die globalen Länder-Daten für die Marktbreiten-Ampel konnten aktuell nicht geladen werden.")
        else:
            gb_l, gb_r = st.columns([1.15, 1.45])
            with gb_l:
                fig_gb_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=gb["pct_below_both"],
                        number={"suffix": " %", "font": {"size": 36, "color": "#ffffff"}},
                        title={"text": "<b>UNTER GD 50 &amp; GD 200</b>", "font": {"size": 15}},
                        gauge={
                            "axis": {"range": [0, 100], "tickvals": [0, 40, 70, 88, 100]},
                            "bar": {"color": gb["bar_color"], "thickness": 0.28},
                            "threshold": {
                                "line": {"color": "#22c55e", "width": 3},
                                "thickness": 0.85,
                                "value": 88,
                            },
                            "steps": [
                                {"range": [0, 40], "color": "rgba(59, 130, 246, 0.20)"},
                                {"range": [40, 70], "color": "rgba(56, 189, 248, 0.24)"},
                                {"range": [70, 88], "color": "rgba(234, 179, 8, 0.28)"},
                                {"range": [88, 100], "color": "rgba(34, 197, 94, 0.34)"},
                            ],
                        },
                    )
                )
                apply_chart_layout(fig_gb_g, height=250, margin=dict(l=20, r=20, t=48, b=10))
                st.plotly_chart(fig_gb_g, width="stretch", config=PLOTLY_CONFIG)
                st.caption("Grüne Marke bei 88 % = BofA Global Breadth Kaufsignal-Schwelle")

            with gb_r:
                st.markdown(
                    f"""
                    <div class="judgment-box" style="margin-top: 8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                            <span style="font-size:1.05rem; font-weight:700; color:#ffffff;">Globale Marktbreiten-Ampel</span>
                            <span class="{gb['badge_cls']}">{gb['status_title']}</span>
                        </div>
                        <div style="color:#cbd5e1; font-size:0.91rem; line-height:1.55;">
                            {gb['advice']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                gm1, gm2, gm3, gm4 = st.columns(4)
                gm1.metric(
                    "Unter GD 50 & 200",
                    f"{gb['cnt_below_both']} / {gb['n_total']}",
                    f"{fmt_de(gb['pct_below_both'], 1)} % (Schwelle 88 %)",
                )
                gm2.metric("Unter GD 50", f"{fmt_de(gb['pct_below_50'], 1)} %", f"{gb['cnt_below_50']} Länder")
                gm3.metric("Unter GD 200", f"{fmt_de(gb['pct_below_200'], 1)} %", f"{gb['cnt_below_200']} Länder")
                gm4.metric("Klarer Aufwärtstrend", f"{fmt_de(gb['pct_uptrend'], 1)} %", f"{gb['cnt_uptrend']} Länder")

            if gb["signal_active"] and pw["cur_wave"] >= 55.0:
                if rec_score_now is not None and rec_score_now < 50:
                    combo_gb_txt = (
                        "🎯 <strong>Starkes Kombi-Signal (US-Panik + Globale Marktbreite ≥ 88 % + Keine akute Rezession):</strong> "
                        "Sowohl die US-Panik-Welle als auch der weltweite Ausverkauf stehen im Extrembereich, während das "
                        "Rezessions-Barometer entspannt bleibt → historisch eine der belastbarsten Zonen für gestaffelte Qualitäts-Käufe."
                    )
                else:
                    combo_gb_txt = (
                        "⚠️ <strong>Gespaltenes Kombi-Signal (Globale Breite ≥ 88 %, aber erhöhtes Makro-/Rezessionsrisiko):</strong> "
                        "Kurzfristige technische Gegenbewegung über 2–4 Wochen sehr wahrscheinlich, aber bei straffer Geldpolitik "
                        "(Parallele zu 2018) bleibt Risiko für eine zweite Abwärtswelle → nur kleine Staffel-Tranchen!"
                    )
            elif gb["pct_below_both"] >= 70.0 and pw["cur_wave"] < 45.0:
                combo_gb_txt = (
                    "🔎 <strong>Auffällige Divergenz:</strong> Außerhalb der USA stehen viele Länder bereits unter Druck "
                    f"({fmt_de(gb['pct_below_both'], 1)} % unter GD 50 &amp; GD 200), während die US-Panik-Welle noch ruhig wirkt – "
                    "erhöhte Wachsamkeit angebracht."
                )
            elif pw["cur_wave"] >= 55.0 and gb["pct_below_both"] < 45.0:
                combo_gb_txt = (
                    "🔎 <strong>Lokaler US-Rücksetzer:</strong> Die US-Panik-Welle ist erhöht, aber weltweit halten sich die "
                    f"meisten Länder-Märkte stabil (nur {fmt_de(gb['pct_below_both'], 1)} % unter GD 50 &amp; GD 200) – "
                    "eher eine regionale bzw. Tech-Korrektur als ein globaler Crash."
                )
            else:
                combo_gb_txt = (
                    f"ℹ️ <strong>Gesamtabgleich:</strong> US-Panik-Welle ({fmt_de(pw['cur_wave'], 1)}/100) und globale Marktbreite "
                    f"({fmt_de(gb['pct_below_both'], 1)} % unter GD 50 &amp; GD 200) zeigen aktuell keinen extremen weltweiten Gleichlauf-Ausverkauf."
                )

            st.markdown(
                f'<div class="info-callout" style="margin-top:6px; margin-bottom:12px;">{combo_gb_txt}</div>',
                unsafe_allow_html=True,
            )

            if not gb["hist_df"].empty:
                fig_gb_h = go.Figure()
                fig_gb_h.add_hrect(y0=88, y1=100, fillcolor="rgba(34, 197, 94, 0.16)", line_width=0)
                fig_gb_h.add_hrect(y0=70, y1=88, fillcolor="rgba(234, 179, 8, 0.10)", line_width=0)
                fig_gb_h.add_trace(
                    go.Scatter(
                        x=gb["hist_df"]["DATE"],
                        y=gb["hist_df"]["PCT_BELOW_BOTH"],
                        mode="lines",
                        name="Weltmärkte unter GD 50 & GD 200 (%)",
                        line=dict(color="#38bdf8", width=2.6),
                        fill="tozeroy",
                        fillcolor="rgba(56, 189, 248, 0.12)",
                        hovertemplate="<b>Globale Marktbreite</b><br>Datum: %{x|%d.%m.%Y}<br>Unter GD 50 & 200: %{y:.1f} %<extra></extra>",
                    )
                )
                fig_gb_h.add_hline(
                    y=88,
                    line_dash="dash",
                    line_color="#22c55e",
                    line_width=1.5,
                    annotation_text=" 🟢 BofA 88-%-Kaufsignal-Schwelle (Extrem-Ausverkauf)",
                    annotation_position="top left",
                    annotation_font=dict(color="#4ade80", size=10),
                    annotation_bgcolor="rgba(15, 23, 42, 0.85)",
                )
                fig_gb_h.add_hline(
                    y=70,
                    line_dash="dot",
                    line_color="#eab308",
                    line_width=1.1,
                    annotation_text=" 🟡 70 % – Breiter globaler Verkaufsdruck",
                    annotation_position="bottom left",
                    annotation_font=dict(color="#facc15", size=10),
                )
                apply_chart_layout(
                    fig_gb_h,
                    height=310,
                    right_pad_ratio=0.11,
                    price_tag=f"{fmt_de(gb['pct_below_both'], 1)} %",
                    price_tag_color=gb["bar_color"],
                    price_tag_y=gb["pct_below_both"],
                    yaxis=dict(title="Anteil Länder (%)", range=[0, 102]),
                    hovermode="x unified",
                )
                st.plotly_chart(fig_gb_h, width="stretch", config=PLOTLY_CONFIG)

            st.markdown(
                """
                <div class="crypto-explain-box">
                    <strong>📖 Was bedeutet die „BofA Global Breadth Rule“ (und wie zuverlässig ist sie)?</strong><br>
                    • <strong>Messprinzip:</strong> Die Bank of America prüft fortlaufend, wie viel Prozent der weltweiten Länder-Aktienindizes gleichzeitig <strong>unter ihrer 50-Tage- und 200-Tage-Linie</strong> liegen. Klettert dieser Anteil auf <strong>≥ 88 %</strong>, spricht sie von einem seltenen <strong>Kontraindikator-Kaufsignal</strong> – weil praktisch die gesamte Welt gleichzeitig verkauft hat.<br>
                    • <strong>Historische Trefferquote (seit 2001):</strong> Bei 24 Signalen seit 2001 lagen globale Aktien nach 1 Monat in <strong>75 % der Fälle im Plus</strong> (Ø +2,1 % über alle Signale; +4,6 % bis +9,4 % bei erfolgreichen Treffern über 1–4 Monate).<br>
                    • <strong>Wichtige Grenze (Lektion 2018 &amp; 2008):</strong> Die Regel ist <strong>kein automatischer Bärenmarkt-Schutz</strong>. Wenn die US-Notenbank weiter bremst oder eine Rezession einsetzt (wie Ende 2018), folgen nach einer kurzen Gegenbewegung oft tiefere Tiefs. Nutze die Ampel daher immer <strong>zusammen mit dem Rezessions-Barometer, dem DXY und dem Qualitäts-Filter</strong>!
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.expander(f"🗺️ Länder- & Regionen-Übersicht aufklappen ({gb['n_total']} weltweite Märkte im Detail)", expanded=False):
                if not gb["df_regions"].empty:
                    reg_cols = st.columns(len(gb["df_regions"]))
                    for r_col, (_, r_row) in zip(reg_cols, gb["df_regions"].iterrows()):
                        r_col.metric(
                            r_row["Region"],
                            f"{fmt_de(r_row['Quote (%)'], 1)} %",
                            f"{int(r_row['Unter GD50 & GD200'])} / {int(r_row['Märkte'])} unter GD50 & 200",
                        )

                gb_reg_filter = st.radio(
                    "Länder nach Region filtern",
                    ["Alle", "Nordamerika", "Europa", "Asien-Pazifik", "Schwellenländer"],
                    horizontal=True,
                    key="gb_country_region_filter",
                )
                df_c_show = gb["df_countries"].copy()
                if gb_reg_filter != "Alle":
                    df_c_show = df_c_show[df_c_show["Region"] == gb_reg_filter]
                show_cols_gb = [
                    "Land / Markt",
                    "Region",
                    "ETF-Ticker",
                    "1M (%)",
                    "Abstand GD 50 (%)",
                    "Abstand GD 200 (%)",
                    "Status",
                ]
                st.dataframe(df_c_show[show_cols_gb], width="stretch", hide_index=True)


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
                    height=300,
                    right_pad_ratio=0.10,
                    price_tag=f"{fmt_de(ind['value'], ind['decimals'])}{ind['unit']}",
                    price_tag_color="#38bdf8",
                    price_tag_y=ind["value"],
                    yaxis=dict(title=ind["unit"].strip()),
                    hovermode="x unified",
                )
                st.plotly_chart(fig_ind, width="stretch", config=PLOTLY_CONFIG)


# ==============================================================================
# VIEW 4: 🔍 SCANNER (131+ AKTIEN WELTWEIT + KAUFSIGNAL- & GOLDEN-CROSS-FILTER)
# ==============================================================================
elif selected_view == "🔍 Scanner":
    st.title("🔍 Markt-Scanner (Kaufsignale, Golden Cross & Qualität)")

    sc_head1, sc_head2 = st.columns([3.5, 1.0])
    with sc_head1:
        st.caption(
            f"Scannt parallel {len(STOCK_UNIVERSE)} Top-Aktien weltweit (USA, Deutschland/Europa, China/HK & Japan) "
            "plus beliebige eigene Aktien – inkl. Filter für Kaufsignale, ⭐ Golden Cross & Zeiträume in EUR."
        )
    with sc_head2:
        if st.button("🔄 Scan aktualisieren", width="stretch"):
            run_parallel_stock_scan.clear()
            st.rerun()

    # Zeile 1: Regionen & eigene Zusatz-Aktien
    sc_f1, sc_f2 = st.columns([1.8, 1.5])
    with sc_f1:
        region_filter = st.multiselect(
            "🌍 Regionen weltweit filtern",
            ["USA", "Europa", "China / Asien", "Japan"],
            default=["USA", "Europa", "China / Asien", "Japan"],
        )
    with sc_f2:
        extra_raw = st.text_input(
            "➕ Beliebige weitere Aktien mitscannen (Kürzel, kommagetrennt)",
            value="",
            placeholder="z. B. TKA.DE, LHA.DE, DHER.DE, DIS",
        )

    # Zeile 2: NEUER Signal- & Zeitraum-Filter (Kaufsignale / Golden Cross / Zeitraum)
    sig_c1, sig_c2, sig_c3 = st.columns([1.8, 1.4, 1.3])
    with sig_c1:
        signal_filter_mode = st.selectbox(
            "🎯 Signal-Filter (Aktien weltweit)",
            [
                "Alle Aktien (kein Signal-Filter)",
                "🟢 Alle Kaufsignale",
                "⭐ Nur Golden Cross",
                "🔄 Nur Turnaround-Signale (TFA & RSI)",
                "📈 Nur Trend-Kaufsignale (MACD & GD 50)",
            ],
            index=0,
            key="scanner_signal_filter_mode",
        )
    with sig_c2:
        timeframe_map = {
            "1 Woche (7 Tage)": 7,
            "2 Wochen (14 Tage)": 14,
            "1 Monat (30 Tage)": 30,
            "3 Monate (90 Tage)": 90,
            "Halbjahr (180 Tage)": 180,
            "1 Jahr (365 Tage)": 365,
        }
        selected_sig_tf = st.selectbox(
            "📅 Signal-Zeitraum",
            list(timeframe_map.keys()),
            index=2,  # Standard: 1 Monat (30 Tage)
            key="scanner_signal_timeframe",
        )
        sig_max_days = timeframe_map[selected_sig_tf]
    with sig_c3:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        only_intact_gc = st.checkbox(
            "Nur intakte Golden Crosses (GD 50 > GD 200)",
            value=True,
            key="scanner_only_intact_gc",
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
        with st.spinner(f"Scanne {len(all_scan_tickers)} Aktien parallel inkl. Golden-Cross- & Kaufsignal-Historie..."):
            df_scan_raw = run_parallel_stock_scan(all_scan_tickers, fx_rates_now)

        if not df_scan_raw.empty:
            # Signal-Filter anwenden, falls aktiv
            is_sig_filtered = signal_filter_mode != "Alle Aktien (kein Signal-Filter)"
            if is_sig_filtered:
                df_scan = filter_scan_by_signals(
                    df_scan_raw,
                    signal_mode=signal_filter_mode,
                    max_days=sig_max_days,
                    only_intact_gc=only_intact_gc,
                )
            else:
                df_scan = df_scan_raw.copy()

            # Spalten für saubere Anzeige (interne _signals Liste entfernen!)
            def _clean_display_df(df_in: pd.DataFrame) -> pd.DataFrame:
                drop_c = [c for c in df_in.columns if c.startswith("_")]
                return df_in.drop(columns=drop_c) if drop_c else df_in

            # Immer aktuelle Treffer-Übersicht für Golden Cross & Kaufsignale im gewählten Zeitraum berechnen
            df_all_buys_tf = filter_scan_by_signals(
                df_scan_raw,
                signal_mode="🟢 Alle Kaufsignale",
                max_days=sig_max_days,
                only_intact_gc=only_intact_gc,
            )
            df_gc_tf = filter_scan_by_signals(
                df_scan_raw,
                signal_mode="⭐ Nur Golden Cross",
                max_days=sig_max_days,
                only_intact_gc=only_intact_gc,
            )

            # Schnelle Status-KPIs für den gewählten Zeitraum
            sk1, sk2, sk3, sk4 = st.columns(4)
            sk1.metric("Gescannte Aktien weltweit", f"{len(df_scan_raw)}")
            sk2.metric(f"🟢 Kaufsignale ({selected_sig_tf.split(' (')[0]})", f"{len(df_all_buys_tf)} Aktien")
            sk3.metric(f"⭐ Golden Cross ({selected_sig_tf.split(' (')[0]})", f"{len(df_gc_tf)} Aktien")
            if is_sig_filtered:
                avg_sig_perf = float(df_scan["Seit Signal (%)"].mean()) if (not df_scan.empty and "Seit Signal (%)" in df_scan.columns) else None
                sk4.metric(
                    "Aktive Filter-Treffer",
                    f"{len(df_scan)} Aktien",
                    f"Ø {fmt_signed_de(avg_sig_perf, 1, ' %')} seit Signal" if avg_sig_perf is not None else "Kein Treffer",
                )
            else:
                newest_gc_lbl = (
                    f"{df_gc_tf.iloc[0]['Ticker']} ({df_gc_tf.iloc[0]['Signal-Datum']})"
                    if not df_gc_tf.empty
                    else "Keines im Zeitraum"
                )
                sk4.metric("Neuestes ⭐ Golden Cross", newest_gc_lbl)

            if is_sig_filtered:
                st.markdown(
                    f"""
                    <div class="info-callout" style="margin-top:6px; margin-bottom:12px;">
                        <strong>🎯 Aktiver Filter:</strong> <strong>{signal_filter_mode}</strong> im Zeitraum
                        <strong>{selected_sig_tf}</strong> → <strong>{len(df_scan)} Treffer</strong> aus {len(df_scan_raw)} weltweit gescannten Aktien.
                        Alle Tabs unten zeigen automatisch nur diese gefilterten Signal-Aktien (sortiert nach neuestem Signal).
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if df_scan.empty:
                st.warning(
                    f"Im Zeitraum **{selected_sig_tf}** gab es für den Filter **{signal_filter_mode}** aktuell keine Treffer. "
                    "Wähle einen längeren Zeitraum (z. B. **3 Monate** oder **Halbjahr**) oder stelle auf **🟢 Alle Kaufsignale** um."
                )
            else:
                # Tabs: Wenn ein Signal-Filter aktiv ist, steht der Signal-Treffer-Tab direkt an 1. Stelle!
                if is_sig_filtered:
                    tab_sig, tab_trend, tab_tfa, tab_quality, tab_all = st.tabs(
                        [
                            f"🎯 Signal-Treffer ({len(df_scan)})",
                            "📈 Top 10 Trendfolger",
                            "🔄 Top 5 TFA-Turnaround",
                            "🦊 Panik-Rabatt auf Qualität",
                            f"📋 Alle Treffer ({len(df_scan)})",
                        ]
                    )
                else:
                    tab_sig, tab_trend, tab_tfa, tab_quality, tab_all = st.tabs(
                        [
                            f"🎯 Kaufsignale & Golden Cross ({len(df_all_buys_tf)})",
                            "📈 Top 10 Klassische Trendfolger",
                            "🔄 Top 5 TFA-Turnaround-Kandidaten",
                            "🦊 Panik-Rabatt auf Qualität",
                            f"📋 Alle gescannten Aktien ({len(df_scan)})",
                        ]
                    )

                with tab_sig:
                    df_sig_view = df_scan if is_sig_filtered else df_all_buys_tf
                    active_lbl = signal_filter_mode if is_sig_filtered else "🟢 Alle Kaufsignale"
                    st.markdown(f"#### 🎯 {active_lbl} – Zeitraum: {selected_sig_tf}")
                    st.caption(
                        "Enthaltene Signale: ⭐ Golden Cross (GD 50 > GD 200), 🔄 TFA-Turnaround, ⚡ RSI-Swing (< 32 → ≥ 32), "
                        "📈 MACD-Kauf (über GD 200) & 🚀 GD-50-Ausbruch. Sortiert nach neuestem Signal zuerst."
                    )

                    if df_sig_view.empty:
                        st.info(
                            f"Keine Signale im Zeitraum **{selected_sig_tf}**. Erhöhe oben den Signal-Zeitraum (z. B. auf 3 Monate oder Halbjahr)."
                        )
                    else:
                        sig_cols_order = [
                            "Unternehmen",
                            "Ticker",
                            "Region",
                            "Kurs (EUR)",
                            "Signal-Typ",
                            "Signal-Datum",
                            "Vor (Tagen)",
                            "Kurs bei Signal (€)",
                            "Seit Signal (%)",
                            "GC-Status",
                            "Alle Signale im Zeitraum",
                            "Trend-Score",
                            "TFA-Score",
                            "RSI (14)",
                            "Einstiegszone (EUR)",
                            "Kursziel 1 (EUR)",
                        ]
                        avail_cols = [c for c in sig_cols_order if c in df_sig_view.columns]
                        st.dataframe(df_sig_view[avail_cols], width="stretch", hide_index=True)

                    # Wenn kein Filter aktiv ist, zusätzlich kompakte Golden-Cross-Box darunter anzeigen
                    if not is_sig_filtered:
                        st.markdown(f"#### ⭐ Übersicht: Nur Golden-Cross-Signale im Zeitraum ({selected_sig_tf})")
                        if not df_gc_tf.empty:
                            gc_cols = [
                                c
                                for c in [
                                    "Unternehmen",
                                    "Ticker",
                                    "Region",
                                    "Kurs (EUR)",
                                    "Signal-Datum",
                                    "Vor (Tagen)",
                                    "Kurs bei Signal (€)",
                                    "Seit Signal (%)",
                                    "GC-Status",
                                    "Trend-Score",
                                    "RSI (14)",
                                    "Einstiegszone (EUR)",
                                ]
                                if c in df_gc_tf.columns
                            ]
                            st.dataframe(df_gc_tf[gc_cols], width="stretch", hide_index=True)
                        else:
                            st.info(
                                f"Im Zeitraum **{selected_sig_tf}** gab es kein neues Golden Cross. "
                                "Wähle oben **3 Monate** oder **Halbjahr**, um ältere Golden Crosses einzublenden."
                            )

                with tab_trend:
                    top_trend = _clean_display_df(
                        df_scan.sort_values(by=["Trend-Score", "RSI (14)"], ascending=[False, True]).head(10)
                    )
                    st.markdown("#### Top 10 Trendfolge-Aktien (Kurs > GD50 > GD200, starkes Momentum)")
                    st.dataframe(top_trend, width="stretch", hide_index=True)

                with tab_tfa:
                    top_tfa = _clean_display_df(
                        df_scan.sort_values(by=["TFA-Score", "Abstand 52W-Hoch (%)"], ascending=[False, True]).head(5)
                    )
                    st.markdown("#### Top 5 TFA-Turnaround-Kandidaten (Überverkaufte Qualitätswerte mit Bodenbildung)")
                    st.dataframe(top_tfa, width="stretch", hide_index=True)

                with tab_quality:
                    st.markdown("#### 🦊 Panik-Rabatt auf Qualität (3-Fragen-Qualitätsfilter + GD-200-Rabatt)")
                    st.caption(
                        "Filtert aus den gescannten Aktien gezielt Unternehmen mit starkem Umsatz-/Gewinnwachstum und hohen Margen heraus, "
                        "die aktuell im Rücksetzer nahe oder unter ihrer 200-Tage-Linie handeln – schwache Firmen fliegen automatisch raus."
                    )

                    qf1, qf2, qf3 = st.columns(3)
                    with qf1:
                        min_q_score = st.slider("Mindest-Qualitäts-Score (0–100)", 40, 90, 65, step=5, key="scan_min_q")
                    with qf2:
                        max_gd200_dist = st.slider("Max. Abstand zur GD 200 (%)", -20, 20, 5, step=1, key="scan_max_gd200")
                    with qf3:
                        min_52w_disc = st.slider("Mindest-Rabatt vom 52W-Hoch (%)", 0, 40, 8, step=2, key="scan_min_disc")

                    pre_mask = (df_scan["Abstand GD 200 (%)"] <= max_gd200_dist) & (df_scan["Abstand 52W-Hoch (%)"] <= -min_52w_disc)
                    df_candidates = df_scan[pre_mask].copy()

                    if df_candidates.empty:
                        st.info(
                            "Mit den aktuellen Filterwerten erfüllt gerade keine Aktie den Rücksetzer-/GD-200-Filter. "
                            "Erhöhe den max. GD-200-Abstand oder reduziere den Mindest-Rabatt etwas."
                        )
                    else:
                        cand_tickers = tuple(df_candidates["Ticker"].tolist())
                        with st.spinner(f"Prüfe Fundamentaldaten (Umsatz, Gewinn, Marge, Cash) für {len(cand_tickers)} Rabatt-Kandidaten..."):
                            info_map = fetch_fundamentals_batch(cand_tickers)

                        q_rows = []
                        for _, row_c in df_candidates.iterrows():
                            tk = row_c["Ticker"]
                            inf = info_map.get(tk, {})

                            rev_g = inf.get("revenueGrowth")
                            rev_pct = float(rev_g) * 100.0 if isinstance(rev_g, (int, float)) and not np.isnan(rev_g) else None
                            earn_g = inf.get("earningsGrowth")
                            if earn_g is None:
                                earn_g = inf.get("earningsQuarterlyGrowth")
                            earn_pct = float(earn_g) * 100.0 if isinstance(earn_g, (int, float)) and not np.isnan(earn_g) else None
                            op_m = inf.get("operatingMargins")
                            op_pct = float(op_m) * 100.0 if isinstance(op_m, (int, float)) and not np.isnan(op_m) else None
                            roe_v = inf.get("returnOnEquity")
                            roe_pct = float(roe_v) * 100.0 if isinstance(roe_v, (int, float)) and not np.isnan(roe_v) else None

                            q_pts, q_max = 0.0, 0.0
                            if rev_pct is not None:
                                q_max += 30.0
                                q_pts += 30.0 if rev_pct >= 8.0 else (20.0 if rev_pct >= 2.0 else 5.0)
                            if earn_pct is not None:
                                q_max += 30.0
                                q_pts += 30.0 if earn_pct >= 10.0 else (18.0 if earn_pct >= 0.0 else 4.0)
                            if op_pct is not None or roe_pct is not None:
                                q_max += 30.0
                                mv = op_pct if op_pct is not None else -999.0
                                rv = roe_pct if roe_pct is not None else -999.0
                                q_pts += 30.0 if (mv >= 18.0 or (mv >= 12.0 and rv >= 15.0)) else (18.0 if (mv >= 8.0 or rv >= 10.0) else 4.0)
                            tot_c = inf.get("totalCash")
                            tot_d = inf.get("totalDebt")
                            fcf_v = inf.get("freeCashflow")
                            if isinstance(tot_c, (int, float)) or isinstance(fcf_v, (int, float)):
                                q_max += 10.0
                                if isinstance(tot_c, (int, float)) and isinstance(tot_d, (int, float)) and not np.isnan(tot_c) and not np.isnan(tot_d) and tot_c >= tot_d * 0.5:
                                    q_pts += 10.0
                                elif isinstance(fcf_v, (int, float)) and not np.isnan(fcf_v) and fcf_v > 0:
                                    q_pts += 7.0
                                else:
                                    q_pts += 2.0

                            if q_max < 30.0:
                                continue
                            q_score = int(round((q_pts / q_max) * 100.0))

                            gd_d = float(row_c["Abstand GD 200 (%)"])
                            d52 = float(row_c["Abstand 52W-Hoch (%)"])
                            if q_score >= 75 and gd_d <= 0.0:
                                q_verdict = "🦊 Top-Qualität im Panik-Rabatt"
                            elif q_score >= 65 and gd_d <= 3.0:
                                q_verdict = "🟢 Qualität an GD 200"
                            elif q_score >= min_q_score:
                                q_verdict = "🟡 Solide Qualität im Rücksetzer"
                            else:
                                q_verdict = "🔴 Schwache Qualität (rausgefiltert)"

                            q_rows.append(
                                {
                                    "Unternehmen": row_c["Unternehmen"],
                                    "Ticker": tk,
                                    "Region": row_c["Region"],
                                    "Kurs (EUR)": row_c["Kurs (EUR)"],
                                    "Qualitäts-Score": q_score,
                                    "Umsatzwachst. (%)": round(rev_pct, 1) if rev_pct is not None else None,
                                    "Gewinnwachst. (%)": round(earn_pct, 1) if earn_pct is not None else None,
                                    "Op. Marge (%)": round(op_pct, 1) if op_pct is not None else None,
                                    "Abstand GD 200 (%)": gd_d,
                                    "Abstand 52W-Hoch (%)": d52,
                                    "RSI (14)": row_c["RSI (14)"],
                                    "Letztes Signal": row_c.get("Letztes Signal", "—"),
                                    "Einstiegszone (EUR)": row_c["Einstiegszone (EUR)"],
                                    "Urteil": q_verdict,
                                }
                            )

                        if q_rows:
                            df_q_all = pd.DataFrame(q_rows)
                            df_q_pass = df_q_all[df_q_all["Qualitäts-Score"] >= min_q_score].sort_values(
                                by=["Qualitäts-Score", "Abstand GD 200 (%)"],
                                ascending=[False, True],
                            )
                            rejected_cnt = len(df_q_all) - len(df_q_pass)
                            st.caption(
                                f"✅ **{len(df_q_pass)} Qualitäts-Aktien** bestehen den Filter (Qualität ≥ {min_q_score}) · "
                                f"🚫 **{rejected_cnt} schwächere Rabatt-Aktien** wurden bewusst aussortiert."
                            )
                            if not df_q_pass.empty:
                                st.dataframe(df_q_pass, width="stretch", hide_index=True)
                            else:
                                st.info(
                                    f"Keine der {len(df_q_all)} geprüften Rabatt-Aktien erreicht aktuell einen Qualitäts-Score ≥ {min_q_score}. "
                                    "Reduziere den Mindest-Qualitäts-Score leicht oder prüfe in der Panik-Welle, ob der Gesamtmarkt gerade überhaupt Rabatte bietet."
                                )
                            if rejected_cnt > 0:
                                with st.expander(f"🚫 Aussortierte Rabatt-Aktien mit schwächerer Qualität ansehen ({rejected_cnt})", expanded=False):
                                    st.dataframe(
                                        df_q_all[df_q_all["Qualitäts-Score"] < min_q_score].sort_values("Qualitäts-Score", ascending=False),
                                        width="stretch",
                                        hide_index=True,
                                    )
                        else:
                            st.info("Für die vorgefilterten Kandidaten lieferte Yahoo Finance aktuell keine Fundamentaldaten.")

                with tab_all:
                    search_in_table = st.text_input("In Ergebnissen filtern (Name, Ticker oder Sektor)", value="")
                    df_show = _clean_display_df(
                        df_scan.sort_values(by=["Trend-Score", "TFA-Score"], ascending=[False, False])
                    )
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
# VIEW 4B: 🎯 SWING & TREND TRADING (TÄGLICHER BROKER-ORDER-SCANNER IN EUR)
# ==============================================================================
elif selected_view == "🎯 Swing & Trend Trading":
    st.title("🎯 Swing-Trading & Trendfolge – Täglicher Broker-Scanner")

    st_h1, st_h2 = st.columns([3.5, 1.0])
    with st_h1:
        st.caption(
            "Findet täglich die stärksten Rücksetzer (Swing) und Ausbrüche (Trendfolge) im intakten Aufwärtstrend "
            "und rechnet dir automatisch Einstieg, Stop-Loss, Kursziel und genaue Stückzahl in EUR für deine Broker-App aus."
        )
    with st_h2:
        if st.button("🔄 Tages-Scan neu laden", width="stretch", key="btn_reload_swing_trend"):
            run_parallel_swing_trend_scan.clear()
            fetch_broker_extra_details.clear()
            st.rerun()

    st.markdown(
        """
        <div class="step-guide-box">
            <strong>💡 In 3 einfachen Schritten zum fertigen Trade:</strong><br>
            <strong>1. Budget &amp; Risiko einstellen</strong> (frei anpassbar) &nbsp;→&nbsp;
            <strong>2. Beste Aktie aus den Top-Treffern wählen</strong> (grüne Ampel &amp; hoher Score) &nbsp;→&nbsp;
            <strong>3. Fertige Zahlen 1:1 in deine Broker-App übernehmen</strong> (ISIN, Einstieg, Stückzahl &amp; Stop-Loss).
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### 💰 1. Dein Trading-Budget & Risikolimit (frei anpassbar)")

    if "st_trading_budget" not in st.session_state:
        st.session_state["st_trading_budget"] = 5000.0

    def _set_st_budget(amount: float) -> None:
        st.session_state["st_trading_budget"] = float(amount)

    b_col1, b_col2 = st.columns([1.35, 1.65])
    with b_col1:
        trading_budget = st.number_input(
            "Freies Trading-Budget (€) – beliebigen Betrag eingeben",
            min_value=50.0,
            max_value=1000000.0,
            step=100.0,
            format="%.2f",
            key="st_trading_budget",
            help="Gib hier exakt das Kapital ein, das du für aktives Trading einsetzt (z. B. 1.500 € oder 10.000 €).",
        )
        st.caption("Schnellwahl Budget:")
        qb_cols = st.columns(5)
        for col_q, preset_amt, preset_lbl in zip(
            qb_cols,
            [1000, 2500, 5000, 10000, 25000],
            ["1.000 €", "2.500 €", "5.000 €", "10.000 €", "25.000 €"],
        ):
            col_q.button(
                preset_lbl,
                key=f"btn_budget_{preset_amt}",
                width="stretch",
                on_click=_set_st_budget,
                args=(float(preset_amt),),
            )

    with b_col2:
        risk_mode = st.radio(
            "🛡️ Max. Risiko pro Trade (wenn der Stop-Loss greift)",
            ["🛡️ Defensiv (0,5 %)", "⚖️ Standard (1,0 %)", "🚀 Offensiv (1,5 %)", "🎛️ Frei wählen"],
            horizontal=True,
            index=1,
            key="st_risk_mode",
            help="Empfehlung für Privatanleger: 1,0 %. So wirft selbst eine Verlustserie dein Depot nicht aus der Bahn.",
        )
        if risk_mode.startswith("🛡️"):
            risk_pct = 0.5
        elif risk_mode.startswith("⚖️"):
            risk_pct = 1.0
        elif risk_mode.startswith("🚀"):
            risk_pct = 1.5
        else:
            risk_pct = st.slider(
                "Eigenes Risiko pro Trade (%)",
                min_value=0.25,
                max_value=3.0,
                value=1.0,
                step=0.25,
                key="st_risk_pct_custom",
            )
        max_risk_eur = trading_budget * (risk_pct / 100.0)
        st.markdown(
            f"""
            <div style="background:#161b26; border:1px solid #283144; border-radius:8px; padding:10px 14px; margin-top:6px;">
                <span style="color:#93a1bc; font-size:0.84rem;">Dein Sicherheitsnetz pro Trade:</span><br>
                <span style="color:#ffffff; font-size:1.05rem; font-weight:700;">
                    Max. Verlust: {fmt_de(max_risk_eur, 2)} €
                </span>
                <span style="color:#4ade80; font-size:0.86rem;">
                    &nbsp;({fmt_de(risk_pct, 2)} % von {fmt_de(trading_budget, 2)} € Budget)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 🎛️ 2. Filter für Top-Ergebnisse")

    f1, f2, f3 = st.columns([1.25, 1.35, 1.35])
    with f1:
        strat_filter = st.selectbox(
            "📊 Strategie",
            [
                "Alle Setups (Swing + Trendfolge)",
                "🔵 Nur Swing (Rücksetzer kaufen)",
                "🚀 Nur Trendfolge (Ausbruch kaufen)",
            ],
            index=0,
            key="st_strat_filter",
            help="Swing = günstiger Einstieg nach kurzem Rücksetzer mit festem Ziel. Trendfolge = Ausbruch über ein Hoch mit offenem Ziel.",
        )
    with f2:
        quality_filter = st.selectbox(
            "🏆 Qualitäts-Filter (Mindest-Score)",
            [
                "🏆 Nur Top-Setups (Score ≥ 75)",
                "🟢 Gute & Top-Setups (Score ≥ 65)",
                "📋 Alle validen Setups (ab 50)",
            ],
            index=1,
            key="st_quality_filter",
            help="Höherer Score = sauberer Wochentrend, gutes Volumen, gesunder RSI und klares Einstiegssignal.",
        )
        min_score_val = 75 if quality_filter.startswith("🏆") else (65 if quality_filter.startswith("🟢") else 50)
    with f3:
        market_preset = st.selectbox(
            "🌍 Märkte & Währung",
            [
                "Europa & USA (Standard – hohe Liquidität)",
                "💶 Nur Euro-Aktien (kein Währungsrisiko)",
                "🌐 Alle Regionen weltweit",
                "🎛️ Regionen einzeln wählen",
            ],
            index=0,
            key="st_market_preset",
            help="Euro-Aktien vermeiden USD-Wechselkursschwankungen und haben ab 09:00 Uhr enge Spreads.",
        )

    chk_c1, chk_c2, chk_c3 = st.columns(3)
    with chk_c1:
        only_affordable = st.checkbox(
            "✅ Nur mit meinem Budget kaufbar (Stückzahl ≥ 1)",
            value=True,
            key="st_only_affordable",
            help="Blendet automatisch Aktien aus, bei denen schon 1 Stück dein Risiko-Limit oder Budget überschreitet.",
        )
    with chk_c2:
        only_ready = st.checkbox(
            "🟢 Nur sofort aktive Einstiegs-Trigger",
            value=False,
            key="st_only_ready",
            help="Zeigt nur Aktien mit bereits bestätigter Umkehrkerze oder aktivem Ausbruch (blendet Vorbereitungs-Setups aus).",
        )
    with chk_c3:
        require_weekly = st.checkbox(
            "📈 Strenger Wochenchart-Filter (Haupttrend)",
            value=True,
            key="st_req_weekly",
            help="Filtert alle Aktien heraus, die unter einer steigenden 40-Wochen-Linie liegen – schützt vor fallenden Messern.",
        )

    if market_preset.startswith("🎛️"):
        st_regions = st.multiselect(
            "Regionen auswählen",
            ["Europa", "USA", "China / Asien", "Japan"],
            default=["Europa", "USA"],
            key="st_regions_custom",
        )
        only_eur_ccy = False
    elif market_preset.startswith("💶"):
        st_regions = ["Europa"]
        only_eur_ccy = True
    elif market_preset.startswith("🌐"):
        st_regions = ["Europa", "USA", "China / Asien", "Japan"]
        only_eur_ccy = False
    else:
        st_regions = ["Europa", "USA"]
        only_eur_ccy = False

    with st.expander("🔧 Profi-Feinjustierung (ATR-Stopps, CRV, 20T/50T-Hoch & eigene Wunsch-Aktien)", expanded=False):
        adv1, adv2, adv3, adv4 = st.columns(4)
        with adv1:
            atr_swing = st.slider("Swing Stop-Abstand (× ATR)", 1.0, 2.5, 1.5, step=0.25, key="st_atr_sw")
        with adv2:
            atr_trend = st.slider("Trendfolge Stop-Abstand (× ATR)", 1.5, 3.0, 2.0, step=0.25, key="st_atr_tr")
        with adv3:
            crv_swing = st.slider("Swing Ziel-CRV (Ziel 2)", 1.5, 4.0, 2.5, step=0.5, key="st_crv_sw")
        with adv4:
            bo_lookback = st.selectbox("Ausbruchs-Hoch (Trendfolge)", [20, 50], index=0, format_func=lambda x: f"{x}-Tage-Hoch", key="st_bo_lb")

        st_extra_raw = st.text_input(
            "➕ Eigene Wunsch-Aktien mitscannen (Kürzel, kommagetrennt)",
            value="",
            placeholder="z. B. LHA.DE, TKA.DE, NDX1.DE, AMZN",
            key="st_extra_tickers",
        )

    if only_eur_ccy:
        base_st_tickers = [t for t, m in STOCK_UNIVERSE.items() if m["currency"] == "EUR"]
    else:
        base_st_tickers = [t for t, m in STOCK_UNIVERSE.items() if m["region"] in st_regions]
    extra_st_tickers = [t.strip().upper() for t in st_extra_raw.replace(";", ",").split(",") if t.strip()]
    scan_st_tickers = tuple(dict.fromkeys(base_st_tickers + extra_st_tickers))

    if not scan_st_tickers:
        st.info("Bitte wähle mindestens eine Region aus oder gib eigene Kürzel ein.")
    else:
        fx_now_st = get_fx_rates_to_eur()
        with st.spinner(f"Scanne {len(scan_st_tickers)} Aktien im Wochen- & Tageschart auf Top-Setups..."):
            scan_pack = run_parallel_swing_trend_scan(
                scan_st_tickers,
                fx_now_st,
                atr_swing_mult=atr_swing,
                atr_trend_mult=atr_trend,
                crv_target=crv_swing,
                breakout_lookback=bo_lookback,
                require_weekly_trend=require_weekly,
            )

        df_all_st = scan_pack["df"].copy()

        if not df_all_st.empty:
            qty_list, cap_list, budget_pct_list, max_loss_list, pot_gain_list, rating_list = [], [], [], [], [], []
            for _, row_s in df_all_st.iterrows():
                r_ps = float(row_s["Risiko/Aktie (€)"])
                entry_p = float(row_s["Einstieg (€)"])
                target_ref = float(row_s["Ziel 2 / 3R (€)"])
                sc_val = int(row_s["Score"])
                if r_ps > 0 and entry_p > 0:
                    qty_risk = int(np.floor(max_risk_eur / r_ps))
                    qty_cash = int(np.floor(trading_budget / entry_p))
                    qty = min(qty_risk, qty_cash)
                else:
                    qty = 0
                cap_used = round(qty * entry_p, 2)
                b_pct = round((cap_used / trading_budget) * 100.0, 1) if trading_budget > 0 else 0.0
                m_loss = round(qty * r_ps, 2)
                p_gain = round(qty * max(0.0, target_ref - entry_p), 2)

                if sc_val >= 80:
                    r_lbl = "🏆 Top-Setup"
                elif sc_val >= 70:
                    r_lbl = "🟢 Sehr gut"
                elif sc_val >= 60:
                    r_lbl = "🟡 Solide"
                else:
                    r_lbl = "⚪ Basis"

                qty_list.append(qty)
                cap_list.append(cap_used)
                budget_pct_list.append(b_pct)
                max_loss_list.append(m_loss)
                pot_gain_list.append(p_gain)
                rating_list.append(r_lbl)

            df_all_st["Bewertung"] = rating_list
            df_all_st["Stückzahl"] = qty_list
            df_all_st["Kapitaleinsatz (€)"] = cap_list
            df_all_st["Budget (%)"] = budget_pct_list
            df_all_st["Max. Verlust (€)"] = max_loss_list
            df_all_st["Mögl. Gewinn (€)"] = pot_gain_list

        df_view_st = df_all_st.copy()
        hidden_by_budget = 0
        hidden_by_score = 0
        if not df_view_st.empty:
            if strat_filter.startswith("🔵"):
                df_view_st = df_view_st[df_view_st["_strat_key"] == "swing"]
            elif strat_filter.startswith("🚀"):
                df_view_st = df_view_st[df_view_st["_strat_key"] == "trend"]
            if only_ready:
                df_view_st = df_view_st[df_view_st["Status"].str.startswith("🟢")]

            before_score = len(df_view_st)
            df_view_st = df_view_st[df_view_st["Score"] >= min_score_val]
            hidden_by_score = before_score - len(df_view_st)

            if only_affordable:
                before_aff = len(df_view_st)
                df_view_st = df_view_st[df_view_st["Stückzahl"] >= 1]
                hidden_by_budget = before_aff - len(df_view_st)

            df_view_st = df_view_st.reset_index(drop=True)

        sw_cnt = int((df_view_st["_strat_key"] == "swing").sum()) if not df_view_st.empty else 0
        tr_cnt = int((df_view_st["_strat_key"] == "trend").sum()) if not df_view_st.empty else 0
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        m_c1.metric("Geprüfte Aktien", f"{scan_pack['total_scanned']}", f"Stand: {dt.date.today().strftime('%d.%m.%Y')}")
        m_c2.metric("Intakter Wochentrend", f"{scan_pack['weekly_ok_cnt']} Aktien", f"{scan_pack['filtered_out_cnt']} gegen Trend aussortiert")
        m_c3.metric("Top-Treffer nach Filter", f"{len(df_view_st)} Aktien", f"{sw_cnt}× Swing · {tr_cnt}× Trendfolge")
        m_c4.metric("Budget / Risiko-Limit", f"{fmt_de(trading_budget, 0)} €", f"Max. −{fmt_de(max_risk_eur, 2)} € ({fmt_de(risk_pct, 2)} %)")

        if hidden_by_budget > 0 or hidden_by_score > 0:
            hints = []
            if hidden_by_score > 0:
                hints.append(f"**{hidden_by_score}** schwächere Setups (Score < {min_score_val})")
            if hidden_by_budget > 0:
                hints.append(f"**{hidden_by_budget}** für dein aktuelles Budget/Risiko zu teure Aktien (Stückzahl = 0)")
            st.caption("🧹 Automatisch aussortiert für ein sauberes Ergebnis: " + " und ".join(hints) + ".")

        if df_view_st.empty:
            st.warning(
                "Mit den aktuellen strengen Filtern gibt es heute **0 passende Treffer** – im seriösen Trading ist das völlig normal (Cash schützt dein Kapital!)."
            )
            if not df_all_st.empty:
                st.info(
                    f"💡 **Tipp:** Insgesamt wurden heute **{len(df_all_st)} Roh-Setups** gefunden. "
                    "Stelle den **Qualitäts-Filter** eine Stufe lockerer (z. B. *Gute & Top-Setups* oder *Alle*), "
                    "aktiviere weitere Regionen oder prüfe, ob dein Budget/Risiko-Limit einzelne teure Aktien ausgeblendet hat."
                )
        else:
            top10_sec = df_view_st.head(10)["Sektor"].value_counts()
            dup_sectors = top10_sec[top10_sec >= 2]
            if not dup_sectors.empty:
                sec_warn_txt = ", ".join([f"{sec} ({cnt}×)" for sec, cnt in dup_sectors.items()])
                st.markdown(
                    f"""
                    <div class="crypto-explain-box">
                        <strong>⚠️ Sektor-Schutz:</strong> Unter deinen Top-Treffern sind mehrere Aktien aus derselben Branche
                        (<strong>{html.escape(sec_warn_txt)}</strong>). Wähle pro Branche am besten nur <strong>1 Aktie</strong>,
                        damit sich dein Verlustrisiko bei einer Branchen-Nachricht nicht verdoppelt.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("### 🏆 3. Beste Chancen heute auf einen Blick")
            top_n = min(3, len(df_view_st))
            top_cols = st.columns(top_n)
            for idx_card in range(top_n):
                r_top = df_view_st.iloc[idx_card]
                border_col = "#22c55e" if int(r_top["Score"]) >= 75 else "#38bdf8"
                badge_cls = "badge-green" if str(r_top["Status"]).startswith("🟢") else "badge-yellow"
                is_sw_card = r_top["_strat_key"] == "swing"
                ziel_lbl = f"{fmt_de(r_top['Ziel 1 (€)'])} € / {fmt_de(r_top['Ziel 2 / 3R (€)'])} €" if is_sw_card else f"Offen (GD 50: {fmt_de(r_top['GD 50 (€)'])} €)"
                with top_cols[idx_card]:
                    st.markdown(
                        f"""
                        <div class="top-pick-card" style="border-top-color:{border_col};">
                            <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:4px;">
                                <span style="font-size:1.02rem; font-weight:700; color:#ffffff;">#{idx_card + 1} {html.escape(str(r_top['Unternehmen']))}</span>
                                <span class="badge-blue">{int(r_top['Score'])}/100</span>
                            </div>
                            <div style="margin-bottom:8px;">
                                <span style="color:#94a3b8; font-size:0.80rem;">{html.escape(str(r_top['Ticker']))} · {html.escape(str(r_top['Strategie']))}</span><br>
                                <span class="{badge_cls}" style="margin-top:4px;">{html.escape(str(r_top['Status']))}</span>
                            </div>
                            <div style="font-size:0.86rem; color:#e2e8f0; line-height:1.6; border-top:1px solid #263147; padding-top:8px;">
                                • <strong>Kaufen ab:</strong> {fmt_de(r_top['Einstieg (€)'])} € <span style="color:#94a3b8;">(Kurs: {fmt_de(r_top['Kurs (€)'])} €)</span><br>
                                • <strong>Stop-Loss:</strong> <span style="color:#f87171;">{fmt_de(r_top['Stop-Loss (€)'])} € ({fmt_de(r_top['Stop-Abstand (%)'], 1)} %)</span><br>
                                • <strong>Ziel:</strong> <span style="color:#4ade80;">{ziel_lbl}</span><br>
                                • <strong>Stückzahl:</strong> <strong>{int(r_top['Stückzahl'])} Stk.</strong> ({fmt_de(r_top['Kapitaleinsatz (€)'])} €)<br>
                                • <strong>Risiko / Chance:</strong> <span style="color:#f87171;">−{fmt_de(r_top['Max. Verlust (€)'])} €</span> / <span style="color:#4ade80;">+{fmt_de(r_top['Mögl. Gewinn (€)'])} €</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("### 📋 4. Alle gefilterten Trading-Setups (in EUR)")
            display_st_cols = [
                "Bewertung", "Score", "Unternehmen", "Ticker", "Strategie", "Status",
                "Kurs (€)", "Einstieg (€)", "Stop-Loss (€)", "Stop-Abstand (%)",
                "Ziel 1 (€)", "Ziel 2 / 3R (€)", "Stückzahl", "Kapitaleinsatz (€)",
                "Max. Verlust (€)", "Mögl. Gewinn (€)", "RSI (14)", "Volumen (×Ø)", "Sektor",
            ]
            st.dataframe(df_view_st[display_st_cols], width="stretch", hide_index=True)

            csv_df = df_view_st[display_st_cols + ["Region", "Währung", "_order_type", "_exit_rule"]].rename(
                columns={"_order_type": "Order-Typ", "_exit_rule": "Ausstiegsregel"}
            )
            csv_bytes = csv_df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
            exp_c1, exp_c2 = st.columns([2.4, 1.2])
            with exp_c1:
                st.caption("Alle Kurse & Stückzahlen passen sich sofort an dein oben eingestelltes Budget an. Unten kannst du die fertige Broker-Order-Karte öffnen.")
            with exp_c2:
                st.download_button(
                    "📥 Tages-Orderplan als CSV speichern",
                    data=csv_bytes,
                    file_name=f"trading_setups_{dt.date.today().isoformat()}.csv",
                    mime="text/csv",
                    width="stretch",
                )

            st.markdown("---")
            st.markdown("### 📱 5. Broker-App Order-Karte (1:1 zum Übertragen)")

            pick_options = {
                f"{r['Bewertung']} ({r['Score']}) · {r['Unternehmen']} ({r['Ticker']}) · {r['Strategie']} · {int(r['Stückzahl'])} Stk.": i
                for i, r in df_view_st.iterrows()
            }
            chosen_setup_lbl = st.selectbox(
                "Aktie für deine Broker-App auswählen (inkl. ISIN, Earnings-Check & Chart)",
                list(pick_options.keys()),
                index=0,
                key="st_selected_broker_card",
            )
            sel = df_view_st.iloc[pick_options[chosen_setup_lbl]]
            sel_ticker = str(sel["Ticker"])
            sel_name = str(sel["Unternehmen"])
            sel_ccy = str(sel["Währung"])

            with st.spinner(f"Lade ISIN, Quartalszahlen-Termin & Charts für {sel_name}..."):
                broker_meta = fetch_broker_extra_details(sel_ticker)
                df_sel_1d = fetch_price_history(sel_ticker, period="2y", interval="1d")

            isin_txt = broker_meta.get("isin") or "Per Name/Ticker in Broker-App suchen"
            earn_date_txt = broker_meta.get("next_earnings")
            days_to_earn = broker_meta.get("days_to_earnings")

            if earn_date_txt and days_to_earn is not None and days_to_earn <= 14:
                st.error(
                    f"⚠️ **Quartalszahlen-Warnung (Gap-Risiko):** Nächste Zahlen von **{sel_name}** voraussichtlich am "
                    f"**{earn_date_txt}** (in {days_to_earn} Tagen). Über Quartalszahlen kann der Kurs über Nacht über deinen Stop-Loss springen – besser abwarten!"
                )
            elif earn_date_txt:
                st.success(f"✅ **Termin-Check grün:** Nächste Quartalszahlen erst am **{earn_date_txt}** (in {days_to_earn} Tagen) – freie Bahn für den Trade.")

            is_swing_sel = sel["_strat_key"] == "swing"
            qty_sel = int(sel["Stückzahl"])
            entry_sel = float(sel["Einstieg (€)"])
            stop_sel = float(sel["Stop-Loss (€)"])
            t1_sel = float(sel["Ziel 1 (€)"])
            t2_sel = float(sel["Ziel 2 / 3R (€)"])
            risk_ps_sel = float(sel["Risiko/Aktie (€)"])
            cap_sel = float(sel["Kapitaleinsatz (€)"])
            loss_sel = float(sel["Max. Verlust (€)"])
            gain_sel = float(sel["Mögl. Gewinn (€)"])
            half_qty = max(1, qty_sel // 2) if qty_sel >= 2 else qty_sel

            st.markdown(
                f"""
                <div class="broker-order-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px;">
                        <span style="font-size:1.15rem; font-weight:700; color:#ffffff;">{html.escape(sel_name)} ({html.escape(sel_ticker)})</span>
                        <span class="badge-green">{html.escape(str(sel['Bewertung']))} · {html.escape(str(sel['Strategie']))} · Score {int(sel['Score'])}/100</span>
                    </div>
                    <div style="color:#93a1bc; font-size:0.86rem; margin-bottom:8px;">
                        <strong>ISIN:</strong> <span style="color:#f8fafc; font-weight:600;">{html.escape(str(isin_txt))}</span> &nbsp;|&nbsp;
                        <strong>Sektor:</strong> {html.escape(str(sel['Sektor']))} &nbsp;|&nbsp;
                        <strong>Status:</strong> {html.escape(str(sel['Status']))}
                    </div>
                    <div style="color:#cbd5e1; font-size:0.91rem; line-height:1.55;">
                        <strong>Warum diese Aktie passt:</strong> {html.escape(str(sel['_setup_reason']))}<br>
                        <strong>Wann wieder verkaufen:</strong> {html.escape(str(sel['_exit_rule']))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if qty_sel == 0:
                st.warning(
                    f"⚠️ **Zu teuer für aktuelles Budget/Risiko:** 1 Aktie ({fmt_de(entry_sel)} €) hätte bereits **{fmt_de(risk_ps_sel)} €** Risiko "
                    f"(Limit: **{fmt_de(max_risk_eur)} €**). Keine Bruchstücke für Trades nutzen, da Stop-Loss-Orders meist nur für ganze Aktien funktionieren."
                )

            oc1, oc2, oc3, oc4, oc5 = st.columns(5)
            oc1.metric("1️⃣ Kaufen ab (EUR)", f"{fmt_de(entry_sel)} €", str(sel["_order_type"]))
            oc2.metric("2️⃣ Stückzahl & Einsatz", f"{qty_sel} Stk.", f"{fmt_de(cap_sel)} € ({fmt_de(sel['Budget (%)'], 1)} %)")
            oc3.metric("3️⃣ Stop-Loss (EUR)", f"{fmt_de(stop_sel)} €", f"{fmt_de(sel['Stop-Abstand (%)'], 1)} % (−{fmt_de(loss_sel)} €)")
            oc4.metric("4️⃣ Ziel 1 / Teilverkauf", f"{fmt_de(t1_sel)} €", f"{half_qty} Stk. verkaufen (50 %)" if is_swing_sel else "Orientierung 2R")
            oc5.metric("5️⃣ Ziel 2 / Trailing", f"{fmt_de(t2_sel)} €" if is_swing_sel else f"GD 50: {fmt_de(sel['GD 50 (€)'])} €", f"+{fmt_de(gain_sel)} € (CRV {fmt_de(sel['CRV'], 1)}:1)")

            step_sell_txt = (
                f"Optional <strong>Limit-Verkauf</strong> für {half_qty} Stk. bei <strong>{fmt_de(t1_sel)} €</strong> setzen; sobald erreicht, Stop-Loss für den Rest auf <strong>{fmt_de(entry_sel)} €</strong> (kein Verlust mehr möglich) nachziehen."
                if is_swing_sel
                else f"Kein festes Verkaufsziel setzen – stattdessen den <strong>Stop-Loss wöchentlich</strong> unter den steigenden GD 50 (aktuell <strong>{fmt_de(sel['GD 50 (€)'])} €</strong>) nachziehen."
            )
            st.markdown(
                f"""
                <div class="step-guide-box">
                    <strong>📲 So gibst du diesen Trade in deiner Broker-App ein:</strong><br>
                    1. Suche in der App nach <strong>{html.escape(str(isin_txt))}</strong> ({html.escape(sel_name)}).<br>
                    2. Tippe auf <strong>Kaufen → Order-Typ „Stop-Order / Stop-Buy“</strong> (oder Limit bei aktivem Trigger): Auslösekurs <strong>{fmt_de(entry_sel)} €</strong>, Anzahl <strong>{qty_sel} Stück</strong>.<br>
                    3. <strong>Direkt nach Ausführung:</strong> Tippe auf <strong>Verkaufen → „Stop-Order (Stop-Loss)“</strong> bei <strong>{fmt_de(stop_sel)} €</strong> für alle <strong>{qty_sel} Stück</strong> (begrenzt Verlust auf ca. {fmt_de(loss_sel)} €).<br>
                    4. <strong>Gewinne sichern:</strong> {step_sell_txt}
                </div>
                """,
                unsafe_allow_html=True,
            )

            fx_hint_line = (
                f"Hinweis ({sel_ccy} -> EUR): Bei US-/Auslandsaktien Order idealerweise während der Haupthandelszeit "
                "(US: 15:30–22:00 Uhr) platzieren, um enge Spreads zu sichern."
                if sel_ccy != "EUR"
                else "Heimatwährung EUR (Xetra/L&S Haupthandelszeit 09:00–17:30 Uhr für engste Spreads)."
            )
            order_sheet_txt = (
                f"=== BROKER-ORDERPLAN ({dt.date.today().strftime('%d.%m.%Y')}) ===\n"
                f"Aktie: {sel_name} ({sel_ticker})\n"
                f"ISIN: {isin_txt}\n"
                f"Bewertung: {sel['Bewertung']} ({int(sel['Score'])}/100) | {sel['Strategie']}\n"
                f"--------------------------------------------------\n"
                f"KAUF-ORDER: {sel['_order_type']}\n"
                f"Auslösekurs: {fmt_de(entry_sel)} EUR (aktuell: {fmt_de(sel['Kurs (€)'])} EUR)\n"
                f"Stückzahl: {qty_sel} Stück (Kapitaleinsatz: {fmt_de(cap_sel)} EUR)\n"
                f"--------------------------------------------------\n"
                f"ABSICHERUNG (direkt nach Ausführung setzen!):\n"
                f"Stop-Loss: {fmt_de(stop_sel)} EUR (Abstand: {fmt_de(sel['Stop-Abstand (%)'], 1)} % | Max. Verlust: -{fmt_de(loss_sel)} EUR)\n"
                f"--------------------------------------------------\n"
                f"GEWINNMITNAHME:\n"
                + (
                    f"Ziel 1 (50 %): Limit-Verkauf {half_qty} Stk. bei {fmt_de(t1_sel)} EUR -> Stop für Rest auf {fmt_de(entry_sel)} EUR (Break-Even)\n"
                    f"Ziel 2 (Rest): Limit-Verkauf bei {fmt_de(t2_sel)} EUR (Gesamt-Potenzial: +{fmt_de(gain_sel)} EUR)\n"
                    if is_swing_sel
                    else f"Trendfolge: Kein festes Deckel-Ziel -> Stop nachziehen unter GD 50 (aktuell {fmt_de(sel['GD 50 (€)'])} EUR)\n"
                    f"Orientierung: 2R = {fmt_de(t1_sel)} EUR | 3R = {fmt_de(t2_sel)} EUR (+{fmt_de(gain_sel)} EUR)\n"
                )
                + f"--------------------------------------------------\n"
                + f"{fx_hint_line}"
            )
            st.code(order_sheet_txt, language="text")

            if not df_sel_1d.empty:
                _, fx_sel_chart = resolve_currency_and_fx(sel_ticker, None, rates=fx_now_st)
                ch_tf = st.radio(
                    "Chart-Prüfung vor Orderaufgabe",
                    ["Tageschart (Einstieg, Stop-Loss & Ziele)", "Wochenchart (Großer Aufwärtstrend & 40-Wochen-Linie)"],
                    horizontal=True,
                    key="st_chart_tf_toggle",
                )

                if ch_tf.startswith("Tageschart"):
                    d_ch = add_technical_indicators(df_sel_1d).tail(110).copy()
                    for col_p in ["Open", "High", "Low", "Close", "EMA20", "SMA50", "SMA200"]:
                        if col_p in d_ch.columns:
                            d_ch[col_p] = d_ch[col_p] * fx_sel_chart

                    fig_st = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.045, row_heights=[0.60, 0.20, 0.20])

                    fig_st.add_hrect(y0=stop_sel, y1=entry_sel, fillcolor="rgba(239, 68, 68, 0.12)", line_width=0, row=1, col=1)
                    fig_st.add_hrect(y0=entry_sel, y1=t2_sel, fillcolor="rgba(34, 197, 94, 0.09)", line_width=0, row=1, col=1)

                    fig_st.add_trace(
                        go.Candlestick(
                            x=d_ch.index, open=d_ch["Open"], high=d_ch["High"], low=d_ch["Low"], close=d_ch["Close"],
                            name=f"{sel_ticker} (€)", increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                        ),
                        row=1, col=1,
                    )
                    fig_st.add_trace(go.Scatter(x=d_ch.index, y=d_ch["EMA20"], name="EMA 20", line=dict(color="#38bdf8", width=1.4)), row=1, col=1)
                    fig_st.add_trace(go.Scatter(x=d_ch.index, y=d_ch["SMA50"], name="GD 50", line=dict(color="#f59e0b", width=1.6, dash="dot")), row=1, col=1)
                    fig_st.add_trace(go.Scatter(x=d_ch.index, y=d_ch["SMA200"], name="GD 200", line=dict(color="#a855f7", width=1.8)), row=1, col=1)

                    for lbl_l, px_l, col_l, dash_l, pos_l in [
                        (f"Ziel 2 / 3R: {fmt_de(t2_sel)} €", t2_sel, "#22c55e", "dash", "top left"),
                        (f"Ziel 1: {fmt_de(t1_sel)} €", t1_sel, "#4ade80", "dot", "top left"),
                        (f"Einstieg: {fmt_de(entry_sel)} €", entry_sel, "#38bdf8", "solid", "top left"),
                        (f"Stop-Loss: {fmt_de(stop_sel)} €", stop_sel, "#ef4444", "dash", "bottom left"),
                    ]:
                        fig_st.add_hline(
                            y=px_l, line_dash=dash_l, line_color=col_l, line_width=1.4,
                            annotation_text=f" {lbl_l}", annotation_position=pos_l,
                            annotation_font=dict(color=col_l, size=10), annotation_bgcolor="rgba(15, 23, 42, 0.88)",
                            row=1, col=1,
                        )

                    fig_st.add_trace(go.Scatter(x=d_ch.index, y=d_ch["RSI14"], name="RSI (14)", line=dict(color="#38bdf8", width=1.6)), row=2, col=1)
                    fig_st.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=2, col=1)
                    fig_st.add_hline(y=50, line_dash="dot", line_color="#eab308", row=2, col=1)
                    fig_st.add_hline(y=30, line_dash="dash", line_color="#22c55e", row=2, col=1)

                    if "Volume" in d_ch.columns:
                        vol_s = d_ch["Volume"].fillna(0)
                        vol_ma = vol_s.rolling(20).mean()
                        v_cols = ["rgba(34, 197, 94, 0.7)" if c >= o else "rgba(239, 68, 68, 0.7)" for o, c in zip(d_ch["Open"], d_ch["Close"])]
                        fig_st.add_trace(go.Bar(x=d_ch.index, y=vol_s, name="Volumen", marker_color=v_cols), row=3, col=1)
                        fig_st.add_trace(go.Scatter(x=d_ch.index, y=vol_ma, name="Ø Volumen (20)", line=dict(color="#facc15", width=1.3)), row=3, col=1)

                    st_ymin = min(float(d_ch["Low"].min()), stop_sel)
                    st_ymax = max(float(d_ch["High"].max()), t2_sel)
                    st_ysp = max(st_ymax - st_ymin, st_ymax * 0.04)
                    apply_chart_layout(
                        fig_st,
                        height=690,
                        right_pad_ratio=0.13,
                        price_tag=f"{fmt_de(float(d_ch['Close'].iloc[-1]))} €",
                        price_tag_y=float(d_ch["Close"].iloc[-1]),
                        xaxis_rangeslider_visible=False,
                        hovermode="x unified",
                    )
                    fig_st.update_yaxes(title_text="Kurs (€)", range=[st_ymin - st_ysp * 0.07, st_ymax + st_ysp * 0.07], row=1, col=1)
                    fig_st.update_yaxes(title_text="RSI", range=[15, 85], row=2, col=1)
                    fig_st.update_yaxes(title_text="Volumen", row=3, col=1)
                    st.plotly_chart(fig_st, width="stretch", config=PLOTLY_CONFIG)
                else:
                    df_w_ch = df_sel_1d.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
                    for col_w in ["Open", "High", "Low", "Close"]:
                        df_w_ch[col_w] = df_w_ch[col_w] * fx_sel_chart
                    df_w_ch["W_SMA40"] = df_w_ch["Close"].rolling(40).mean()
                    df_w_ch["W_SMA10"] = df_w_ch["Close"].rolling(10).mean()
                    df_w_plot = df_w_ch.tail(90)

                    fig_w = go.Figure()
                    fig_w.add_trace(
                        go.Candlestick(
                            x=df_w_plot.index, open=df_w_plot["Open"], high=df_w_plot["High"], low=df_w_plot["Low"], close=df_w_plot["Close"],
                            name=f"{sel_ticker} Wochenchart (€)", increasing_line_color="#22c55e", decreasing_line_color="#ef4444",
                        )
                    )
                    fig_w.add_trace(go.Scatter(x=df_w_plot.index, y=df_w_plot["W_SMA10"], name="10-Wochen-Linie (~GD 50)", line=dict(color="#f59e0b", width=1.6, dash="dot")))
                    fig_w.add_trace(go.Scatter(x=df_w_plot.index, y=df_w_plot["W_SMA40"], name="40-Wochen-Linie (~GD 200)", line=dict(color="#a855f7", width=2.2)))
                    w_min = float(df_w_plot["Low"].min())
                    w_max = float(df_w_plot["High"].max())
                    w_sp = max(w_max - w_min, w_max * 0.04)
                    apply_chart_layout(
                        fig_w,
                        height=490,
                        right_pad_ratio=0.12,
                        price_tag=f"{fmt_de(float(df_w_plot['Close'].iloc[-1]))} €",
                        price_tag_y=float(df_w_plot["Close"].iloc[-1]),
                        xaxis_rangeslider_visible=False,
                        yaxis=dict(title="Kurs in EUR (€)", range=[w_min - w_sp * 0.08, w_max + w_sp * 0.08]),
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig_w, width="stretch", config=PLOTLY_CONFIG)

    with st.expander("🔎 Einzel-Setup-Rechner: Jede beliebige Aktie weltweit prüfen", expanded=False):
        custom_tk = render_global_stock_selector(key_prefix="st_custom_check")
        if st.button("Setup & Stückzahl für diese Aktie berechnen", key="btn_st_custom_calc"):
            df_c_1d = fetch_price_history(custom_tk, period="2y", interval="1d")
            info_c = fetch_ticker_info(custom_tk)
            if df_c_1d.empty or len(df_c_1d) < 210:
                st.error("Zu wenige Kursdaten (mindestens 1 Jahr Historie nötig).")
            else:
                c_name = resolve_stock_name(custom_tk, info_c)
                c_ccy, c_fx = resolve_currency_and_fx(custom_tk, info_c)
                ev_c = evaluate_swing_trend_setup(
                    df_c_1d, fx_to_eur=c_fx, atr_swing_mult=atr_swing, atr_trend_mult=atr_trend,
                    crv_target=crv_swing, breakout_lookback=bo_lookback, require_weekly_trend=require_weekly,
                )
                if ev_c is None:
                    st.warning("Berechnung nicht möglich (Indikatoren unvollständig).")
                elif not ev_c["has_setup"]:
                    st.warning(
                        f"**{c_name} ({custom_tk})** erfüllt aktuell **kein** sauberes Swing- oder Trendfolge-Setup.\n\n"
                        f"• Wochenchart > 40W-Linie: {'✅ Ja' if ev_c['weekly_trend_ok'] else '❌ Nein'} "
                        f"· Kurs: **{fmt_de(ev_c['close_eur'])} €** · EMA 20: {fmt_de(ev_c['ema20_eur'])} € · "
                        f"GD 50: {fmt_de(ev_c['sma50_eur'])} € · GD 200: {fmt_de(ev_c['sma200_eur'])} € · RSI: {fmt_de(ev_c['rsi'], 1)}"
                    )
                else:
                    sc_c = ev_c["setup"]
                    qty_c = min(int(np.floor(max_risk_eur / sc_c["risk_per_share_eur"])), int(np.floor(trading_budget / sc_c["entry_eur"]))) if sc_c["risk_per_share_eur"] > 0 else 0
                    st.success(
                        f"✅ **{c_name} ({custom_tk})** → **{sc_c['strategie']}** ({sc_c['status']}, Score {sc_c['score']}/100)\n\n"
                        f"• **Einstieg:** {fmt_de(sc_c['entry_eur'])} € · **Stop-Loss:** {fmt_de(sc_c['stop_eur'])} € ({fmt_de(sc_c['stop_dist_pct'], 1)} %) · "
                        f"**Ziel 1:** {fmt_de(sc_c['target1_eur'])} € · **Ziel 2:** {fmt_de(sc_c['target2_eur'])} €\n"
                        f"• **Stückzahl ({fmt_de(risk_pct, 2)} % Risiko bei {fmt_de(trading_budget, 0)} € Budget):** **{qty_c} Stk.** (Einsatz: {fmt_de(qty_c * sc_c['entry_eur'])} €)"
                    )

    with st.expander("📖 Kurz-Erklärung der Begriffe & Tägliche 5-Minuten-Routine", expanded=False):
        st.markdown(
            """
**Kurz-Glossar (einfach erklärt):**
* **Stop-Buy (Kauf-Trigger):** Deine Broker-App kauft die Aktie *erst dann automatisch*, wenn sie wirklich über den genannten Kurs steigt (Beweis, dass Käufer da sind).
* **Stop-Loss:** Automatischer Sicherheits-Verkauf, falls die Aktie gegen dich läuft – begrenzt deinen Verlust genau auf dein eingestelltes Risikolimit (z. B. 1 % vom Budget).
* **CRV (Chance-Risiko-Verhältnis):** Ein CRV von `2,5 : 1` bedeutet: Für jeden riskierten Euro ist dein Kursziel 2,50 € im Plus.
* **Break-Even:** Sobald Ziel 1 erreicht ist, ziehst du den Stop-Loss auf deinen Kaufkurs nach – ab diesem Moment kannst du im Trade kein Geld mehr verlieren.
* **Trailing-Stop (Trendfolge):** Bei Ausbrüchen setzt du keinen Deckel nach oben, sondern ziehst den Stop-Loss regelmäßig unter den steigenden GD 50 nach.

**Tägliche 5-Minuten-Routine:**
1. Abends ab ca. 22:00 Uhr (nach US-Börsenschluss) oder am Wochenende diesen Reiter öffnen.
2. Oben kurz prüfen, ob dein aktuelles **Budget** stimmt.
3. Aus den **🏆 Top-3-Chancen** maximal 1–2 Aktien wählen (ohne Quartalszahlen-Warnung, nicht aus derselben Branche).
4. **ISIN, Kauf-Trigger, Stückzahl & Stop-Loss** 1:1 aus der Order-Karte in deine Broker-App übertragen.
            """
        )


# ==============================================================================
# VIEW 5: ₿ KRYPTO MAKRO, DXY, FED, ALTCOIN-ROTATION & ETF FLOWS
# ==============================================================================
elif selected_view == "₿ Krypto Makro & ETF Flows":
    st.title("₿ Krypto Makro-Cockpit & ETF Flows")

    kc_h1, kc_h2 = st.columns([3.6, 1.0])
    with kc_h1:
        st.caption(
            "Alle zentralen Makro-Treiber für Bitcoin & Altcoins auf einen Blick: "
            "US-Dollar-Index (DXY), US 10Y, Brent Öl, Fed-Inflation (PCE), Dow Jones Taktgeber, Altcoin-Rotation & ETF-Flows (EUR)."
        )
    with kc_h2:
        if st.button("🔄 Makro neu laden", width="stretch"):
            fetch_crypto_macro_bundle.clear()
            fetch_crypto_fear_and_greed.clear()
            fetch_crypto_etf_flows.clear()
            fetch_xrp_special_data.clear()
            st.rerun()

    # Daten parallel laden
    with st.spinner("Lade Krypto-Makrodaten (DXY, US 10Y, Brent, Fed/PCE, Dow Jones, Stimmung)..."):
        macro_bundle = fetch_crypto_macro_bundle()
        try:
            df_fg = fetch_crypto_fear_and_greed(limit=60)
            cur_fg_val = int(df_fg["VALUE"].iloc[-1]) if not df_fg.empty else None
        except Exception:
            df_fg = pd.DataFrame()
            cur_fg_val = None
        ampel = evaluate_crypto_macro_ampel(macro_bundle, fg_value=cur_fg_val)

    # --------------------------------------------------------------------------
    # KOPFBEREICH: 🚦 KRYPTO-MAKRO-AMPEL (GESAMTEINSCHÄTZUNG 0-100)
    # --------------------------------------------------------------------------
    st.markdown("### 🚦 Krypto-Makro-Ampel (Rückenwind-Score für Bitcoin & Altcoins)")
    a_left, a_right = st.columns([1.15, 1.45])

    with a_left:
        fig_cm = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=ampel["total_score"],
                number={"suffix": " / 100", "font": {"size": 36, "color": "#ffffff"}},
                title={"text": f"<b>{ampel['overall_label']}</b>", "font": {"size": 15}},
                gauge={
                    "axis": {"range": [0, 100], "tickvals": [0, 25, 42, 65, 100]},
                    "bar": {"color": ampel["overall_color"], "thickness": 0.28},
                    "steps": [
                        {"range": [0, 42], "color": "rgba(239, 68, 68, 0.26)"},
                        {"range": [42, 65], "color": "rgba(234, 179, 8, 0.24)"},
                        {"range": [65, 100], "color": "rgba(34, 197, 94, 0.26)"},
                    ],
                },
            )
        )
        apply_chart_layout(fig_cm, height=255, margin=dict(l=20, r=20, t=48, b=10))
        st.plotly_chart(fig_cm, width="stretch", config=PLOTLY_CONFIG)
        st.caption(
            "Skala: 0–41 🔴 Gegenwind · 42–64 🟡 Übergang · 65–100 🟢 Rückenwind | "
            "Gewichtung: DXY 30 %, Fed/PCE 25 %, 10Y & Öl 20 %, US-Aktien 15 %, Stimmung 10 %"
        )

    with a_right:
        st.markdown(
            f"""
            <div class="judgment-box" style="margin-top: 12px;">
                <div style="font-size:1.06rem; font-weight:700; margin-bottom:6px;">
                    Klartext-Fazit ({fmt_de(ampel['total_score'], 1)} / 100 Punkte): {ampel['overall_label']}
                </div>
                <div style="color:#cbd5e1; font-size:0.92rem; line-height:1.55;">
                    {ampel['overall_text']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 5 kompakte Ampel-Karten für die einzelnen Treiber
        c_s1, c_s2, c_s3 = st.columns(3)
        dxy_s = ampel["dxy"]["stats"]
        with c_s1:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">💵 1. DXY Dollar (30 %)</div>
                    <div style="font-size:1.22rem; font-weight:700; color:#fff; margin-bottom:4px;">
                        {fmt_de(dxy_s['val'], 2) if dxy_s['ok'] else '—'} Pkt.
                    </div>
                    <span class="{ampel['dxy']['badge']}">{ampel['dxy']['status']}</span>
                    <div class="fred-card-sub">1M: {fmt_signed_de(dxy_s['chg_1m'], 2, ' %')} · GD50: {fmt_de(dxy_s['sma50'], 2)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_s2:
            cpce = macro_bundle["fred"]["PCEPILFE"]
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">🏛️ 2. Fed &amp; Core-PCE (25 %)</div>
                    <div style="font-size:1.22rem; font-weight:700; color:#fff; margin-bottom:4px;">
                        {fmt_de(cpce['value'], 2)} %
                    </div>
                    <span class="{ampel['fed']['badge']}">{ampel['fed']['status']}</span>
                    <div class="fred-card-sub">2J–Leitzins: {fmt_signed_de(ampel['fed']['rate_spread'], 2, ' %')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_s3:
            s10_s = ampel["us10y"]["stats"]
            oil_s = ampel["brent"]["stats"]
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">⛽ 3. US 10Y &amp; Öl (20 %)</div>
                    <div style="font-size:1.12rem; font-weight:700; color:#fff; margin-bottom:4px;">
                        {fmt_de(s10_s['val'], 2) if s10_s['ok'] else '—'} % / {fmt_de(oil_s['val'], 1) if oil_s['ok'] else '—'} $
                    </div>
                    <span class="{ampel['duo']['badge']}">{ampel['duo']['status']}</span>
                    <div class="fred-card-sub">10J-Rendite &amp; Brent Rohöl</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        c_s4, c_s5 = st.columns(2)
        dow_s = ampel["equities"]["dow"]
        with c_s4:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">🗽 4. US-Taktgeber Dow/Nasdaq (15 %)</div>
                    <div style="font-size:1.18rem; font-weight:700; color:#fff; margin-bottom:4px;">
                        Dow {fmt_de(dow_s['val'], 0) if dow_s['ok'] else '—'} Pkt.
                    </div>
                    <span class="{ampel['equities']['badge']}">{ampel['equities']['status']}</span>
                    <div class="fred-card-sub">1M: {fmt_signed_de(dow_s['chg_1m'], 1, ' %')} · Abstand 52W-Hoch: {fmt_de(dow_s['dist_h52'], 1, ' %')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c_s5:
            st.markdown(
                f"""
                <div class="crypto-signal-card">
                    <div class="fred-card-title">🌡️ 5. Krypto-Stimmung (10 %)</div>
                    <div style="font-size:1.18rem; font-weight:700; color:#fff; margin-bottom:4px;">
                        {cur_fg_val if cur_fg_val is not None else '—'} / 100
                    </div>
                    <span class="{ampel['sentiment']['badge']}">{ampel['sentiment']['status']}</span>
                    <div class="fred-card-sub">Fear &amp; Greed Kontraindikator</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # --------------------------------------------------------------------------
    # 4 SAUBERE UNTER-TABS FÜR ÜBERSICHTLICHKEIT
    # --------------------------------------------------------------------------
    tab_dxy, tab_fed, tab_flows, tab_alt, tab_btc_panic, tab_xrp = st.tabs(
        [
            "💵 DXY & Makro-Charts (10Y / Öl / DXY)",
            "🏛️ Fed, Inflation & Dow Jones Taktgeber",
            "💸 ETF-Flows & Fear & Greed",
            "🔄 Altcoin-Rotation (ETH/BTC & SOL/BTC)",
            "🔥 BTC Panik-Check (GD 200)",
            "⚡ XRP Spezial-Analyse",
        ]
    )

    # ==========================================================================
    # SUB-TAB 1: DXY FOKUS + 3-SPALTEN STUDIO-CHARTS (US 10Y / BRENT / DXY)
    # ==========================================================================
    with tab_dxy:
        st.markdown(
            """
            <div class="crypto-explain-box">
                <strong>💡 Warum ist der DXY (US-Dollar-Index) der wichtigste Makro-Indikator für Krypto?</strong><br>
                • <strong>Gegenläufigkeit (Inverse Korrelation):</strong> Der DXY misst die Stärke des US-Dollars gegenüber anderen Hauptwährungen (v. a. Euro). Steigt der Dollar stark an, fließt globales Kapital in sichere US-Dollar-Anlagen – <strong>Bitcoin &amp; Altcoins geraten unter Druck („Krypto-Killer“)</strong>.<br>
                • <strong>Das wichtigste Kaufsignal:</strong> Dreht der DXY nach unten und fällt nachhaltig <strong>unter seine 50-Tage-Linie (GD 50)</strong>, entsteht globaler Liquiditäts-Rückenwind – historisch der Startschuss für starke Krypto-Rallys.<br>
                • <strong>Zusammenspiel mit 10Y &amp; Öl:</strong> Ein fallender <strong>Brent-Ölpreis</strong> senkt den Inflationsdruck → die <strong>US-10J-Renditen</strong> geben nach → der <strong>DXY</strong> schwächt sich ab → <strong>grünes Licht für Krypto</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )

        macro_tf = st.radio(
            "Chart-Zeitraum wählen",
            ["3M", "6M", "1J", "2J"],
            horizontal=True,
            index=2,
            key="crypto_macro_tf",
        )
        macro_days = {"3M": 65, "6M": 130, "1J": 252, "2J": 504}[macro_tf]

        # 3-Spalten-Chart wie im Börsen-Studio: US 10Y | Brent Oil | DXY
        st.markdown(f"#### 📊 Studio-Trio: US 10Y / Brent Öl / DXY ({macro_tf}, Tagesbasis)")
        trio_cols = st.columns(3)

        trio_specs = [
            {
                "col": trio_cols[0],
                "key": "US10Y",
                "title": "📈 US 10J-Rendite (Staatsanleihen)",
                "unit": "%",
                "decimals": 2,
                "color": "#38bdf8",
                "ampel_info": ampel["us10y"],
                "read_hint": "Fallend = Entlastung für Krypto · Steigend = Zinsdruck",
            },
            {
                "col": trio_cols[1],
                "key": "BRENT",
                "title": "⛽ Brent Rohöl (Inflations-Vorläufer)",
                "unit": "USD",
                "decimals": 2,
                "color": "#f59e0b",
                "ampel_info": ampel["brent"],
                "read_hint": "Fallend = weniger Inflation · Stark steigend = Zinsangst",
            },
            {
                "col": trio_cols[2],
                "key": "DXY",
                "title": "💵 DXY US-Dollar-Index (Krypto-Treiber)",
                "unit": "Pkt.",
                "decimals": 2,
                "color": "#ef4444",
                "ampel_info": ampel["dxy"],
                "read_hint": "Fallend unter GD50 = 🟢 Krypto-Rückenwind · Steigend = 🔴 Gegenwind",
            },
        ]

        for spec in trio_specs:
            with spec["col"]:
                df_m = macro_bundle["markets"].get(spec["key"], pd.DataFrame())
                a_info = spec["ampel_info"]
                st_m = a_info["stats"]

                st.markdown(f"**{spec['title']}**")
                if st_m["ok"]:
                    st.markdown(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:4px;">
                            <span style="font-size:1.15rem; font-weight:700; color:#ffffff;">
                                {fmt_de(st_m['val'], spec['decimals'])} {spec['unit']}
                                <span style="font-size:0.84rem; color:#93a1bc;">({fmt_signed_de(st_m['chg_1m'], 2, ' %')} 1M)</span>
                            </span>
                            <span class="{a_info['badge']}">{a_info['status']}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                if not df_m.empty:
                    df_c = df_m.copy()
                    df_c["SMA50"] = df_c["Close"].rolling(50).mean()
                    df_view = df_c.tail(macro_days)

                    fig_t = go.Figure()
                    fig_t.add_trace(
                        go.Scatter(
                            x=df_view.index,
                            y=df_view["Close"],
                            mode="lines",
                            name="Kurs",
                            line=dict(color=spec["color"], width=2.2),
                            hovertemplate=f"<b>{spec['title']}</b><br>Datum: %{{x|%d.%m.%Y}}<br>Stand: %{{y:.2f}} {spec['unit']}<extra></extra>",
                        )
                    )
                    fig_t.add_trace(
                        go.Scatter(
                            x=df_view.index,
                            y=df_view["SMA50"],
                            mode="lines",
                            name="GD 50",
                            line=dict(color="#e2e8f0", width=1.4, dash="dot"),
                            hovertemplate=f"GD 50: %{{y:.2f}} {spec['unit']}<extra></extra>",
                        )
                    )
                    t_last = float(df_view["Close"].iloc[-1])
                    apply_chart_layout(
                        fig_t,
                        height=320,
                        right_pad_ratio=0.14,
                        price_tag=f"{fmt_de(t_last, spec['decimals'])}",
                        price_tag_color=spec["color"],
                        price_tag_y=t_last,
                        margin=dict(l=16, r=66, t=30, b=30),
                        yaxis=dict(title=spec["unit"]),
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig_t, width="stretch", config=PLOTLY_CONFIG)
                    st.caption(f"🔎 {a_info['note']}")
                    st.caption(f"Merksatz: {spec['read_hint']}")
                else:
                    st.warning(f"Keine Daten für {spec['title']} verfügbar.")

        # ----------------------------------------------------------------------
        # DXY vs. BITCOIN (EUR) VERGLEICHSCHART + 60-TAGE-KORRELATION
        # ----------------------------------------------------------------------
        st.markdown("---")
        st.markdown("#### ⚖️ DXY (US-Dollar) vs. Bitcoin (EUR) – Der direkte Krypto-Killer-Check")

        df_dxy = macro_bundle["markets"].get("DXY", pd.DataFrame())
        df_btc = macro_bundle["markets"].get("BTC", pd.DataFrame())
        usd_to_eur_now = get_fx_rates_to_eur().get("USD", 0.925)

        if not df_dxy.empty and not df_btc.empty:
            s_dxy = df_dxy["Close"].rename("DXY")
            s_btc_eur = (df_btc["Close"] * usd_to_eur_now).rename("BTC_EUR")
            joined_db = pd.concat([s_btc_eur, s_dxy], axis=1).dropna().tail(macro_days)

            if len(joined_db) >= 20:
                corr_60 = joined_db.tail(60)["BTC_EUR"].pct_change().corr(joined_db.tail(60)["DXY"].pct_change())
                corr_val = float(corr_60) if pd.notna(corr_60) else 0.0

                eur_s = ampel["eurusd"]["stats"]
                dc1, dc2, dc3, dc4 = st.columns(4)
                dc1.metric(
                    "DXY aktuell (vs. GD 50)",
                    f"{fmt_de(dxy_s['val'], 2)} Pkt.",
                    f"{fmt_signed_de(((dxy_s['val'] / dxy_s['sma50']) - 1.0) * 100.0, 2, ' %')} zum GD 50" if dxy_s["ok"] and dxy_s["sma50"] else None,
                )
                dc2.metric(
                    "Bitcoin aktuell (EUR)",
                    f"{fmt_de(float(joined_db['BTC_EUR'].iloc[-1]), 0)} €",
                    f"{fmt_signed_de(((joined_db['BTC_EUR'].iloc[-1] / joined_db['BTC_EUR'].iloc[-22]) - 1.0) * 100.0, 1, ' %')} (1M)" if len(joined_db) >= 22 else None,
                )
                dc3.metric(
                    "EUR / USD Wechselkurs",
                    f"{fmt_de(eur_s['val'], 4)} $" if eur_s["ok"] else "—",
                    f"{fmt_signed_de(eur_s['chg_1m'], 2, ' %')} (1M)" if eur_s["ok"] else None,
                )
                dc4.metric(
                    "60T-Korrelation (BTC vs. DXY)",
                    fmt_de(corr_val, 2),
                    "Gegenläufig (typisch)" if corr_val < -0.15 else ("Gleichläufig" if corr_val > 0.15 else "Neutral"),
                )

                invert_dxy = st.checkbox(
                    "🔁 DXY-Achse umgedreht anzeigen (zeigt direkt, wie gut ein fallender Dollar steigendem Bitcoin entspricht)",
                    value=True,
                )

                fig_vs = make_subplots(specs=[[{"secondary_y": True}]])
                fig_vs.add_trace(
                    go.Scatter(
                        x=joined_db.index,
                        y=joined_db["BTC_EUR"],
                        mode="lines",
                        name="Bitcoin (EUR €)",
                        line=dict(color="#f59e0b", width=2.5),
                        hovertemplate="<b>Bitcoin</b>: %{y:,.0f} €<extra></extra>",
                    ),
                    secondary_y=False,
                )
                fig_vs.add_trace(
                    go.Scatter(
                        x=joined_db.index,
                        y=joined_db["DXY"],
                        mode="lines",
                        name="DXY US-Dollar" + (" (umgedreht)" if invert_dxy else ""),
                        line=dict(color="#ef4444", width=2.0, dash="dot"),
                        hovertemplate="<b>DXY</b>: %{y:.2f} Pkt.<extra></extra>",
                    ),
                    secondary_y=True,
                )
                apply_chart_layout(
                    fig_vs,
                    height=390,
                    margin=dict(l=55, r=55, t=36, b=36),
                    hovermode="x unified",
                )
                fig_vs.update_yaxes(
                    title_text="Bitcoin in EUR (€)",
                    title_font=dict(color="#f59e0b"),
                    tickfont=dict(color="#f59e0b"),
                    secondary_y=False,
                )
                fig_vs.update_yaxes(
                    title_text="DXY US-Dollar-Index (Pkt.)" + (" ↓ invertiert" if invert_dxy else ""),
                    title_font=dict(color="#ef4444"),
                    tickfont=dict(color="#ef4444"),
                    autorange="reversed" if invert_dxy else True,
                    showgrid=False,
                    secondary_y=True,
                )
                st.plotly_chart(fig_vs, width="stretch", config=PLOTLY_CONFIG)
                st.caption(
                    "💡 Lesehilfe: Bei aktivierter umgedrehter DXY-Achse gilt: Laufen beide Linien gemeinsam nach oben, "
                    "treibt ein schwächerer Dollar (niedrigerer DXY) den Bitcoin-Kurs nach oben."
                )

    # ==========================================================================
    # SUB-TAB 2: FED, INFLATION (PCE), ZINSERWARTUNG & DOW JONES TAKTGEBER
    # ==========================================================================
    with tab_fed:
        st.markdown("#### 🏛️ Fed-Fokus: Zinserwartung, PCE-Inflation, US-BIP & Arbeitsmarkt")
        st.caption(
            "Die US-Notenbank Fed steuert ihre Zinspolitik primär über die Core-PCE-Inflation, das BIP-Wachstum und den Arbeitsmarkt."
        )

        # Live-Zinserwartungs-Ampel + Direkt-Link zum CME FedWatch Tool
        fed_box_l, fed_box_r = st.columns([2.2, 1.0])
        dgs2_f = macro_bundle["fred"]["DGS2"]
        fed_f = macro_bundle["fred"]["FEDFUNDS"]
        spread_val = ampel["fed"]["rate_spread"]

        with fed_box_l:
            st.markdown(
                f"""
                <div class="judgment-box">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                        <span style="font-size:1.02rem; font-weight:700; color:#ffffff;">🎯 Live-Zinserwartung am Anleihemarkt (FedWatch-Proxy)</span>
                        <span class="{ampel['fed']['stance_badge']}">{ampel['fed']['stance']}</span>
                    </div>
                    <div style="color:#cbd5e1; font-size:0.90rem; line-height:1.55;">
                        Aktueller US-Leitzins: <strong>{fmt_de(fed_f['value'], 2)} %</strong> &nbsp;|&nbsp;
                        US 2-Jahres-Rendite: <strong>{fmt_de(dgs2_f['value'], 2)} %</strong> &nbsp;|&nbsp;
                        Differenz (2J − Leitzins): <strong>{fmt_signed_de(spread_val, 2, ' %')}</strong><br>
                        <span style="color:#93a1bc; font-size:0.84rem;">
                        Erklärung: Liegt die 2-Jahres-Rendite deutlich <strong>unter</strong> dem Leitzins, erwartet der Markt Zinssenkungen (🟢 gut für Krypto).
                        Liegt sie deutlich <strong>darüber</strong>, fürchtet der Markt steigende oder länger hohe Zinsen (🔴 Gegenwind).
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with fed_box_r:
            st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
            st.link_button(
                "🔗 Offizielles CME FedWatch Tool öffnen",
                "https://www.cmegroup.com/markets/interest-rates/cme-fedwatch-tool.html",
                width="stretch",
            )
            st.caption("Öffnet die exakte CME-Zinswahrscheinlichkeitstabelle für alle kommenden Fed-Sitzungen.")

        # 4 Fed-Daten-Karten (Core-PCE, Headline-PCE, US-BIP, Arbeitsmarkt)
        f_cols = st.columns(4)
        fed_card_ids = ["PCEPILFE", "PCEPI", "A191RL1Q225SBEA", "UNRATE"]
        for col, sid in zip(f_cols, fed_card_ids):
            item = macro_bundle["fred"][sid]
            delta_str = fmt_signed_de(item["delta"], item["decimals"], item["unit"])
            if sid in ("PCEPILFE", "PCEPI"):
                if item["value"] <= 2.5:
                    b_cls, b_txt = "badge-green", "🟢 Zielnah (Dovish)"
                elif item["value"] <= 3.1:
                    b_cls, b_txt = "badge-yellow", "🟡 Erhöht"
                else:
                    b_cls, b_txt = "badge-red", "🔴 Hoch (Hawkish)"
            elif sid == "A191RL1Q225SBEA":
                if 1.5 <= item["value"] <= 3.2:
                    b_cls, b_txt = "badge-green", "🟢 Solides Wachstum"
                elif item["value"] > 3.2:
                    b_cls, b_txt = "badge-yellow", "🟡 Sehr stark (Zinsdruck)"
                else:
                    b_cls, b_txt = "badge-red", "🔴 Schwach"
            else:  # UNRATE
                if item["value"] <= 4.3:
                    b_cls, b_txt = "badge-green", "🟢 Stabil"
                elif item["value"] <= 4.8:
                    b_cls, b_txt = "badge-yellow", "🟡 Etwas weicher"
                else:
                    b_cls, b_txt = "badge-red", "🔴 Rezessions-Warnung"

            with col:
                st.markdown(
                    f"""
                    <div class="fred-card">
                        <div class="fred-card-title">{item['title']}</div>
                        <div class="fred-card-val">{fmt_de(item['value'], item['decimals'])}{item['unit']}</div>
                        <span class="{b_cls}">{b_txt}</span>
                        <div class="fred-card-sub">
                            Änderung z. Vorwert: <strong>{delta_str}</strong><br>
                            Stand: {item['date']} · {item['source']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(item["explain"])

        # US-Aktienmarkt-Taktgeber (Dow Jones & Nasdaq 100)
        st.markdown("---")
        st.markdown("#### 🗽 US-Aktienmarkt-Taktgeber: Dow Jones & Nasdaq 100 (Risk-On-Check)")
        st.caption(
            "Solange der Dow Jones und der Nasdaq 100 ihre Aufwärtstrends (höhere Tiefs über GD 50 / GD 200) halten, "
            "bleibt das Risiko-Umfeld für eine Bitcoin-Erholung und Altcoins konstruktiv."
        )

        df_dow = macro_bundle["markets"].get("DOW", pd.DataFrame())
        df_ndx = macro_bundle["markets"].get("NDX", pd.DataFrame())
        dow_st = ampel["equities"]["dow"]
        ndx_st = ampel["equities"]["ndx"]

        eq_m1, eq_m2, eq_m3, eq_m4 = st.columns(4)
        eq_m1.metric(
            "Dow Jones Stand",
            f"{fmt_de(dow_st['val'], 0)} Pkt." if dow_st["ok"] else "—",
            f"{fmt_signed_de(dow_st['chg_1m'], 1, ' %')} (1M)" if dow_st["ok"] else None,
        )
        eq_m2.metric(
            "Dow Abstand 52W-Hoch",
            fmt_de(dow_st["dist_h52"], 1, " %") if dow_st["ok"] else "—",
            "Über GD 200" if (dow_st["ok"] and dow_st["val"] > dow_st["sma200"]) else "Unter GD 200",
        )
        eq_m3.metric(
            "Nasdaq 100 Stand",
            f"{fmt_de(ndx_st['val'], 0)} Pkt." if ndx_st["ok"] else "—",
            f"{fmt_signed_de(ndx_st['chg_1m'], 1, ' %')} (1M)" if ndx_st["ok"] else None,
        )
        eq_m4.metric(
            "Wall-Street-Ampel",
            ampel["equities"]["status"],
            "Taktgeber für Risiko-Assets",
        )

        if not df_dow.empty:
            df_dw = df_dow.copy()
            df_dw["SMA50"] = df_dw["Close"].rolling(50).mean()
            df_dw["SMA200"] = df_dw["Close"].rolling(200).mean()
            df_dw_view = df_dw.tail(252)
            h52_dow = float(df_dw_view["High"].max())
            l60_dow = float(df_dw_view["Low"].tail(60).min())

            fig_dow = go.Figure()
            fig_dow.add_trace(
                go.Scatter(
                    x=df_dw_view.index,
                    y=df_dw_view["Close"],
                    mode="lines",
                    name="Dow Jones (Pkt.)",
                    line=dict(color="#38bdf8", width=2.4),
                    fill="tozeroy",
                    fillcolor="rgba(56, 189, 248, 0.08)",
                )
            )
            fig_dow.add_trace(
                go.Scatter(
                    x=df_dw_view.index,
                    y=df_dw_view["SMA50"],
                    mode="lines",
                    name="GD 50",
                    line=dict(color="#f59e0b", width=1.6, dash="dot"),
                )
            )
            fig_dow.add_trace(
                go.Scatter(
                    x=df_dw_view.index,
                    y=df_dw_view["SMA200"],
                    mode="lines",
                    name="GD 200 (Langfrist-Trend)",
                    line=dict(color="#a855f7", width=1.8),
                )
            )
            fig_dow.add_hline(
                y=h52_dow,
                line_dash="dash",
                line_color="#22c55e",
                annotation_text=f" 52W-Hoch / Widerstand: {fmt_de(h52_dow, 0)} Pkt.",
                annotation_position="top left",
                annotation_font=dict(color="#4ade80", size=11),
            )
            fig_dow.add_hline(
                y=l60_dow,
                line_dash="dot",
                line_color="#ef4444",
                annotation_text=f" Wichtiger 3M-Support: {fmt_de(l60_dow, 0)} Pkt.",
                annotation_position="bottom left",
                annotation_font=dict(color="#f87171", size=11),
            )
            dow_last = float(df_dw_view["Close"].iloc[-1])
            apply_chart_layout(
                fig_dow,
                height=390,
                right_pad_ratio=0.11,
                price_tag=f"{fmt_de(dow_last, 0)} Pkt.",
                price_tag_color="#38bdf8",
                price_tag_y=dow_last,
                yaxis=dict(title="Dow Jones Punkte"),
                hovermode="x unified",
            )
            st.plotly_chart(fig_dow, width="stretch", config=PLOTLY_CONFIG)
            st.caption(f"🔎 Einschätzung: {ampel['equities']['note']}")

    # ==========================================================================
    # SUB-TAB 3: ETF-FLOWS (EUR) & CRYPTO FEAR & GREED BAROMETER
    # ==========================================================================
    with tab_flows:
        st.subheader("🌡️ Barometer der Kryptostimmung (Crypto Fear & Greed)")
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
                height=320,
                right_pad_ratio=0.11,
                price_tag=f"{cur_fg} / 100",
                price_tag_color=fg_bar_color,
                price_tag_y=cur_fg,
                yaxis=dict(range=[0, 100], title="Punkte (0–100)"),
                hovermode="x unified",
            )
            st.plotly_chart(fig_fg_hist, width="stretch", config=PLOTLY_CONFIG)
        else:
            st.warning("Crypto Fear & Greed Index konnte aktuell nicht geladen werden.")

        st.markdown("---")
        st.subheader("💸 Krypto-ETF & ETP Kapitalflüsse (BTC, ETH, SOL, XRP, ADA, XLM, HBAR)")
        st.caption(
            "Hinweis: Indikative Flow-Schätzung auf Basis von Marktvolumen, Kursbewegung und geschätztem ETF/ETP-Volumen in EUR (kein offizieller Emittenten-Feed)."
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

    # ==========================================================================
    # SUB-TAB 4: ALTCOIN-ROTATION-CHECK (ETH/BTC & SOL/BTC)
    # ==========================================================================
    with tab_alt:
        st.markdown("#### 🔄 Altcoin-Rotation-Check: Fließt Kapital von Bitcoin in Altcoins?")
        st.markdown(
            """
            <div class="info-callout" style="margin-bottom:14px;">
                <strong>So liest du die Verhältnis-Charts (ETH/BTC &amp; SOL/BTC):</strong><br>
                • <strong>Linie steigt über die 50-Tage-Linie (🟢):</strong> Ethereum bzw. Solana entwickeln sich stärker als Bitcoin –
                ein frühes Zeichen für eine beginnende <strong>Altcoin-Rotation (Altseason)</strong>.<br>
                • <strong>Linie fällt unter die 50-Tage-Linie (🔴):</strong> <strong>Bitcoin-Dominanz</strong> – Anleger bleiben vorsichtig und bevorzugen Bitcoin gegenüber Altcoins.
            </div>
            """,
            unsafe_allow_html=True,
        )

        df_btc_r = macro_bundle["markets"].get("BTC", pd.DataFrame())
        df_eth_r = macro_bundle["markets"].get("ETH", pd.DataFrame())
        df_sol_r = macro_bundle["markets"].get("SOL", pd.DataFrame())

        alt_c1, alt_c2 = st.columns(2)
        ratio_specs = [
            (alt_c1, "ETH / BTC (Ethereum vs. Bitcoin)", df_eth_r, "#60a5fa", 5),
            (alt_c2, "SOL / BTC (Solana vs. Bitcoin)", df_sol_r, "#a855f7", 6),
        ]

        for col_r, r_title, df_alt, r_color, r_dec in ratio_specs:
            with col_r:
                st.markdown(f"**{r_title}**")
                if not df_btc_r.empty and not df_alt.empty:
                    joined_r = pd.concat(
                        [df_alt["Close"].rename("ALT"), df_btc_r["Close"].rename("BTC")],
                        axis=1,
                    ).dropna()
                    if len(joined_r) >= 30:
                        joined_r["RATIO"] = joined_r["ALT"] / joined_r["BTC"]
                        joined_r["SMA50"] = joined_r["RATIO"].rolling(50).mean()
                        view_r = joined_r.tail(252)
                        cur_r = float(view_r["RATIO"].iloc[-1])
                        sma_r = float(view_r["SMA50"].iloc[-1]) if pd.notna(view_r["SMA50"].iloc[-1]) else cur_r
                        chg_30_r = ((cur_r / float(view_r["RATIO"].iloc[-22])) - 1.0) * 100.0 if len(view_r) >= 22 else 0.0

                        if cur_r > sma_r and chg_30_r > 0:
                            r_badge, r_status = "badge-green", "🟢 Altcoin-Stärke (über GD 50)"
                        elif cur_r > sma_r:
                            r_badge, r_status = "badge-yellow", "🟡 Stabilisierung (über GD 50)"
                        else:
                            r_badge, r_status = "badge-red", "🔴 Bitcoin-Dominanz (unter GD 50)"

                        st.markdown(
                            f"""
                            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; margin-bottom:6px;">
                                <span style="font-size:1.05rem; font-weight:700; color:#ffffff;">
                                    {cur_r:.{r_dec}f} <span style="font-size:0.84rem; color:#93a1bc;">({fmt_signed_de(chg_30_r, 1, ' %')} 1M)</span>
                                </span>
                                <span class="{r_badge}">{r_status}</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        fig_r = go.Figure()
                        fig_r.add_trace(
                            go.Scatter(
                                x=view_r.index,
                                y=view_r["RATIO"],
                                mode="lines",
                                name=r_title.split(" ")[0],
                                line=dict(color=r_color, width=2.2),
                            )
                        )
                        fig_r.add_trace(
                            go.Scatter(
                                x=view_r.index,
                                y=view_r["SMA50"],
                                mode="lines",
                                name="GD 50",
                                line=dict(color="#f59e0b", width=1.5, dash="dot"),
                            )
                        )
                        apply_chart_layout(
                            fig_r,
                            height=350,
                            right_pad_ratio=0.13,
                            price_tag=f"{cur_r:.{r_dec}f}",
                            price_tag_color=r_color,
                            price_tag_y=cur_r,
                            yaxis=dict(title="Verhältnis (Ratio)"),
                            hovermode="x unified",
                        )
                        st.plotly_chart(fig_r, width="stretch", config=PLOTLY_CONFIG)
                    else:
                        st.info("Nicht genügend historische Daten für dieses Ratio.")
                else:
                    st.warning("Kursdaten für das Altcoin-Ratio aktuell nicht verfügbar.")


    # ==========================================================================
    # SUB-TAB 4B: 🔥 BTC PANIK-CHECK (PANIK-WELLE, GD 200 & HARTE STOP-MARKE)
    # ==========================================================================
    with tab_btc_panic:
        st.markdown("#### 🔥 Bitcoin Panik-Welle & Übertreibungs-Check (GD 200 & Zwangsverkäufe)")
        st.caption(
            "Misst akute Bitcoin-Übertreibungen (Abstand unter GD 200, Drawdown, Volumen-Liquidationen) als Wellenverlauf "
            "und liefert das lokale 14-Tage-Tief als harte Invalidierungsmarke für taktische Setups."
        )

        df_btc_p = macro_bundle["markets"].get("BTC", pd.DataFrame())
        usd_eur_btc = get_fx_rates_to_eur().get("USD", 0.925)
        btc_p = analyze_btc_panic_setup(df_btc_p, df_fg, usd_eur_btc)

        if not btc_p.get("ok"):
            st.warning("Aktuell konnten keine ausreichenden Bitcoin-Kursdaten geladen werden.")
        else:
            bp_l, bp_r = st.columns([1.1, 1.5])
            with bp_l:
                fig_bp_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=btc_p["cur_wave"],
                        number={"suffix": " / 100", "font": {"size": 34, "color": "#ffffff"}},
                        title={"text": "<b>BTC PANIK-WELLE</b>", "font": {"size": 15}},
                        gauge={
                            "axis": {"range": [0, 100], "tickvals": [0, 25, 48, 70, 100]},
                            "bar": {"color": btc_p["btc_color"], "thickness": 0.28},
                            "steps": [
                                {"range": [0, 25], "color": "rgba(34, 197, 94, 0.25)"},
                                {"range": [25, 48], "color": "rgba(56, 189, 248, 0.22)"},
                                {"range": [48, 70], "color": "rgba(234, 179, 8, 0.26)"},
                                {"range": [70, 100], "color": "rgba(239, 68, 68, 0.30)"},
                            ],
                        },
                    )
                )
                apply_chart_layout(fig_bp_g, height=245, margin=dict(l=20, r=20, t=44, b=10))
                st.plotly_chart(fig_bp_g, width="stretch", config=PLOTLY_CONFIG)

            with bp_r:
                st.markdown(
                    f"""
                    <div class="judgment-box" style="margin-top: 10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                            <span style="font-size:1.04rem; font-weight:700; color:#ffffff;">{btc_p['btc_phase']}</span>
                            <span class="{btc_p['liq_badge']}">{btc_p['liq_status']}</span>
                        </div>
                        <div style="color:#cbd5e1; font-size:0.91rem; line-height:1.55;">
                            {btc_p['btc_advice']}<br>
                            <span style="color:#93a1bc; font-size:0.84rem;">{btc_p['liq_note']}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                bm1, bm2, bm3, bm4 = st.columns(4)
                bm1.metric("Bitcoin (EUR)", f"{fmt_de(btc_p['close_eur'], 0)} €", f"{fmt_de(btc_p['close_usd'], 0)} $")
                bm2.metric("Abstand GD 200", fmt_signed_de(btc_p["dist_200"], 1, " %"), f"GD200: {fmt_de(btc_p['sma200_eur'], 0)} €")
                bm3.metric("Drawdown 52W-Hoch", fmt_de(btc_p["dd_52w"], 1, " %"), f"RSI: {fmt_de(btc_p['rsi_now'], 1)}")
                bm4.metric(
                    "🛑 Harte Stop-Marke (14T-Tief)",
                    f"{fmt_de(btc_p['low_14d_eur'], 0)} €",
                    f"{fmt_de(btc_p['low_14d_usd'], 0)} $ ({fmt_de(btc_p['dist_to_stop_pct'], 1, ' %')})",
                )

            # 2-Panel Chart: BTC Panik-Welle + BTC (EUR) vs. GD 200 & 14T-Stop
            df_bp_plot = btc_p["df"].tail(365).copy()
            df_bp_plot["CLOSE_EUR"] = df_bp_plot["Close"] * usd_eur_btc
            df_bp_plot["SMA200_EUR"] = df_bp_plot["SMA200"] * usd_eur_btc

            fig_bp = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.07,
                row_heights=[0.46, 0.54],
                subplot_titles=(
                    "Bitcoin Panik-Welle (0 = Keine Panik · 100 = Extreme Kapitulation)",
                    "Bitcoin (EUR) vs. GD 200 & Harte 14-Tage-Invalidierungsmarke",
                ),
            )
            fig_bp.add_hrect(y0=0, y1=25, fillcolor="rgba(34, 197, 94, 0.09)", line_width=0, row=1, col=1)
            fig_bp.add_hrect(y0=48, y1=70, fillcolor="rgba(234, 179, 8, 0.11)", line_width=0, row=1, col=1)
            fig_bp.add_hrect(y0=70, y1=100, fillcolor="rgba(239, 68, 68, 0.16)", line_width=0, row=1, col=1)
            fig_bp.add_hline(y=70, line_dash="dot", line_color="#ef4444", annotation_text=" 🔴 Große BTC-Panik (≥ 70)", annotation_position="top left", annotation_font=dict(color="#f87171", size=10), row=1, col=1)

            fig_bp.add_trace(
                go.Scatter(
                    x=df_bp_plot.index,
                    y=df_bp_plot["BTC_PANIC_WAVE"],
                    mode="lines",
                    name="🔥 BTC Panik-Welle",
                    line=dict(color="#f97316", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(249, 115, 22, 0.16)",
                ),
                row=1,
                col=1,
            )
            fig_bp.add_trace(
                go.Scatter(
                    x=df_bp_plot.index,
                    y=df_bp_plot["CLOSE_EUR"],
                    mode="lines",
                    name="Bitcoin (EUR €)",
                    line=dict(color="#f59e0b", width=2.3),
                ),
                row=2,
                col=1,
            )
            fig_bp.add_trace(
                go.Scatter(
                    x=df_bp_plot.index,
                    y=df_bp_plot["SMA200_EUR"],
                    mode="lines",
                    name="GD 200 (EUR)",
                    line=dict(color="#a855f7", width=1.8, dash="dot"),
                ),
                row=2,
                col=1,
            )
            fig_bp.add_hline(
                y=btc_p["low_14d_eur"],
                line_dash="dash",
                line_color="#ef4444",
                line_width=1.4,
                annotation_text=f" 🛑 14T-Tief / Stop: {fmt_de(btc_p['low_14d_eur'], 0)} € ({fmt_de(btc_p['low_14d_usd'], 0)} $)",
                annotation_position="bottom left",
                annotation_font=dict(color="#f87171", size=10),
                annotation_bgcolor="rgba(15, 23, 42, 0.84)",
                row=2,
                col=1,
            )
            apply_chart_layout(
                fig_bp,
                height=590,
                right_pad_ratio=0.11,
                price_tag=f"Welle: {fmt_de(btc_p['cur_wave'], 1)}",
                price_tag_color=btc_p["btc_color"],
                price_tag_y=btc_p["cur_wave"],
                price_tag_row=1,
                hovermode="x unified",
            )
            fig_bp.add_annotation(
                x=df_bp_plot.index[-1],
                y=btc_p["close_eur"],
                xref="x2",
                yref="y2",
                text=f"<b>{fmt_de(btc_p['close_eur'], 0)} €</b>",
                showarrow=False,
                xanchor="left",
                yanchor="middle",
                xshift=10,
                font=dict(color="#ffffff", size=11),
                bgcolor="rgba(15, 23, 42, 0.94)",
                bordercolor="#f59e0b",
                borderwidth=1.4,
                borderpad=4,
            )
            fig_bp.add_trace(
                go.Scatter(
                    x=[df_bp_plot.index[-1]],
                    y=[btc_p["close_eur"]],
                    mode="markers",
                    marker=dict(size=9, color="#ffffff", line=dict(width=2.5, color="#f59e0b")),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=2,
                col=1,
            )
            fig_bp.update_yaxes(title_text="BTC Panik (0–100)", range=[0, 102], row=1, col=1)
            fig_bp.update_yaxes(title_text="Bitcoin (EUR €)", row=2, col=1)
            st.plotly_chart(fig_bp, width="stretch", config=PLOTLY_CONFIG)

    # ==========================================================================
    # SUB-TAB 5: ⚡ XRP SPEZIAL-ANALYSE (MULTI-TIMEFRAME 1D/4H, DIVERGENZ & USD/EUR)
    # ==========================================================================
    with tab_xrp:
        st.markdown("#### ⚡ XRP Spezial-Analyse: Kompression, 4H-RSI-Divergenz & Ausbruchs-Check")
        st.caption(
            "Spezielle Multi-Timeframe-Auswertung für XRP mit Tageschart (1D), 4-Stunden-Chart (4H), "
            "automatischer RSI-Divergenz-Erkennung, 3-Punkte-Falschausbruch-Schutz und USD/EUR-Umschalter."
        )

        with st.spinner("Lade XRP Tages- & 4-Stunden-Daten..."):
            xrp_data = fetch_xrp_special_data()

        if xrp_data["df_1d"].empty:
            st.warning("Aktuell konnten keine XRP-USD Kursdaten geladen werden.")
        else:
            xrp = analyze_xrp_special(xrp_data["df_1d"], xrp_data["df_4h"], xrp_data["usd_to_eur"])
            fx_xrp = xrp["usd_to_eur"]
            lv = xrp["levels"]

            def _fmt_dual(usd_val: float, dec: int = 3) -> str:
                return f"{fmt_de(usd_val, dec)} $ ({fmt_de(usd_val * fx_xrp, dec)} €)"

            # Währungs- & Chart-Steuerung
            xc1, xc2, xc3 = st.columns([1.6, 1.3, 1.4])
            with xc1:
                xrp_ccy_mode = st.radio(
                    "Chart-Währung (Orderbuch-Hinweis beachten)",
                    ["USD ($) – Empfohlen für Chartmarken", "EUR (€) – Depot-Ansicht"],
                    horizontal=True,
                    index=0,
                    key="xrp_ccy_mode",
                )
            with xc2:
                xrp_tf_mode = st.radio(
                    "Zeitebene",
                    ["Tageschart (1D – Großes Bild)", "4-Stunden-Chart (4H – Lupe)"],
                    horizontal=True,
                    index=0,
                    key="xrp_tf_mode",
                )
            with xc3:
                default_vid_marks = 0.70 <= xrp["close_usd"] <= 1.75
                show_video_marks = st.checkbox(
                    "📌 Video-Referenzmarken einblenden (0,85 / 0,89 / 1,00 / 1,25 / 1,47 $)",
                    value=default_vid_marks,
                    key="xrp_video_marks",
                )

            use_eur = xrp_ccy_mode.startswith("EUR")
            mult = fx_xrp if use_eur else 1.0
            sym = "€" if use_eur else "$"

            # Top-KPIs (immer beide Währungen sichtbar!)
            xk1, xk2, xk3, xk4, xk5 = st.columns(5)
            xk1.metric(
                "XRP Kurs (USD)",
                f"{fmt_de(xrp['close_usd'], 4)} $",
                f"{fmt_signed_de(xrp['chg_24h'], 2, ' %')} (24h)",
            )
            xk2.metric(
                "XRP Kurs (EUR)",
                f"{fmt_de(xrp['close_eur'], 4)} €",
                f"{fmt_signed_de(xrp['chg_7d'], 2, ' %')} (7T)",
            )
            xk3.metric("Tages-RSI (14)", fmt_de(xrp["rsi_1d"], 1), "Über 50 = Bullisch" if xrp["rsi_1d"] >= 50 else "Unter 50 = Noch abwartend")
            xk4.metric("4H-RSI (14)", fmt_de(xrp["rsi_4h"], 1), "Frühindikator")
            xk5.metric("14T-Spanne (Kompression)", f"{fmt_de(xrp['range_width_14_pct'], 1)} %", f"{xrp['wick_count']}× Docht-Verteidigung")

            # 4 Signal-Ampel-Karten (Die 4 Kern-Checks aus der Analyse)
            st.markdown("#### 🚦 Die 4 technischen Kern-Signale für XRP")
            xs1, xs2, xs3, xs4 = st.columns(4)
            with xs1:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">1. Tauziehen / Kompression</div>
                        <span class="{xrp['comp_badge']}">{xrp['comp_status']}</span>
                        <div class="fred-card-sub">{xrp['comp_note']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with xs2:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">2. 4H-RSI-Divergenz</div>
                        <span class="{xrp['div_4h']['badge']}">{xrp['div_4h']['status']}</span>
                        <div class="fred-card-sub">{xrp['div_4h']['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with xs3:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">3. Tages-RSI &amp; Kanal</div>
                        <span class="{xrp['rsi_badge']}">{xrp['rsi_status']}</span>
                        <div class="fred-card-sub">{xrp['rsi_note']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with xs4:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">4. Volumen (Fakeout-Filter)</div>
                        <span class="{xrp['vol_badge']}">{xrp['vol_status']}</span>
                        <div class="fred-card-sub">{xrp['vol_note']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Interaktiver Multi-Panel-Chart (Kurs + RSI mit 30/50/70 + Volumen)
            is_4h = xrp_tf_mode.startswith("4-Stunden") and not xrp["d4"].empty
            df_xplot = xrp["d4"].tail(180).copy() if is_4h else xrp["d1"].tail(150).copy()
            for p_col in ["Open", "High", "Low", "Close", "SMA20", "SMA50", "SMA200"]:
                if p_col in df_xplot.columns:
                    df_xplot[p_col] = df_xplot[p_col] * mult

            tf_label_txt = "4-Stunden-Chart (4H – Lupe)" if is_4h else "Tageschart (1D – Großes Bild)"
            st.markdown(f"#### 📈 XRP / {'EUR' if use_eur else 'USD'} – {tf_label_txt}")

            fig_xrp = make_subplots(
                rows=3,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.045,
                row_heights=[0.58, 0.22, 0.20],
            )

            # Nachfrage- / Kompressionszone schattiert
            if show_video_marks:
                fig_xrp.add_hrect(
                    y0=0.90 * mult,
                    y1=1.00 * mult,
                    fillcolor="rgba(56, 189, 248, 0.13)",
                    line_width=0,
                    row=1,
                    col=1,
                )
            else:
                fig_xrp.add_hrect(
                    y0=lv["demand_low_usd"] * mult,
                    y1=lv["breakout_usd"] * mult,
                    fillcolor="rgba(56, 189, 248, 0.12)",
                    line_width=0,
                    row=1,
                    col=1,
                )

            fig_xrp.add_trace(
                go.Candlestick(
                    x=df_xplot.index,
                    open=df_xplot["Open"],
                    high=df_xplot["High"],
                    low=df_xplot["Low"],
                    close=df_xplot["Close"],
                    name=f"XRP ({sym})",
                    increasing_line_color="#22c55e",
                    decreasing_line_color="#ef4444",
                ),
                row=1,
                col=1,
            )
            fig_xrp.add_trace(
                go.Scatter(x=df_xplot.index, y=df_xplot["SMA20"], name="GD 20", line=dict(color="#38bdf8", width=1.2)),
                row=1,
                col=1,
            )
            fig_xrp.add_trace(
                go.Scatter(x=df_xplot.index, y=df_xplot["SMA50"], name="GD 50", line=dict(color="#f59e0b", width=1.5, dash="dot")),
                row=1,
                col=1,
            )
            if not is_4h:
                fig_xrp.add_trace(
                    go.Scatter(x=df_xplot.index, y=df_xplot["SMA200"], name="GD 200", line=dict(color="#a855f7", width=1.7)),
                    row=1,
                    col=1,
                )
                # 60-Tage-Trendkanal im Tageschart einzeichnen
                if not xrp["channel_df"].empty:
                    ch_df = xrp["channel_df"] * mult
                    fig_xrp.add_trace(
                        go.Scatter(
                            x=ch_df.index,
                            y=ch_df["UPPER"],
                            name="Trendkanal (60T)",
                            line=dict(color="rgba(148, 163, 184, 0.55)", width=1.3, dash="dash"),
                        ),
                        row=1,
                        col=1,
                    )
                    fig_xrp.add_trace(
                        go.Scatter(
                            x=ch_df.index,
                            y=ch_df["LOWER"],
                            name="Trendkanal unten",
                            line=dict(color="rgba(148, 163, 184, 0.55)", width=1.3, dash="dash"),
                            showlegend=False,
                        ),
                        row=1,
                        col=1,
                    )

            # Schlüssel-Kursmarken im Chart
            if show_video_marks:
                marks_to_draw = [
                    ("Kanal-Ziel (1,47 $)", 1.47 * mult, "#22c55e", "dash", "top left"),
                    ("Ziel 1 (1,25 $)", 1.25 * mult, "#4ade80", "dot", "top left"),
                    ("Ausbruch-Hürde (1,00 $)", 1.00 * mult, "#eab308", "solid", "top left"),
                    ("Bruchmarke (0,89 $)", 0.89 * mult, "#f97316", "dash", "bottom left"),
                    ("Risiko-Ziel (0,85 $)", 0.85 * mult, "#ef4444", "dot", "bottom left"),
                ]
            else:
                marks_to_draw = [
                    (f"Kursziel 2 ({fmt_de(lv['target2_usd'] * mult, 3)} {sym})", lv["target2_usd"] * mult, "#22c55e", "dash", "top left"),
                    (f"Kursziel 1 ({fmt_de(lv['target1_usd'] * mult, 3)} {sym})", lv["target1_usd"] * mult, "#4ade80", "dot", "top left"),
                    (f"Ausbruch ({fmt_de(lv['breakout_usd'] * mult, 3)} {sym})", lv["breakout_usd"] * mult, "#eab308", "solid", "top left"),
                    (f"Bruchmarke ({fmt_de(lv['breakdown_usd'] * mult, 3)} {sym})", lv["breakdown_usd"] * mult, "#ef4444", "dash", "bottom left"),
                ]

            for lbl_m, y_m, col_m, dash_m, pos_m in marks_to_draw:
                fig_xrp.add_hline(
                    y=y_m,
                    line_dash=dash_m,
                    line_color=col_m,
                    line_width=1.25,
                    annotation_text=f" {lbl_m}",
                    annotation_position=pos_m,
                    annotation_font=dict(color=col_m, size=10),
                    annotation_bgcolor="rgba(15, 23, 42, 0.82)",
                    row=1,
                    col=1,
                )

            # Row 2: RSI (14) mit 30 / 50 / 70 Linie + 4H Divergenz-Markierung
            fig_xrp.add_trace(
                go.Scatter(x=df_xplot.index, y=df_xplot["RSI14"], name="RSI (14)", line=dict(color="#38bdf8", width=1.8)),
                row=2,
                col=1,
            )
            fig_xrp.add_hline(y=70, line_dash="dash", line_color="#ef4444", line_width=1.0, row=2, col=1)
            fig_xrp.add_hline(
                y=50,
                line_dash="dot",
                line_color="#eab308",
                line_width=1.2,
                annotation_text=" 50er-Trendwende-Linie",
                annotation_position="top left",
                annotation_font=dict(color="#facc15", size=9),
                row=2,
                col=1,
            )
            fig_xrp.add_hline(y=30, line_dash="dash", line_color="#22c55e", line_width=1.0, row=2, col=1)

            if is_4h and xrp["div_4h"]["points"] is not None:
                dt1, px1, r1, dt2, px2, r2 = xrp["div_4h"]["points"]
                div_col = "#22c55e" if xrp["div_4h"]["type"] == "bullish" else "#ef4444"
                fig_xrp.add_trace(
                    go.Scatter(
                        x=[dt1, dt2],
                        y=[r1, r2],
                        mode="lines+markers",
                        name="4H RSI-Divergenz",
                        line=dict(color=div_col, width=2.4),
                        marker=dict(size=8, color=div_col),
                    ),
                    row=2,
                    col=1,
                )

            # Row 3: Volumen mit 20er-Durchschnittslinie (Fakeout-Filter!)
            if "Volume" in df_xplot.columns:
                vol_s = df_xplot["Volume"].fillna(0)
                vol_ma = vol_s.rolling(20).mean()
                bar_cols = [
                    "rgba(34, 197, 94, 0.72)" if c >= o else "rgba(239, 68, 68, 0.72)"
                    for o, c in zip(df_xplot["Open"], df_xplot["Close"])
                ]
                fig_xrp.add_trace(
                    go.Bar(x=df_xplot.index, y=vol_s, name="Volumen", marker_color=bar_cols),
                    row=3,
                    col=1,
                )
                fig_xrp.add_trace(
                    go.Scatter(x=df_xplot.index, y=vol_ma, name="Ø Volumen (20)", line=dict(color="#facc15", width=1.4)),
                    row=3,
                    col=1,
                )

            x_last_px = float(df_xplot["Close"].iloc[-1])
            x_ymin = float(df_xplot["Low"].min())
            x_ymax = float(df_xplot["High"].max())
            x_ysp = max(x_ymax - x_ymin, x_ymax * 0.05)
            apply_chart_layout(
                fig_xrp,
                height=720,
                right_pad_ratio=0.12,
                price_tag=f"{fmt_de(x_last_px, 4)} {sym}",
                price_tag_y=x_last_px,
                xaxis_rangeslider_visible=False,
                hovermode="x unified",
            )
            fig_xrp.update_yaxes(title_text=f"Kurs ({sym})", range=[x_ymin - x_ysp * 0.08, x_ymax + x_ysp * 0.08], row=1, col=1)
            fig_xrp.update_yaxes(title_text="RSI (14)", range=[10, 90], row=2, col=1)
            fig_xrp.update_yaxes(title_text="Volumen", row=3, col=1)
            st.plotly_chart(fig_xrp, width="stretch", config=PLOTLY_CONFIG)

            # Die 2 entscheidenden Szenarien nebeneinander (immer USD + EUR!)
            st.markdown("#### 🧭 Die 2 entscheidenden XRP-Szenarien (USD-Orderbuch & EUR-Gegenwert)")
            sc_l, sc_r = st.columns(2)

            if show_video_marks:
                up_trigger = _fmt_dual(1.00, 2)
                up_t1 = _fmt_dual(1.25, 2)
                up_t2 = _fmt_dual(1.47, 2)
                dn_trigger = _fmt_dual(0.89, 2)
                dn_s1 = _fmt_dual(0.87, 2)
                dn_s2 = _fmt_dual(0.85, 2)
                zone_txt = f"0,90 – 1,00 $ ({fmt_de(0.90 * fx_xrp, 2)} – {fmt_de(1.00 * fx_xrp, 2)} €)"
            else:
                up_trigger = _fmt_dual(lv["breakout_usd"], 3)
                up_t1 = _fmt_dual(lv["target1_usd"], 3)
                up_t2 = _fmt_dual(lv["target2_usd"], 3)
                dn_trigger = _fmt_dual(lv["breakdown_usd"], 3)
                dn_s1 = _fmt_dual(lv["risk1_usd"], 3)
                dn_s2 = _fmt_dual(lv["risk2_usd"], 3)
                zone_txt = f"{fmt_de(lv['demand_low_usd'], 3)} – {fmt_de(lv['breakout_usd'], 3)} $"

            with sc_l:
                st.markdown(
                    f"""
                    <div class="level-card" style="border-left-color:#22c55e;">
                        <div style="font-size:1.04rem; font-weight:700; color:#4ade80; margin-bottom:8px;">
                            🟢 Bullisches Ausbruchs-Szenario (Nach oben)
                        </div>
                        <div style="color:#cbd5e1; font-size:0.90rem; line-height:1.6;">
                            • <strong>Ausbruchs-Trigger:</strong> Sauberer 4H- &amp; Tagesschluss über <strong>{up_trigger}</strong><br>
                            • <strong>Kursziel 1 (Widerstand):</strong> <strong>{up_t1}</strong><br>
                            • <strong>Kursziel 2 (Oberer Kanal):</strong> <strong>{up_t2}</strong><br>
                            • <strong>Bestätigung:</strong> Steigendes Kassamarkt-Volumen (&gt; 1,3× Ø) + erfolgreicher Rücktest der Ausbruchslinie von oben.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with sc_r:
                st.markdown(
                    f"""
                    <div class="level-card" style="border-left-color:#ef4444;">
                        <div style="font-size:1.04rem; font-weight:700; color:#f87171; margin-bottom:8px;">
                            🔴 Bärisches Risiko-Szenario (Nach unten)
                        </div>
                        <div style="color:#cbd5e1; font-size:0.90rem; line-height:1.6;">
                            • <strong>Kritische Bruchmarke:</strong> Tagesschluss unter <strong>{dn_trigger}</strong><br>
                            • <strong>Nächste Test-Marke (Docht-Tief):</strong> <strong>{dn_s1}</strong><br>
                            • <strong>Unteres Kanal-Risikoziel:</strong> <strong>{dn_s2}</strong><br>
                            • <strong>Bedeutung:</strong> Ein Bruch der Nachfragezone (<strong>{zone_txt}</strong>) macht die Bodenbildung vorerst ungültig – Stop-Loss-Welle droht.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # 3-Punkte-Checkliste gegen Falschausbrüche + USD-vs-EUR-Hinweis
            st.markdown("#### 🛡️ 3-Punkte-Schutz vor Bullen- & Bärenfallen (Live-Status)")
            chk1, chk2, chk3 = st.columns(3)
            with chk1:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">1️⃣ Kerzenschluss statt Docht</div>
                        <span class="{xrp['close_crit_badge']}">{xrp['close_crit_status']}</span>
                        <div class="fred-card-sub">
                            Kurze Spitzen über/unter einer Marke sind oft Fallen. Erst der volle 4H- oder Tagesschluss zählt.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with chk2:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">2️⃣ Echtes Handelsvolumen</div>
                        <span class="{xrp['vol_badge']}">{xrp['vol_status']}</span>
                        <div class="fred-card-sub">
                            Ein echter Ausbruch braucht spürbar höhere Umsätze (&gt; 1,3× 20T-Schnitt). Dünnes Volumen = Warnsignal!
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with chk3:
                st.markdown(
                    f"""
                    <div class="crypto-signal-card">
                        <div class="fred-card-title">3️⃣ Rücktest der Marke</div>
                        <span class="{xrp['retest_badge']}">{xrp['retest_status']}</span>
                        <div class="fred-card-sub">{xrp['retest_note']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(
                f"""
                <div class="crypto-explain-box">
                    <strong>💱 Wichtiger Praxis-Tipp (USD-Chart vs. Euro-Depot):</strong><br>
                    Die weltweiten institutionellen Orderbücher und automatischen Stop-Orders für XRP liegen fast ausschließlich am
                    <strong>US-Dollar-Handelspaar (XRP/USD)</strong> – z. B. an runden Mauern wie <strong>1,00 $</strong> oder <strong>0,90 $</strong>.
                    In einer reinen Euro-App wirken diese Wendepunkte oft wie „krumme“ Beträge und verschieben sich täglich mit dem EUR/USD-Kurs.
                    Deshalb zeigt dieser Tab standardmäßig den <strong>USD-Chart für präzise Chartmarken</strong> und rechnet dir jede Marke gleichzeitig live in <strong>EUR (€)</strong> um.
                    Aktueller übergeordneter Kanal-Status: <strong>{xrp['chan_status']}</strong> – {xrp['chan_note']}
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==============================================================================
# VIEW 5B: ⏳ BTC 4-JAHRES-ZYKLUS & PROGNOSE (EIGENER MENÜPUNKT)
# ==============================================================================
elif selected_view == "⏳ BTC 4-Jahres-Zyklus":
    st.title("⏳ Bitcoin 4-Jahres-Zyklus & Prognose")

    bc_h1, bc_h2 = st.columns([3.6, 1.0])
    with bc_h1:
        st.caption(
            "Erkennt automatisch den aktuellen Halving-Zyklus (wechselt ab 2028 selbstständig in Zyklus 5), "
            "berechnet den Fortschritt über die Live-Blockhöhe (mempool.space), vergleicht frühere Zyklen "
            "und liefert Szenario-Prognosen sowie einen dynamischen Tranchen-/DCA-Rechner in EUR."
        )
    with bc_h2:
        if st.button("🔄 Zyklus neu laden", width="stretch"):
            fetch_btc_cycle_history.clear()
            fetch_btc_block_height.clear()
            fetch_crypto_macro_bundle.clear()
            fetch_crypto_fear_and_greed.clear()
            get_fx_rates_to_eur.clear()
            st.rerun()

    with st.spinner("Lade vollständige Bitcoin-Zyklus-Historie, Live-Blockhöhe & Makro-Abgleich..."):
        df_btc_full = fetch_btc_cycle_history()
        usd_to_eur_btc = get_fx_rates_to_eur().get("USD", 0.925)
        try:
            btc_macro_bundle = fetch_crypto_macro_bundle()
            try:
                df_fg_btc = fetch_crypto_fear_and_greed(limit=60)
                cur_fg_btc = int(df_fg_btc["VALUE"].iloc[-1]) if not df_fg_btc.empty else None
            except Exception:
                cur_fg_btc = None
            btc_macro_ampel = evaluate_crypto_macro_ampel(btc_macro_bundle, fg_value=cur_fg_btc)
        except Exception:
            cur_fg_btc = None
            btc_macro_ampel = None

    if df_btc_full.empty:
        st.warning("Bitcoin-Kursdaten konnten aktuell nicht geladen werden.")
    else:
        cyc = analyze_btc_4y_cycle(
            df_btc=df_btc_full,
            usd_to_eur=usd_to_eur_btc,
            macro_ampel=btc_macro_ampel,
            fg_value=cur_fg_btc,
        )

        bk1, bk2, bk3, bk4, bk5 = st.columns(5)
        bk1.metric(
            "Bitcoin Kurs (EUR)",
            f"{fmt_de(cyc['close_eur'], 0)} €",
            f"{fmt_de(cyc['close_usd'], 0)} $ ({fmt_signed_de(cyc['chg_24h'], 2, ' %')})",
        )
        bk2.metric(
            "Aktueller Zyklus",
            f"Zyklus {cyc['cycle_num']}",
            f"{cyc['last_halving_date'].strftime('%Y')}–{cyc['next_halving_date'].strftime('%Y')} · Phase {cyc['phase_num']}/4",
        )
        bk3.metric(
            "Drawdown vom Zyklus-ATH",
            f"{fmt_de(cyc['drawdown_pct'], 1)} %",
            f"ATH: {fmt_de(cyc['cycle_ath_usd'], 0)} $ ({cyc['cycle_ath_date'].strftime('%d.%m.%y')})",
            delta_color="inverse",
        )
        bk4.metric(
            f"Bis {cyc['next_cycle_num']}. Halving",
            f"~{cyc['days_to_next_halving']} Tage",
            f"ca. {cyc['next_halving_date'].strftime('%d.%m.%Y')}",
        )
        bk5.metric(
            "Trend (50 / 200 SMA)",
            "Golden Cross 🟢" if cyc["is_golden_cross"] else "Death Cross 🔴",
            f"RSI(14): {fmt_de(cyc['rsi14'], 1)} · {fmt_signed_de(cyc['dist_sma200_pct'], 1, ' %')} z. GD200",
        )

        blocks_txt = (
            f" · Verbleibende Blöcke: {cyc['blocks_remaining']:,}".replace(",", ".")
            if cyc["blocks_remaining"] is not None
            else ""
        )
        st.markdown(
            f"""
            <div class="index-fazit-card" style="margin-top:8px;">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                    <span style="font-size:1.05rem; font-weight:700; color:#ffffff;">
                        Zyklus {cyc['cycle_num']} · {cyc['phase_name']}
                    </span>
                    <span class="{cyc['phase_badge']}">
                        Tag {cyc['days_since_halving']} von ~{cyc['total_cycle_days']} ({fmt_de(cyc['cycle_progress'] * 100.0, 1)} %)
                    </span>
                </div>
                <div style="font-size:0.89rem; color:#cbd5e1; line-height:1.5;">
                    {cyc['phase_short']}<br>
                    <span style="color:#93a1bc; font-size:0.82rem;">
                        Letztes Halving: <strong>{cyc['last_halving_date'].strftime('%d.%m.%Y')}</strong> ({cyc['cur_reward']} BTC/Block) &nbsp;|&nbsp;
                        Nächstes Halving: <strong>ca. {cyc['next_halving_date'].strftime('%d.%m.%Y')}</strong> ({cyc['next_reward']} BTC/Block) &nbsp;|&nbsp;
                        Basis: {cyc['halving_source']}{blocks_txt}
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(
            cyc["cycle_progress"],
            text=(
                f"Fortschritt in Zyklus {cyc['cycle_num']}: {fmt_de(cyc['cycle_progress'] * 100.0, 1)} % "
                f"({cyc['days_since_halving']} Tage seit Halving · noch ~{cyc['days_to_next_halving']} Tage bis Zyklus {cyc['next_cycle_num']})"
            ),
        )

        st.markdown(
            f"""
            <div class="judgment-box">
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
                    <span style="font-size:1.06rem; font-weight:700; color:#ffffff;">Automatische Live-Einschätzung</span>
                    <span class="{cyc['eval_badge']}">{cyc['eval_title']}</span>
                </div>
                <div style="color:#cbd5e1; font-size:0.92rem; line-height:1.58;">
                    {cyc['eval_text']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### 📈 Bitcoin Zyklus-Chart: GD 50 / GD 200 & Akkumulationszone")
        bc_c1, bc_c2 = st.columns([1.6, 1.4])
        with bc_c1:
            btc_ccy_mode = st.radio(
                "Chart-Währung",
                ["USD ($) – Klassische Zyklusmarken", "EUR (€) – Depot-Ansicht"],
                horizontal=True,
                index=0,
                key="btc_cycle_ccy",
            )
        with bc_c2:
            btc_tf_mode = st.radio(
                "Zeitraum",
                ["Aktueller Zyklus (ab 2023)", "Letzte 5 Jahre", "Gesamte Historie (Log)"],
                horizontal=True,
                index=0,
                key="btc_cycle_tf",
            )

        use_btc_eur = btc_ccy_mode.startswith("EUR")
        btc_mult = usd_to_eur_btc if use_btc_eur else 1.0
        btc_sym = "€" if use_btc_eur else "$"

        df_bplot = cyc["df"].copy()
        if btc_tf_mode.startswith("Aktueller"):
            df_bplot = df_bplot[df_bplot.index >= pd.Timestamp("2023-01-01")].copy()
        elif btc_tf_mode.startswith("Letzte 5"):
            df_bplot = df_bplot.tail(1825).copy()

        for p_col in ["Close", "SMA50", "SMA200"]:
            if p_col in df_bplot.columns:
                df_bplot[p_col] = df_bplot[p_col] * btc_mult

        ath_disp = cyc["cycle_ath_usd"] * btc_mult
        acc_top = ath_disp * 0.40
        acc_bottom = ath_disp * 0.25

        fig_btc_c = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.74, 0.26],
        )
        fig_btc_c.add_hrect(
            y0=acc_bottom,
            y1=acc_top,
            fillcolor="rgba(34, 197, 94, 0.14)",
            line_width=0,
            annotation_text=f" Akkumulationszone (−60 % bis −75 %: {fmt_de(acc_bottom, 0)}–{fmt_de(acc_top, 0)} {btc_sym})",
            annotation_position="top left",
            annotation_font=dict(color="#4ade80", size=11),
            row=1,
            col=1,
        )
        fig_btc_c.add_trace(
            go.Scatter(
                x=df_bplot.index,
                y=df_bplot["Close"],
                mode="lines",
                name=f"Bitcoin ({btc_sym})",
                line=dict(color="#f59e0b", width=2.6),
            ),
            row=1,
            col=1,
        )
        fig_btc_c.add_trace(
            go.Scatter(
                x=df_bplot.index,
                y=df_bplot["SMA50"],
                mode="lines",
                name="GD 50",
                line=dict(color="#38bdf8", width=1.4, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig_btc_c.add_trace(
            go.Scatter(
                x=df_bplot.index,
                y=df_bplot["SMA200"],
                mode="lines",
                name="GD 200",
                line=dict(color="#a855f7", width=1.8),
            ),
            row=1,
            col=1,
        )
        fig_btc_c.add_hline(
            y=ath_disp,
            line_dash="dash",
            line_color="#eab308",
            line_width=1.3,
            annotation_text=f" Zyklus-ATH: {fmt_de(ath_disp, 0)} {btc_sym} ({cyc['cycle_ath_date'].strftime('%d.%m.%Y')})",
            annotation_position="top left",
            annotation_font=dict(color="#facc15", size=11),
            annotation_bgcolor="rgba(15, 23, 42, 0.85)",
            row=1,
            col=1,
        )

        if not df_bplot.empty:
            min_x, max_x = df_bplot.index.min(), df_bplot.index.max()
            for h_item in BTC_HALVING_SCHEDULE:
                h_ts = pd.Timestamp(h_item["date"])
                if min_x <= h_ts <= max_x:
                    fig_btc_c.add_vline(
                        x=h_ts,
                        line_dash="dot",
                        line_color="rgba(56, 189, 248, 0.65)",
                        line_width=1.4,
                    )
                    fig_btc_c.add_annotation(
                        x=h_ts,
                        y=1.0,
                        yref="paper",
                        text=f"Halving {h_item['cycle']}",
                        showarrow=False,
                        font=dict(color="#38bdf8", size=10),
                        bgcolor="rgba(15, 23, 42, 0.85)",
                    )

        fig_btc_c.add_trace(
            go.Scatter(
                x=df_bplot.index,
                y=df_bplot["RSI14"],
                mode="lines",
                name="RSI (14)",
                line=dict(color="#38bdf8", width=1.6),
            ),
            row=2,
            col=1,
        )
        fig_btc_c.add_hline(y=70, line_dash="dash", line_color="#ef4444", line_width=1.0, row=2, col=1)
        fig_btc_c.add_hline(y=30, line_dash="dash", line_color="#22c55e", line_width=1.0, row=2, col=1)

        btc_last_disp = float(df_bplot["Close"].iloc[-1])
        apply_chart_layout(
            fig_btc_c,
            height=590,
            right_pad_ratio=0.11,
            price_tag=f"{fmt_de(btc_last_disp, 0)} {btc_sym}",
            price_tag_color="#f59e0b",
            price_tag_y=btc_last_disp,
            hovermode="x unified",
        )
        fig_btc_c.update_yaxes(
            title_text=f"Bitcoin ({btc_sym})",
            type="log" if btc_tf_mode.endswith("(Log)") else "linear",
            row=1,
            col=1,
        )
        fig_btc_c.update_yaxes(title_text="RSI (14)", range=[10, 90], row=2, col=1)
        st.plotly_chart(fig_btc_c, width="stretch", config=PLOTLY_CONFIG)

        st.markdown("---")
        st.markdown("#### 🔁 Historischer 4-Jahres-Zyklus-Vergleich (Normiert ab Halving = Tag 0)")
        st.caption(
            "Zeigt die Kursentwicklung als Faktor ab dem jeweiligen Halving-Tag (Tag 0 = 1,0×, logarithmische Skala). "
            "So siehst du direkt, ob der aktuelle Zyklus dem historischen Rhythmus voraus, im Takt oder hinterher ist."
        )

        if cyc["cycle_curves"]:
            fig_cmp = go.Figure()
            curve_colors = {
                "Zyklus 2 (2016–2020)": ("#94a3b8", 1.7, "dot"),
                "Zyklus 3 (2020–2024)": ("#38bdf8", 2.0, "dash"),
            }
            for lbl_c, c_df in cyc["cycle_curves"].items():
                col_c, wid_c, dash_c = curve_colors.get(lbl_c, ("#f59e0b", 3.0, "solid"))
                fig_cmp.add_trace(
                    go.Scatter(
                        x=c_df["DAY"],
                        y=c_df["MULT"],
                        mode="lines",
                        name=lbl_c,
                        line=dict(color=col_c, width=wid_c, dash=dash_c),
                        hovertemplate=f"<b>{lbl_c}</b><br>Tag %{{x}} nach Halving<br>Faktor: %{{y:.2f}}×<extra></extra>",
                    )
                )

            fig_cmp.add_vrect(
                x0=500, x1=560,
                fillcolor="rgba(34, 197, 94, 0.10)",
                line_width=0,
                annotation_text="Hist. ATH-Fenster (~Tag 525–550)",
                annotation_position="top left",
                annotation_font=dict(color="#4ade80", size=10),
            )
            fig_cmp.add_vrect(
                x0=890, x1=980,
                fillcolor="rgba(239, 68, 68, 0.10)",
                line_width=0,
                annotation_text="Hist. Tief-Fenster (~Tag 900–960)",
                annotation_position="bottom left",
                annotation_font=dict(color="#f87171", size=10),
            )
            fig_cmp.add_vline(
                x=cyc["days_since_halving"],
                line_dash="solid",
                line_color="#f59e0b",
                line_width=1.4,
                annotation_text=f" Heute (Tag {cyc['days_since_halving']})",
                annotation_position="top right",
                annotation_font=dict(color="#fbbf24", size=11),
            )

            apply_chart_layout(
                fig_cmp,
                height=430,
                margin=dict(l=24, r=76, t=34, b=40),
                xaxis=dict(title="Tage nach dem jeweiligen Halving (0 bis ~1.460 Tage)", range=[-25, 1560]),
                yaxis=dict(title="Kurs-Faktor seit Halving (Log-Skala)", type="log", side="right"),
                hovermode="x unified",
            )
            st.plotly_chart(fig_cmp, width="stretch", config=PLOTLY_CONFIG)

        st.markdown("---")
        st.markdown(f"#### 🗺️ Dynamischer Fahrplan: Rest von Zyklus {cyc['cycle_num']} → Zyklus {cyc['next_cycle_num']}")
        st.dataframe(cyc["roadmap_df"], width="stretch", hide_index=True)

        st.markdown(f"#### 🎯 Prognose & Szenarien für Zyklus {cyc['next_cycle_num']} (Modellrechnung)")
        st.caption(
            "Kursziel-Spannen basieren auf dem Prinzip abnehmender Zyklus-Renditen (Diminishing Returns: "
            "Faktor von ATH zu ATH sank historisch von ~17,5× auf ~3,4× und zuletzt ~1,86×). "
            "Zeitfenster rechnen ab dem vorläufigen Zyklus-Tief bzw. dem nächsten Halving."
        )
        st.dataframe(cyc["scenarios_df"], width="stretch", hide_index=True)

        st.markdown("---")
        col_tr, col_chk = st.columns([1.65, 1.0])

        with col_tr:
            st.markdown("#### 💶 Dynamischer Einstiegs-, Tranchen- & Sparplan-Rechner (EUR)")
            in_c1, in_c2 = st.columns(2)
            budget_eur = in_c1.number_input(
                "Geplantes Gesamtbudget (€)",
                min_value=100,
                max_value=1_000_000,
                value=2000,
                step=100,
                key="btc_cycle_budget_eur",
            )
            dca_months = in_c2.slider(
                "Alternative: Sparplan-Laufzeit (Monate)",
                min_value=6,
                max_value=24,
                value=14,
                key="btc_cycle_dca_months",
            )

            st.info(
                f"💡 **Sparplan-Option (DCA):** **{fmt_de(budget_eur / dca_months, 2)} € / Monat** "
                f"über **{dca_months} Monate** (bis ca. zum nächsten Halving). "
                f"Für die Rückkehr zum Zyklus-ATH ({fmt_de(cyc['cycle_ath_usd'], 0)} $) wäre ab heute "
                f"ein Anstieg von **+{fmt_de(cyc['needed_gain_pct'], 0)} %** nötig."
            )

            tranche_defs = [
                {"Tranche": "Tranche 1 (Ersteinstieg)", "Anteil": 0.25, "Trigger_DD": -60.0, "Ziel_USD": cyc["cycle_ath_usd"] * 0.40},
                {"Tranche": "Tranche 2 (Tief-Retest)", "Anteil": 0.30, "Trigger_DD": -67.0, "Ziel_USD": cyc["cycle_ath_usd"] * 0.33},
                {"Tranche": "Tranche 3 (Kapitulation)", "Anteil": 0.25, "Trigger_DD": -73.0, "Ziel_USD": cyc["cycle_ath_usd"] * 0.27},
                {"Tranche": "Tranche 4 (Trendbestätigung)", "Anteil": 0.20, "Trigger_DD": None, "Ziel_USD": cyc["sma200"]},
            ]

            t_rows = []
            for tr in tranche_defs:
                betrag = budget_eur * tr["Anteil"]
                z_usd = tr["Ziel_USD"]
                z_eur = z_usd * usd_to_eur_btc
                if tr["Trigger_DD"] is not None:
                    aktiv = cyc["close_usd"] <= z_usd
                    st_txt = "🟢 Kaufzone aktiv" if aktiv else "⏳ Warten"
                    bed_txt = f"Drawdown ≤ {tr['Trigger_DD']:.0f} %"
                else:
                    aktiv = cyc["above_sma200"] and cyc["is_golden_cross"]
                    st_txt = "🟢 Trend bestätigt" if aktiv else "⏳ Warten (GD200 + GC)"
                    bed_txt = "Kurs > GD 200 & Golden Cross"

                t_rows.append(
                    {
                        "Tranche": tr["Tranche"],
                        "Anteil": f"{int(tr['Anteil'] * 100)} %",
                        "Betrag (€)": f"{fmt_de(betrag, 2)} €",
                        "Bedingung": bed_txt,
                        "Zielkurs (USD)": f"{fmt_de(z_usd, 0)} $",
                        "Zielkurs (EUR)": f"{fmt_de(z_eur, 0)} €",
                        "Live-Status": st_txt,
                    }
                )
            st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

        with col_chk:
            st.markdown("#### ✅ 6-Punkte Zyklus-Checkliste")
            score_pct = (cyc["check_score"] / len(cyc["checks"])) * 100.0
            chk_badge = "badge-green" if cyc["check_score"] >= 4 else ("badge-yellow" if cyc["check_score"] >= 2 else "badge-red")
            chk_items_html = "".join(
                f"<div style='margin-bottom:6px; font-size:0.88rem; color:#e2e8f0;'>{'✅' if is_ok else '⬜'} {html.escape(lbl_chk)}</div>"
                for lbl_chk, is_ok in cyc["checks"]
            )
            st.markdown(
                f"""
                <div class="crypto-signal-card" style="min-height:auto; padding:14px 16px;">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; margin-bottom:12px;">
                        <span style="font-weight:700; color:#ffffff;">Zyklus- &amp; Einstiegs-Score</span>
                        <span class="{chk_badge}">{cyc['check_score']} / {len(cyc['checks'])} Punkte ({fmt_de(score_pct, 0)} %)</span>
                    </div>
                    {chk_items_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                """
                <div class="crypto-explain-box" style="margin-top:10px;">
                    <strong>📌 Steuer- &amp; Risikohinweis (DE):</strong><br>
                    • Echte Bitcoins sind nach <strong>&gt; 1 Jahr Haltedauer</strong> privat steuerfrei (§ 23 EStG).<br>
                    • Der 4-Jahres-Zyklus ist eine <strong>historische Modellrechnung</strong> (bisher erst 3 volle Zyklen),
                    keine Garantie – Makro-Schocks, Zinsen &amp; ETF-Ströme können den Takt dehnen oder verschieben.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📚 Historischer Vergleich: Frühere Bitcoin-Bärenmärkte & Erholungszeiten", expanded=False):
            st.dataframe(cyc["bear_history_df"], width="stretch", hide_index=True)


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
            height=550,
            right_pad_ratio=0.11,
            price_tag=f"{fmt_de(last_close)} €",
            price_tag_color="#60a5fa",
            price_tag_y=last_close,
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
