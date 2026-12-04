from __future__ import annotations

from datetime import datetime, timezone, timedelta, time as clock_time
from zoneinfo import ZoneInfo
import time
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="Forex Scanner Pro",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD",
    "NZD/USD", "EUR/GBP", "EUR/JPY", "GBP/JPY", "AUD/JPY", "EUR/CHF",
    "GBP/CHF", "CAD/JPY", "CHF/JPY", "AUD/CAD", "EUR/CAD", "GBP/CAD",
    "NZD/JPY", "AUD/NZD", "EUR/AUD", "GBP/AUD", "NZD/CAD", "CAD/CHF",
    "AUD/CHF", "NZD/CHF", "EUR/NZD", "GBP/NZD",
]

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 12% 0%, #142b49 0, #08111f 45%);}
[data-testid="stHeader"] {background: rgba(8,17,31,.78);}
.block-container {padding-top:1.3rem; max-width:1550px;}
.hero {padding:1.25rem 1.4rem;border:1px solid #294866;border-radius:18px;
background:linear-gradient(115deg,#132944,#101c30);margin-bottom:1rem;}
.hero h1 {margin:0;color:#f3f7ff;font-size:2.1rem;}
.hero p {margin:.35rem 0 0;color:#b4c7df;}
.note {padding:.8rem 1rem;border-radius:12px;background:#1b2b42;
border:1px solid #355374;color:#dce9f8;margin-bottom:.8rem;}
.metric {background:#111f33;border:1px solid #2b4564;border-radius:14px;padding:1rem;}
.good {color:#70edb0;font-weight:800;}
.bad {color:#ff8994;font-weight:800;}
.smallmuted {color:#a9bbd2;font-size:.86rem;}
</style>
""", unsafe_allow_html=True)

st.warning("Research tool only: no indicator set guarantees profitable signals. Keep execution in OANDA practice until the complete scanner passes out-of-sample testing.")

st.markdown("""
<div class="hero">
  <h1>💱 FOREX SCANNER PRO</h1>
  <p>Multi-timeframe filters · OANDA quotes · projection conflict veto · conservative risk controls · research only</p>
</div>
""", unsafe_allow_html=True)

def _streamlit_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default) or "").strip()
    except Exception:
        return default


def oanda_token_value():
    typed = str(st.session_state.get("oanda_token", "") or "").strip()
    # Secrets configured by the hosting platform take precedence over the local DB.
    return typed or _streamlit_secret("OANDA_ACCESS_TOKEN") or get_saved_api_setting("OANDA_ACCESS_TOKEN")


def narwhal_api_key_value():
    typed = str(st.session_state.get("narwhal_api_key", "") or "").strip()
    return typed or _streamlit_secret("NARWHAL_API_KEY") or get_saved_api_setting("NARWHAL_API_KEY")


def oanda_environment_value():
    try:
        saved = st.secrets.get("OANDA_ENVIRONMENT", "practice")
    except Exception:
        saved = "practice"
    selected = st.session_state.get("oanda_environment", saved)
    return "live" if str(selected).lower() == "live" else "practice"


def oanda_base_url(environment: str) -> str:
    return "https://api-fxtrade.oanda.com" if environment == "live" else "https://api-fxpractice.oanda.com"


@st.cache_data(ttl=3600, show_spinner=False)
def get_oanda_account_id(token: str, environment: str) -> str:
    response = requests.get(
        f"{oanda_base_url(environment)}/v3/accounts",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=20,
    )
    if not response.ok:
        try:
            detail = response.json().get("errorMessage", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"OANDA account lookup failed ({response.status_code}): {detail}")
    accounts = response.json().get("accounts", [])
    if not accounts:
        raise RuntimeError("No OANDA v20 account was returned for this token.")
    return str(accounts[0]["id"])


def pip_size(pair: str, instrument_spec: dict | None = None) -> float:
    """Return the broker-defined pip size when OANDA instrument metadata is available.

    XAU/USD is deliberately not treated as a four-decimal FX pair. Its pip
    location is account/instrument-specific and is loaded from OANDA below.
    The 0.01 fallback is only for offline display; live Gold calculations use
    the instrument metadata returned by OANDA.
    """
    if instrument_spec and instrument_spec.get("pipLocation") is not None:
        return 10.0 ** int(instrument_spec["pipLocation"])
    if pair == "XAU/USD":
        return 0.01
    return 0.01 if pair.endswith("JPY") else 0.0001

def fmt_price(pair: str, value: float, instrument_spec: dict | None = None) -> str:
    if instrument_spec and instrument_spec.get("displayPrecision") is not None:
        return f"{value:.{int(instrument_spec['displayPrecision'])}f}"
    if pair == "XAU/USD":
        return f"{value:.3f}"
    return f"{value:.3f}" if pair.endswith("JPY") else f"{value:.5f}"

@st.cache_data(ttl=3600, show_spinner=False)
def get_oanda_instrument_spec(pair: str, token: str, environment: str) -> dict:
    """Read account-specific pip/precision/trade-unit metadata from OANDA."""
    account_id = get_oanda_account_id(token, environment)
    instrument = pair.replace("/", "_")
    response = requests.get(
        f"{oanda_base_url(environment)}/v3/accounts/{account_id}/instruments",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        params={"instruments": instrument},
        timeout=20,
    )
    if not response.ok:
        try:
            detail = response.json().get("errorMessage", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"OANDA instrument metadata failed ({response.status_code}): {detail}")
    instruments = response.json().get("instruments", [])
    if not instruments:
        raise RuntimeError(f"{instrument} is not tradable on this OANDA account.")
    return instruments[0]

@st.cache_data(ttl=10, show_spinner=False)
def fetch_current_quote(pair: str, token: str, environment: str) -> dict:
    """Fetch the current OANDA bid/ask quote for a tradeable instrument."""
    account_id = get_oanda_account_id(token, environment)
    instrument = pair.replace("/", "_")
    response = requests.get(
        f"{oanda_base_url(environment)}/v3/accounts/{account_id}/pricing",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        params={"instruments": instrument},
        timeout=20,
    )
    if not response.ok:
        try:
            detail = response.json().get("errorMessage", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"OANDA live quote failed ({response.status_code}): {detail}")
    prices = response.json().get("prices", [])
    if not prices:
        raise RuntimeError(f"OANDA returned no live quote for {instrument}.")
    item = prices[0]
    bids = item.get("bids") or []
    asks = item.get("asks") or []
    bid_raw = bids[0].get("price") if bids else item.get("closeoutBid")
    ask_raw = asks[0].get("price") if asks else item.get("closeoutAsk")
    if bid_raw is None or ask_raw is None:
        raise RuntimeError(f"OANDA returned an incomplete bid/ask quote for {instrument}.")
    bid, ask = float(bid_raw), float(ask_raw)
    if not np.isfinite(bid) or not np.isfinite(ask) or ask < bid:
        raise RuntimeError(f"OANDA returned an invalid bid/ask quote for {instrument}.")
    return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2, "time": item.get("time"), "status": item.get("status", "") }

@st.cache_data(ttl=60, show_spinner=False)
def fetch_candles(pair: str, interval: str, token: str, environment: str, outputsize: int = 300):
    """Fetch completed OANDA candles; indicator calculations remain provider-independent."""
    account_id = get_oanda_account_id(token, environment)
    instrument = pair.replace("/", "_")
    granularity = {"15min": "M15", "1hour": "H1", "4hour": "H4", "1day": "D"}.get(interval)
    if granularity is None:
        raise ValueError(f"Unsupported OANDA candle interval: {interval}")
    url = f"{oanda_base_url(environment)}/v3/accounts/{account_id}/instruments/{instrument}/candles"
    response = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        params={"granularity": granularity, "count": min(int(outputsize), 5000), "price": "M"},
        timeout=25,
    )
    if not response.ok:
        try:
            detail = response.json().get("errorMessage", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"OANDA candle request failed ({response.status_code}): {detail}")
    candles = response.json().get("candles", [])
    rows = []
    for candle in candles:
        # Ignore the still-forming candle so indicators use closed bars only.
        if not candle.get("complete"):
            continue
        mid = candle.get("mid", {})
        rows.append({
            "datetime": candle.get("time"),
            "open": mid.get("o"),
            "high": mid.get("h"),
            "low": mid.get("l"),
            "close": mid.get("c"),
        })
    if not rows:
        raise RuntimeError(f"OANDA returned no completed candles for {instrument} ({granularity}). Check that the instrument is available on this account.")
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"], keep="last")
    if df.empty:
        raise RuntimeError(f"OANDA returned no valid OHLC rows for {instrument} ({granularity}).")
    invalid = (
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    if invalid.any():
        raise RuntimeError(f"OANDA returned {int(invalid.sum())} structurally invalid OHLC candle(s) for {instrument}.")
    result = df.set_index("datetime")
    if not result.index.is_monotonic_increasing or result.index.has_duplicates:
        raise RuntimeError(f"Candle timestamps are not strictly ordered for {instrument}.")
    return result



# ----------------------------- Saved trade journal -----------------------------
# Set TRADES_DB_PATH to a persistent mounted volume on hosted deployments.
DB_PATH = Path(os.environ.get("TRADES_DB_PATH", str(Path(__file__).with_name("forex_trades.db"))))

def _db_connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn

def init_trade_db():
    with _db_connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pair TEXT NOT NULL, direction TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'WATCHING',
            planned_entry REAL NOT NULL, actual_entry REAL, stop REAL, target REAL,
            units REAL NOT NULL DEFAULT 0, pip_size REAL NOT NULL, entry_zone_pips REAL NOT NULL DEFAULT 10,
            source TEXT NOT NULL DEFAULT 'Manual', notes TEXT DEFAULT '',
            created_at TEXT NOT NULL, opened_at TEXT, closed_at TEXT, exit_price REAL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS app_settings (
            setting_name TEXT PRIMARY KEY,
            setting_value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )""")
        conn.commit()
        # Restrict local database permissions where the operating system supports it.
        try:
            os.chmod(DB_PATH, 0o600)
        except OSError:
            pass


def get_saved_api_setting(name: str) -> str:
    try:
        init_trade_db()
        with _db_connect() as conn:
            row = conn.execute(
                "SELECT setting_value FROM app_settings WHERE setting_name=?", (name,)
            ).fetchone()
            return str(row["setting_value"]) if row else ""
    except Exception:
        return ""


def save_api_setting(name: str, value: str) -> None:
    init_trade_db()
    with _db_connect() as conn:
        conn.execute(
            "INSERT INTO app_settings(setting_name, setting_value, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(setting_name) DO UPDATE SET setting_value=excluded.setting_value, "
            "updated_at=excluded.updated_at",
            (name, value, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()


def delete_api_setting(name: str) -> None:
    init_trade_db()
    with _db_connect() as conn:
        conn.execute("DELETE FROM app_settings WHERE setting_name=?", (name,))
        conn.commit()

def save_trade(pair, direction, entry, stop, target, pip, zone_pips, source, notes=''):
    init_trade_db()
    with _db_connect() as conn:
        cur = conn.execute("""INSERT INTO trades
            (pair,direction,status,planned_entry,stop,target,units,pip_size,entry_zone_pips,source,notes,created_at)
            VALUES (?,?, 'WATCHING', ?,?,?,0,?,?,?,?,?)""",
            (pair, direction, float(entry), float(stop) if stop is not None and np.isfinite(stop) else None,
             float(target) if target is not None and np.isfinite(target) else None, float(pip),
             max(float(zone_pips), 0.1), str(source), str(notes), datetime.now(timezone.utc).isoformat()))
        conn.commit()
        return int(cur.lastrowid)

def get_trades():
    init_trade_db()
    with _db_connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY id DESC").fetchall()]

def update_trade(trade_id, **fields):
    allowed = {"status", "actual_entry", "units", "opened_at", "closed_at", "exit_price", "notes", "stop", "target"}
    clean = {k:v for k,v in fields.items() if k in allowed}
    if not clean:
        return
    sql = ", ".join(f"{k}=?" for k in clean)
    with _db_connect() as conn:
        conn.execute(f"UPDATE trades SET {sql} WHERE id=?", [*clean.values(), int(trade_id)])
        conn.commit()

def delete_trade(trade_id):
    with _db_connect() as conn:
        conn.execute("DELETE FROM trades WHERE id=?", (int(trade_id),))
        conn.commit()

def get_entry_proximity(direction, live_price, planned_entry, pip, zone_pips):
    """Distance-to-entry meter; percentage is proximity, never win probability."""
    distance = abs(float(live_price) - float(planned_entry)) / max(float(pip), 1e-12)
    zone = max(float(zone_pips), 0.1)
    pct = float(np.clip(100.0 * (1.0 - distance / zone), 0, 100))
    crossed = (direction == "BUY" and live_price > planned_entry) or (direction == "SELL" and live_price < planned_entry)
    if distance <= 0.2:
        label = "At planned entry"
    elif crossed:
        label = "Entry level passed — review; do not chase"
    elif pct >= 75:
        label = "Almost at entry"
    elif pct >= 35:
        label = "Approaching entry"
    else:
        label = "Waiting for price"
    return label, pct, distance

def quote_for_trade(pair, direction, quote):
    # The executable close side is used for open-trade mark-to-market estimates.
    return float(quote["bid"] if direction == "BUY" else quote["ask"])

def save_scanner_pick(item, source):
    pair = item["Pair"]
    pip = pip_size(pair)
    zone = max(2.0, float(item.get("Typical_move_pips", 10.0)) * 0.5)
    return save_trade(pair, item["Signal"], item["Entry"], item["Stop"], item["Target_1"], pip, zone, source, item.get("Setup", ""))

def indicators(raw: pd.DataFrame) -> pd.DataFrame:
    """Calculate closed-candle indicators. Scores are rule confluence, not win odds."""
    d = raw.copy()
    required = {"open", "high", "low", "close"}
    missing = required.difference(d.columns)
    if missing:
        raise ValueError(f"Candle data is missing required columns: {', '.join(sorted(missing))}")
    for col in required:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna(subset=["open", "high", "low", "close"]).copy()
    d = d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)]

    d["EMA20"] = d.close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = d.close.ewm(span=50, adjust=False).mean()
    d["EMA200"] = d.close.ewm(span=200, adjust=False).mean()

    delta = d.close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)
    d.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    d.loc[(avg_loss == 0) & (avg_gain == 0), "RSI"] = 50

    ema12 = d.close.ewm(span=12, adjust=False).mean()
    ema26 = d.close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIGNAL"] = d.MACD.ewm(span=9, adjust=False).mean()
    d["MACD_HIST"] = d.MACD - d.MACD_SIGNAL

    prev_close = d.close.shift(1)
    tr = pd.concat([
        d.high - d.low,
        (d.high - prev_close).abs(),
        (d.low - prev_close).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    # Wilder-style directional movement / ADX, used as a trend-strength filter.
    up_move = d.high.diff()
    down_move = -d.low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_smoothed = plus_dm.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    minus_smoothed = minus_dm.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d["PLUS_DI"] = 100.0 * plus_smoothed / d.ATR.replace(0, np.nan)
    d["MINUS_DI"] = 100.0 * minus_smoothed / d.ATR.replace(0, np.nan)
    di_sum = (d.PLUS_DI + d.MINUS_DI).replace(0, np.nan)
    dx = 100.0 * (d.PLUS_DI - d.MINUS_DI).abs() / di_sum
    d["ADX"] = dx.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

    d["PRIOR20_HIGH"] = d.high.shift(1).rolling(20, min_periods=20).max()
    d["PRIOR20_LOW"] = d.low.shift(1).rolling(20, min_periods=20).min()
    return d.replace([np.inf, -np.inf], np.nan).dropna()


def analyze(pair: str, raw: pd.DataFrame, timeframe: str):
    """Strict single-timeframe candidate detector; higher-timeframe and live quote gates run in scan_pairs."""
    if raw is None or len(raw) < 230:
        return None
    d = indicators(raw)
    if len(d) < 3:
        return None
    row, prev = d.iloc[-1], d.iloc[-2]
    price = float(row.close)
    atr = float(row.ATR)
    rsi = float(row.RSI)
    if not np.isfinite([price, atr, rsi, row.ADX]).all() or price <= 0 or atr <= 0:
        return None

    ema50_slope = float(row.EMA50 - d.EMA50.iloc[-6])
    uptrend = price > row.EMA50 > row.EMA200 and row.EMA20 > row.EMA50 and ema50_slope > 0
    downtrend = price < row.EMA50 < row.EMA200 and row.EMA20 < row.EMA50 and ema50_slope < 0
    adx_ok = float(row.ADX) >= 18.0
    bull_directional = float(row.PLUS_DI) > float(row.MINUS_DI)
    bear_directional = float(row.MINUS_DI) > float(row.PLUS_DI)
    bull_hist = float(row.MACD_HIST) > 0 and float(row.MACD_HIST) > float(prev.MACD_HIST)
    bear_hist = float(row.MACD_HIST) < 0 and float(row.MACD_HIST) < float(prev.MACD_HIST)
    bullish_candle = float(row.close) > float(row.open) and float(row.close) > float(prev.close)
    bearish_candle = float(row.close) < float(row.open) and float(row.close) < float(prev.close)

    # ATR-scaled EMA pullback band avoids fixed percentage thresholds across pairs.
    near_ema = abs(price - float(row.EMA20)) <= 0.40 * atr
    breakout_long = price > float(row.PRIOR20_HIGH) and bullish_candle
    breakout_short = price < float(row.PRIOR20_LOW) and bearish_candle
    pullback_long = near_ema and bullish_candle and price > float(row.EMA50)
    pullback_short = near_ema and bearish_candle and price < float(row.EMA50)

    long_setup = (
        uptrend and adx_ok and bull_directional and bull_hist
        and 48 <= rsi <= 68 and (pullback_long or breakout_long)
    )
    short_setup = (
        downtrend and adx_ok and bear_directional and bear_hist
        and 32 <= rsi <= 52 and (pullback_short or breakout_short)
    )

    # Each score component has a defined maximum; it is never a win probability.
    score_buy = (30 if uptrend else 0) + (20 if adx_ok and bull_directional else 0)
    score_buy += (15 if 48 <= rsi <= 68 else 0) + (15 if bull_hist else 0)
    score_buy += (20 if pullback_long or breakout_long else 0)
    score_sell = (30 if downtrend else 0) + (20 if adx_ok and bear_directional else 0)
    score_sell += (15 if 32 <= rsi <= 52 else 0) + (15 if bear_hist else 0)
    score_sell += (20 if pullback_short or breakout_short else 0)

    direction = "BUY" if long_setup and not short_setup else "SELL" if short_setup and not long_setup else "WAIT"
    score = int(score_buy if direction == "BUY" else score_sell if direction == "SELL" else max(score_buy, score_sell))
    if direction == "BUY":
        entry_context = "20-bar upside breakout" if breakout_long else "Bullish EMA20 pullback confirmation"
        setup = "Trend, ADX/DI, RSI, MACD and bullish candle agree"
    elif direction == "SELL":
        entry_context = "20-bar downside breakdown" if breakout_short else "Bearish EMA20 pullback confirmation"
        setup = "Trend, ADX/DI, RSI, MACD and bearish candle agree"
    else:
        entry_context = "No confirmed entry trigger"
        setup = "Waiting: trend, momentum, volatility or candle confirmation is incomplete"

    grade = "A" if direction != "WAIT" and score >= 85 else ("B" if direction != "WAIT" and score >= 75 else "WAIT")
    stop_dist = 1.5 * atr
    if direction == "BUY":
        entry, stop = price, price - stop_dist
        target1, target2 = price + 2 * stop_dist, price + 3 * stop_dist
    elif direction == "SELL":
        entry, stop = price, price + stop_dist
        target1, target2 = price - 2 * stop_dist, price - 3 * stop_dist
    else:
        entry = stop = target1 = target2 = np.nan

    ps = pip_size(pair)
    trend_bias = "BULLISH" if uptrend else "BEARISH" if downtrend else "NEUTRAL"
    momentum_bias = "BULLISH" if bull_hist and bull_directional else "BEARISH" if bear_hist and bear_directional else "NEUTRAL"
    return {
        "Pair": pair, "Signal": direction, "Raw_signal": direction, "Grade": grade, "Score": score,
        "Setup": setup, "Price": price, "Pressure": rsi, "RSI": rsi,
        "Trend_bias": trend_bias, "Momentum_bias": momentum_bias, "Entry_context": entry_context,
        "EMA20": float(row.EMA20), "EMA50": float(row.EMA50), "EMA200": float(row.EMA200),
        "ADX": float(row.ADX), "PLUS_DI": float(row.PLUS_DI), "MINUS_DI": float(row.MINUS_DI),
        "ATR": atr, "Typical_move_pips": atr / ps,
        "Entry": entry, "Stop": stop, "Target_1": target1, "Target_2": target2,
        "Risk_pips": stop_dist / ps, "Time": d.index[-1], "Timeframe": timeframe,
        "Gate_status": "BASE_RULES_PASS" if direction != "WAIT" else "WAIT",
        "Blocked_reason": "", "HTF_bias": "Not checked", "Spread_pips": np.nan,
        "Quote_time": None, "Projection_direction": "Not checked", "Projection_hit_rate": np.nan,
        "Projection_samples": 0,
        "Chart": d[["close", "EMA20", "EMA50", "EMA200"]].tail(120),
        "Raw": raw.tail(500).copy(),
    }


def _strict_trend_direction(data: pd.DataFrame) -> str:
    """Higher-timeframe filter; requires trend stack, positive slope, ADX and directional DI."""
    if data is None or len(data) < 230:
        return "NEUTRAL"
    d = indicators(data)
    if len(d) < 8:
        return "NEUTRAL"
    r = d.iloc[-1]
    slope = float(r.EMA50 - d.EMA50.iloc[-6])
    if (r.close > r.EMA50 > r.EMA200 and r.EMA20 > r.EMA50 and slope > 0
            and r.ADX >= 18 and r.PLUS_DI > r.MINUS_DI):
        return "BUY"
    if (r.close < r.EMA50 < r.EMA200 and r.EMA20 < r.EMA50 and slope < 0
            and r.ADX >= 18 and r.MINUS_DI > r.PLUS_DI):
        return "SELL"
    return "NEUTRAL"

def _trend_direction(data: pd.DataFrame) -> str:
    """Conservative EMA-stack and slope filter for a higher timeframe."""
    d = indicators(data)
    if len(d) < 8:
        return "NEUTRAL"
    r = d.iloc[-1]
    slope = float(r.EMA50 - d.EMA50.iloc[-6])
    if r.close > r.EMA50 > r.EMA200 and r.EMA20 > r.EMA50 and slope > 0:
        return "BUY"
    if r.close < r.EMA50 < r.EMA200 and r.EMA20 < r.EMA50 and slope < 0:
        return "SELL"
    return "NEUTRAL"

def analyze_gold(m15_raw: pd.DataFrame, h1_raw: pd.DataFrame, h4_raw: pd.DataFrame, gold_pip: float, price_increment: float = 0.001) -> dict:
    """Gold-only multi-timeframe pullback model. Scores are rule confluence, not win odds."""
    for label, frame in [("M15", m15_raw), ("H1", h1_raw), ("H4", h4_raw)]:
        if frame is None or len(frame) < 220:
            raise ValueError(f"Gold {label} data needs at least 220 completed candles; received {0 if frame is None else len(frame)}.")
    m15 = indicators(m15_raw)
    if len(m15) < 25:
        raise ValueError("Not enough clean 15-minute Gold history after indicator calculation.")

    h1_trend = _trend_direction(h1_raw)
    h4_trend = _trend_direction(h4_raw)
    row = m15.iloc[-1]
    prev = m15.iloc[-2]
    price = float(row.close)
    atr = float(row.ATR)
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("Gold ATR could not be calculated.")

    direction = h4_trend if h4_trend == h1_trend and h4_trend in ("BUY", "SELL") else "WAIT"
    side_ok = direction in ("BUY", "SELL")
    rsi = float(row.RSI)
    macd_up = float(row.MACD - row.MACD_SIGNAL) > float(prev.MACD - prev.MACD_SIGNAL) and row.MACD > row.MACD_SIGNAL
    macd_down = float(row.MACD - row.MACD_SIGNAL) < float(prev.MACD - prev.MACD_SIGNAL) and row.MACD < row.MACD_SIGNAL
    ema_distance_atr = (price - float(row.EMA20)) / atr
    pullback_buy = -0.15 <= ema_distance_atr <= 0.55
    pullback_sell = -0.55 <= ema_distance_atr <= 0.15

    candle_range = float(row.high - row.low)
    body = abs(float(row.close - row.open))
    lower_wick = min(float(row.open), float(row.close)) - float(row.low)
    upper_wick = float(row.high) - max(float(row.open), float(row.close))
    bullish_rejection = row.close > row.open and lower_wick >= max(body * 0.5, atr * 0.05)
    bearish_rejection = row.close < row.open and upper_wick >= max(body * 0.5, atr * 0.05)

    # Exclude unusually dead conditions and single-candle shock moves.
    atr_history = m15.ATR.tail(100)
    atr_floor = float(atr_history.quantile(0.10))
    atr_ceiling = float(atr_history.quantile(0.95))
    volatility_ok = atr_floor <= atr <= atr_ceiling and candle_range <= 2.5 * atr

    score = 0
    notes = []
    if h4_trend == h1_trend and h4_trend != "NEUTRAL":
        score += 35; notes.append("H4 and H1 trend agree")
    else:
        notes.append("H4 and H1 trend do not agree")
    if direction == "BUY":
        if 48 <= rsi <= 66: score += 15; notes.append("M15 RSI supports buying pressure")
        if macd_up: score += 15; notes.append("M15 MACD momentum is improving upward")
        if pullback_buy: score += 15; notes.append("Price is near the M15 EMA20 pullback area")
        if bullish_rejection: score += 15; notes.append("M15 candle shows bullish rejection")
    elif direction == "SELL":
        if 34 <= rsi <= 52: score += 15; notes.append("M15 RSI supports selling pressure")
        if macd_down: score += 15; notes.append("M15 MACD momentum is improving downward")
        if pullback_sell: score += 15; notes.append("Price is near the M15 EMA20 pullback area")
        if bearish_rejection: score += 15; notes.append("M15 candle shows bearish rejection")
    if volatility_ok: score += 5; notes.append("Recent Gold volatility is within the model's normal range")
    else: notes.append("Volatility filter blocked this setup")

    # Entry is a stop-entry trigger beyond the completed signal candle, not the last close.
    tick = max(float(price_increment), 1e-8)  # derived from OANDA displayPrecision
    if direction == "BUY":
        entry = float(row.high) + tick
        structure = float(m15.low.tail(10).min())
        stop = structure - 0.15 * atr
        valid_risk = stop < entry
        reason_checks = (48 <= rsi <= 66) and macd_up and pullback_buy and bullish_rejection
    elif direction == "SELL":
        entry = float(row.low) - tick
        structure = float(m15.high.tail(10).max())
        stop = structure + 0.15 * atr
        valid_risk = stop > entry
        reason_checks = (34 <= rsi <= 52) and macd_down and pullback_sell and bearish_rejection
    else:
        entry = stop = np.nan
        valid_risk = False
        reason_checks = False

    signal = direction if side_ok and reason_checks and volatility_ok and valid_risk and score >= 85 else "WAIT"
    if signal == "BUY":
        risk_dist = entry - stop
        target1, target2 = entry + 2 * risk_dist, entry + 3 * risk_dist
    elif signal == "SELL":
        risk_dist = stop - entry
        target1, target2 = entry - 2 * risk_dist, entry - 3 * risk_dist
    else:
        risk_dist = np.nan
        target1 = target2 = np.nan

    prior_high = float(m15.high.shift(1).tail(20).max())
    prior_low = float(m15.low.shift(1).tail(20).min())
    return {
        "Signal": signal, "Score": int(score), "H1 trend": h1_trend, "H4 trend": h4_trend,
        "Price": price, "RSI": rsi, "ATR": atr, "ATR_pips": atr / gold_pip,
        "Entry": entry, "Stop": stop, "Target_1": target1, "Target_2": target2,
        "Risk_pips": risk_dist / gold_pip if np.isfinite(risk_dist) else np.nan,
        "Resistance": prior_high, "Support": prior_low,
        "Candle_time": m15.index[-1], "Notes": notes, "Chart": m15_raw.tail(120).copy(),
        "EMA20": float(row.EMA20), "Volatility_ok": bool(volatility_ok),
    }

def gold_entry_proximity(signal: str, live_price: float, trigger: float, atr: float, gold_pip: float) -> tuple[str, float, float]:
    """Distance-based proximity meter; percentage is not probability of profit."""
    if signal not in ("BUY", "SELL") or not np.isfinite(trigger) or atr <= 0:
        return "No active entry", 0.0, np.nan
    if signal == "BUY":
        distance = trigger - live_price
        if distance <= 0: return "Trigger passed — recheck; do not chase", 100.0, distance / gold_pip
    else:
        distance = live_price - trigger
        if distance <= 0: return "Trigger passed — recheck; do not chase", 100.0, distance / gold_pip
    proximity = max(0.0, min(99.0, (1.0 - distance / (2.0 * atr)) * 100.0))
    label = "Almost at entry" if proximity >= 75 else "Approaching entry" if proximity >= 35 else "Waiting for price"
    return label, proximity, distance / gold_pip

def projection_model(raw: pd.DataFrame, horizon: int = 12):
    """Create an ATR-scaled scenario projection and a rolling-origin directional backtest.

    This is a transparent statistical model, not an AI guarantee or a probability of profit.
    It uses only completed OHLC candles supplied by OANDA.
    """
    if raw is None or len(raw) < 220:
        raise ValueError("At least 220 completed candles are required for the projection and validation.")
    d = indicators(raw)
    if len(d) < 30:
        raise ValueError("Not enough clean indicator history to build a projection.")

    last = d.iloc[-1]
    price = float(last.close)
    atr = float(last.ATR)
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("ATR is unavailable for this instrument/timeframe.")

    # Blend short-term price drift with the EMA trend, then cap it to avoid
    # extrapolating an unusually large candle indefinitely.
    recent = d.close.pct_change().dropna().tail(8)
    recent_drift = float(recent.mean() * price) if len(recent) else 0.0
    ema_drift = float((last.EMA20 - last.EMA50) / 20.0)
    drift = 0.65 * recent_drift + 0.35 * ema_drift
    drift = float(np.clip(drift, -0.25 * atr, 0.25 * atr))

    steps = np.arange(1, horizon + 1, dtype=float)
    center = price + drift * steps
    # Uncertainty expands with the square root of time; this is a scenario band,
    # not a statistical confidence interval.
    spread = 0.60 * atr * np.sqrt(steps)
    upper = center + spread
    lower = center - spread

    # Validate the SAME blended-drift formula used above, at rolling historical
    # origins. The previous version tested a different 20-bar linear-slope rule,
    # so its displayed hit rate did not validate the plotted central projection.
    eval_horizon = min(max(1, int(horizon)), 12)
    start = max(30, len(d) - 150)
    predictions, actuals, abs_errors = [], [], []
    for idx in range(start, len(d) - eval_horizon, 2):
        hist = d.iloc[:idx + 1]
        origin = hist.iloc[-1]
        origin_price = float(origin.close)
        origin_atr = float(origin.ATR)
        if not np.isfinite(origin_atr) or origin_atr <= 0:
            continue
        origin_recent = hist.close.pct_change().dropna().tail(8)
        recent_component = float(origin_recent.mean() * origin_price) if len(origin_recent) else 0.0
        ema_component = float((origin.EMA20 - origin.EMA50) / 20.0)
        origin_drift = 0.65 * recent_component + 0.35 * ema_component
        origin_drift = float(np.clip(origin_drift, -0.25 * origin_atr, 0.25 * origin_atr))
        predicted_change = origin_drift * eval_horizon
        future_change = float(d.close.iloc[idx + eval_horizon] - origin_price)
        if abs(predicted_change) <= 1e-12 or abs(future_change) <= 1e-12:
            continue
        predictions.append(1 if predicted_change > 0 else -1)
        actuals.append(1 if future_change > 0 else -1)
        abs_errors.append(abs(future_change))

    hit_rate = (sum(p == a for p, a in zip(predictions, actuals)) / len(predictions) * 100.0) if predictions else None
    scenario_direction = "UP" if drift > 1e-12 else "DOWN" if drift < -1e-12 else "FLAT"
    return {
        "price": price, "atr": atr, "drift": drift, "center": center,
        "upper": upper, "lower": lower, "horizon": horizon,
        "direction": scenario_direction,
        "hit_rate": hit_rate, "samples": len(predictions),
        "eval_horizon": eval_horizon,
        "validation_method": "Same blended recent-drift + EMA-drift formula as the central projection",
        "mean_abs_move": float(np.mean(abs_errors)) if abs_errors else None,
        "history": d.tail(120),
    }



def _trend_series_completed(frame: pd.DataFrame, duration: pd.Timedelta) -> pd.DataFrame:
    """Higher-timeframe trend states timestamped only after each candle closes."""
    d = indicators(frame)
    if len(d) < 10:
        return pd.DataFrame(columns=["available_at", "trend"])
    slope = d.EMA50 - d.EMA50.shift(5)
    buy = (d.close > d.EMA50) & (d.EMA50 > d.EMA200) & (d.EMA20 > d.EMA50) & (slope > 0)
    sell = (d.close < d.EMA50) & (d.EMA50 < d.EMA200) & (d.EMA20 < d.EMA50) & (slope < 0)
    state = np.where(buy, "BUY", np.where(sell, "SELL", "NEUTRAL"))
    return pd.DataFrame({"available_at": d.index + duration, "trend": state}).sort_values("available_at")


def _cost_adjusted_trade(direction: str, entry: float, exit_price: float, risk_distance: float,
                         pip: float, spread_pips: float, slippage_per_side_pips: float,
                         commission_round_turn_pips: float) -> dict:
    sign = 1.0 if direction == "BUY" else -1.0
    gross_move = sign * (exit_price - entry)
    gross_pips = gross_move / pip
    total_cost_pips = max(0.0, spread_pips) + 2.0 * max(0.0, slippage_per_side_pips) + max(0.0, commission_round_turn_pips)
    net_pips = gross_pips - total_cost_pips
    risk_pips = max(risk_distance / pip, 1e-12)
    return {
        "gross_pips": gross_pips,
        "cost_pips": total_cost_pips,
        "net_pips": net_pips,
        "net_R": net_pips / risk_pips,
    }


def _summarize_backtest(trades: list[dict], risk_cash: float) -> dict:
    if not trades:
        return {"trades": 0, "win_rate": None, "profit_factor": None, "expectancy_R": None,
                "total_R": 0.0, "max_drawdown_R": 0.0, "estimated_pnl": 0.0,
                "avg_win_R": None, "avg_loss_R": None}
    net = np.array([float(t["net_R"]) for t in trades], dtype=float)
    wins = net[net > 0]
    losses = net[net < 0]
    gross_win = float(wins.sum())
    gross_loss = abs(float(losses.sum()))
    equity = np.cumsum(net)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    drawdowns = peaks - equity
    return {
        "trades": int(len(net)),
        "win_rate": float((net > 0).mean() * 100.0),
        "profit_factor": gross_win / gross_loss if gross_loss > 1e-12 else (float("inf") if gross_win > 0 else None),
        "expectancy_R": float(net.mean()),
        "total_R": float(net.sum()),
        "max_drawdown_R": float(drawdowns.max()) if len(drawdowns) else 0.0,
        "estimated_pnl": float(net.sum() * risk_cash),
        "avg_win_R": float(wins.mean()) if len(wins) else None,
        "avg_loss_R": float(losses.mean()) if len(losses) else None,
    }


def backtest_fx_rules(raw: pd.DataFrame, pair: str, pip: float, reward_risk: float = 2.0,
                      stop_atr: float = 1.5, max_hold_bars: int = 48,
                      spread_pips: float = 1.5, slippage_per_side_pips: float = 0.2,
                      commission_round_turn_pips: float = 0.0, risk_cash: float = 10.0) -> dict:
    """Simulate current FX scanner rules, with next-bar entries and pessimistic same-bar resolution."""
    if raw is None or len(raw) < 250:
        raise ValueError("At least 250 completed candles are required for a stable EMA200 backtest.")
    d = indicators(raw)
    if len(d) < 30:
        raise ValueError("Not enough usable candles after indicator calculation.")
    trades = []
    last_exit_idx = -1
    for i in range(len(d) - 1):
        if i <= last_exit_idx:
            continue
        r = d.iloc[i]
        price, atr, rsi = float(r.close), float(r.ATR), float(r.RSI)
        if not np.isfinite(atr) or atr <= 0:
            continue
        prev = d.iloc[i-1] if i > 0 else r
        slope = float(r.EMA50 - d.EMA50.iloc[max(0, i-5)])
        up = price > r.EMA50 > r.EMA200 and r.EMA20 > r.EMA50 and slope > 0
        down = price < r.EMA50 < r.EMA200 and r.EMA20 < r.EMA50 and slope < 0
        adx_ok = float(r.ADX) >= 18.0
        bull_di = float(r.PLUS_DI) > float(r.MINUS_DI)
        bear_di = float(r.MINUS_DI) > float(r.PLUS_DI)
        bull_hist = float(r.MACD_HIST) > 0 and float(r.MACD_HIST) > float(prev.MACD_HIST)
        bear_hist = float(r.MACD_HIST) < 0 and float(r.MACD_HIST) < float(prev.MACD_HIST)
        bull_candle = float(r.close) > float(r.open) and float(r.close) > float(prev.close)
        bear_candle = float(r.close) < float(r.open) and float(r.close) < float(prev.close)
        near_ema = abs(price - float(r.EMA20)) <= 0.40 * atr
        pullback_long = near_ema and bull_candle and price > float(r.EMA50)
        pullback_short = near_ema and bear_candle and price < float(r.EMA50)
        break_long = price > float(r.PRIOR20_HIGH) and bull_candle
        break_short = price < float(r.PRIOR20_LOW) and bear_candle
        long_signal = up and adx_ok and bull_di and bull_hist and 48 <= rsi <= 68 and (pullback_long or break_long)
        short_signal = down and adx_ok and bear_di and bear_hist and 32 <= rsi <= 52 and (pullback_short or break_short)
        if long_signal == short_signal:  # neither, or ambiguous: skip
            continue
        direction = "BUY" if long_signal else "SELL"
        entry_idx = i + 1
        entry_bar = d.iloc[entry_idx]
        entry = float(entry_bar.open)
        risk_distance = stop_atr * atr
        if not np.isfinite(entry) or risk_distance <= 0:
            continue
        stop = entry - risk_distance if direction == "BUY" else entry + risk_distance
        target = entry + reward_risk * risk_distance if direction == "BUY" else entry - reward_risk * risk_distance
        end_idx = min(len(d) - 1, entry_idx + max(1, int(max_hold_bars)) - 1)
        exit_price = None
        exit_reason = "TIME EXIT"
        exit_idx = end_idx
        for j in range(entry_idx, end_idx + 1):
            bar = d.iloc[j]
            hi, lo, op = float(bar.high), float(bar.low), float(bar.open)
            if direction == "BUY":
                stop_hit, target_hit = lo <= stop, hi >= target
                if stop_hit and target_hit:
                    exit_price, exit_reason = min(op, stop), "STOP (both touched; conservative)"
                elif stop_hit:
                    exit_price, exit_reason = min(op, stop), "STOP"
                elif target_hit:
                    exit_price, exit_reason = target, "TARGET"
            else:
                stop_hit, target_hit = hi >= stop, lo <= target
                if stop_hit and target_hit:
                    exit_price, exit_reason = max(op, stop), "STOP (both touched; conservative)"
                elif stop_hit:
                    exit_price, exit_reason = max(op, stop), "STOP"
                elif target_hit:
                    exit_price, exit_reason = target, "TARGET"
            if exit_price is not None:
                exit_idx = j
                break
        if exit_price is None:
            exit_price = float(d.iloc[end_idx].close)
        cost = _cost_adjusted_trade(direction, entry, float(exit_price), risk_distance, pip,
                                    spread_pips, slippage_per_side_pips, commission_round_turn_pips)
        trades.append({
            "signal_time": d.index[i], "entry_time": d.index[entry_idx], "exit_time": d.index[exit_idx],
            "pair": pair, "direction": direction, "entry": entry, "stop": stop, "target": target,
            "exit": float(exit_price), "exit_reason": exit_reason, "risk_pips": risk_distance / pip,
            **cost,
        })
        last_exit_idx = exit_idx
    return {"trades": trades, "summary": _summarize_backtest(trades, risk_cash), "strategy": "Current FX scanner rules"}


def backtest_gold_mtf(m15_raw: pd.DataFrame, h1_raw: pd.DataFrame, h4_raw: pd.DataFrame,
                      pip: float, price_increment: float, reward_risk: float = 2.0,
                      max_hold_bars: int = 64, max_entry_wait_bars: int = 8,
                      spread_pips: float = 20.0, slippage_per_side_pips: float = 2.0,
                      commission_round_turn_pips: float = 0.0, risk_cash: float = 10.0) -> dict:
    """Historical simulation of the Gold specialist: completed H1/H4 trend + M15 trigger."""
    if min(len(m15_raw), len(h1_raw), len(h4_raw)) < 250:
        raise ValueError("Gold backtest needs at least 250 completed candles on M15, H1 and H4.")
    m15 = indicators(m15_raw)
    h1_states = _trend_series_completed(h1_raw, pd.Timedelta(hours=1))
    h4_states = _trend_series_completed(h4_raw, pd.Timedelta(hours=4))
    if h1_states.empty or h4_states.empty:
        raise ValueError("Not enough higher-timeframe history to calculate Gold trend filters.")
    m15_work = m15.copy()
    m15_work["available_at"] = m15_work.index + pd.Timedelta(minutes=15)
    m15_work = pd.merge_asof(m15_work.sort_values("available_at"), h1_states.rename(columns={"trend":"h1_trend"}),
                             on="available_at", direction="backward")
    m15_work = pd.merge_asof(m15_work.sort_values("available_at"), h4_states.rename(columns={"trend":"h4_trend"}),
                             on="available_at", direction="backward")
    m15_work = m15_work.set_index(m15.index)
    trades = []
    last_exit_idx = -1
    for i in range(0, len(m15_work) - 2):
        if i <= last_exit_idx:
            continue
        r = m15_work.iloc[i]
        h1_trend = r.get("h1_trend")
        h4_trend = r.get("h4_trend")
        if pd.isna(h1_trend) or pd.isna(h4_trend) or h1_trend != h4_trend or h1_trend not in ("BUY", "SELL"):
            continue
        direction = str(h1_trend)
        atr, price, rsi = float(r.ATR), float(r.close), float(r.RSI)
        if not np.isfinite(atr) or atr <= 0:
            continue
        ema_dist = (price - float(r.EMA20)) / atr
        pullback_buy = -0.15 <= ema_dist <= 0.55
        pullback_sell = -0.55 <= ema_dist <= 0.15
        macd_up = r.MACD > r.MACD_SIGNAL
        macd_down = r.MACD < r.MACD_SIGNAL
        if i < 1:
            continue
        prev = m15_work.iloc[i-1]
        macd_up = macd_up and float(r.MACD-r.MACD_SIGNAL) > float(prev.MACD-prev.MACD_SIGNAL)
        macd_down = macd_down and float(r.MACD-r.MACD_SIGNAL) < float(prev.MACD-prev.MACD_SIGNAL)
        body = abs(float(r.close-r.open))
        lower_wick = min(float(r.open), float(r.close)) - float(r.low)
        upper_wick = float(r.high) - max(float(r.open), float(r.close))
        bullish_rejection = r.close > r.open and lower_wick >= max(body*0.5, atr*0.05)
        bearish_rejection = r.close < r.open and upper_wick >= max(body*0.5, atr*0.05)
        atr_hist = m15_work.ATR.iloc[max(0, i-99):i+1]
        atr_ok = len(atr_hist) >= 30 and float(atr_hist.quantile(0.10)) <= atr <= float(atr_hist.quantile(0.95)) and (float(r.high)-float(r.low)) <= 2.5*atr
        if direction == "BUY":
            checks = 48 <= rsi <= 66 and macd_up and pullback_buy and bullish_rejection
            trigger = float(r.high) + max(float(price_increment), 1e-8)
            stop = float(m15_work.low.iloc[max(0, i-9):i+1].min()) - 0.15*atr
            valid = stop < trigger
        else:
            checks = 34 <= rsi <= 52 and macd_down and pullback_sell and bearish_rejection
            trigger = float(r.low) - max(float(price_increment), 1e-8)
            stop = float(m15_work.high.iloc[max(0, i-9):i+1].max()) + 0.15*atr
            valid = stop > trigger
        if not (checks and atr_ok and valid):
            continue
        risk_distance = abs(trigger-stop)
        if risk_distance <= 0:
            continue
        # Wait for the stop-entry trigger. If price gaps through it, use the worse open.
        trigger_idx = None
        entry = None
        wait_end = min(len(m15_work)-1, i + max(1, int(max_entry_wait_bars)))
        for j in range(i+1, wait_end+1):
            bar = m15_work.iloc[j]
            if direction == "BUY" and float(bar.high) >= trigger:
                trigger_idx = j
                entry = max(trigger, float(bar.open))
                break
            if direction == "SELL" and float(bar.low) <= trigger:
                trigger_idx = j
                entry = min(trigger, float(bar.open))
                break
        if trigger_idx is None or entry is None:
            continue
        # Keep the structural stop distance fixed from the trigger; gap entries enlarge risk.
        actual_risk = entry-stop if direction == "BUY" else stop-entry
        if actual_risk <= 0:
            continue
        target = entry + reward_risk*actual_risk if direction == "BUY" else entry - reward_risk*actual_risk
        end_idx = min(len(m15_work)-1, trigger_idx + max(1, int(max_hold_bars))-1)
        exit_price = None
        exit_reason = "TIME EXIT"
        exit_idx = end_idx
        for j in range(trigger_idx, end_idx+1):
            bar = m15_work.iloc[j]
            hi, lo, op = float(bar.high), float(bar.low), float(bar.open)
            if direction == "BUY":
                stop_hit, target_hit = lo <= stop, hi >= target
                if stop_hit and target_hit:
                    exit_price, exit_reason = min(op, stop), "STOP (both touched; conservative)"
                elif stop_hit:
                    exit_price, exit_reason = min(op, stop), "STOP"
                elif target_hit:
                    exit_price, exit_reason = target, "TARGET"
            else:
                stop_hit, target_hit = hi >= stop, lo <= target
                if stop_hit and target_hit:
                    exit_price, exit_reason = max(op, stop), "STOP (both touched; conservative)"
                elif stop_hit:
                    exit_price, exit_reason = max(op, stop), "STOP"
                elif target_hit:
                    exit_price, exit_reason = target, "TARGET"
            if exit_price is not None:
                exit_idx = j
                break
        if exit_price is None:
            exit_price = float(m15_work.close.iloc[end_idx])
        cost = _cost_adjusted_trade(direction, float(entry), float(exit_price), float(actual_risk), pip,
                                    spread_pips, slippage_per_side_pips, commission_round_turn_pips)
        trades.append({
            "signal_time": m15_work.index[i], "entry_time": m15_work.index[trigger_idx], "exit_time": m15_work.index[exit_idx],
            "pair": "XAU/USD", "direction": direction, "entry": float(entry), "stop": float(stop), "target": float(target),
            "exit": float(exit_price), "exit_reason": exit_reason, "risk_pips": actual_risk/pip,
            **cost,
        })
        last_exit_idx = exit_idx
    return {"trades": trades, "summary": _summarize_backtest(trades, risk_cash), "strategy": "Gold MTF specialist rules"}


def split_backtest_results(result: dict, holdout_fraction: float = 0.30, risk_cash: float = 10.0) -> dict:
    """Chronological holdout: last portion is reported separately from earlier history."""
    trades = result.get("trades", [])
    if not trades:
        return {"all": result["summary"], "development": _summarize_backtest([], risk_cash), "holdout": _summarize_backtest([], risk_cash), "cutoff": None}
    times = sorted(pd.Timestamp(t["signal_time"]) for t in trades)
    cut_index = min(max(1, int(len(times) * (1.0 - holdout_fraction))), len(times)-1) if len(times) > 1 else 0
    cutoff = times[cut_index] if cut_index < len(times) else times[-1]
    dev = [t for t in trades if pd.Timestamp(t["signal_time"]) < cutoff]
    test = [t for t in trades if pd.Timestamp(t["signal_time"]) >= cutoff]
    return {"all": result["summary"], "development": _summarize_backtest(dev, risk_cash),
            "holdout": _summarize_backtest(test, risk_cash), "cutoff": cutoff}

def build_projection_chart(raw: pd.DataFrame, forecast: dict, pair: str, interval: str):
    hist = raw.tail(100).copy()
    ind = indicators(hist)
    last_time = hist.index[-1]
    step = {
        "15min": timedelta(minutes=15), "1hour": timedelta(hours=1),
        "4hour": timedelta(hours=4), "1day": timedelta(days=1),
    }.get(interval, timedelta(minutes=15))
    future_times = [last_time + step * i for i in range(1, forecast["horizon"] + 1)]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=hist.index, open=hist.open, high=hist.high, low=hist.low, close=hist.close,
        name="OANDA candles", increasing_line_color="#16a34a", decreasing_line_color="#ef4444"
    ))
    if len(ind):
        fig.add_trace(go.Scatter(x=ind.index, y=ind.EMA20, name="EMA 20", line=dict(color="#f59e0b", width=1.2)))
        fig.add_trace(go.Scatter(x=ind.index, y=ind.EMA50, name="EMA 50", line=dict(color="#8b5cf6", width=1.2)))
    last_time = hist.index[-1]
    start_x = [last_time] + future_times
    center_y = [forecast["price"]] + list(forecast["center"])
    upper_y = [forecast["price"]] + list(forecast["upper"])
    lower_y = [forecast["price"]] + list(forecast["lower"])
    fig.add_trace(go.Scatter(x=start_x, y=upper_y, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip", name="Upper scenario"))
    fig.add_trace(go.Scatter(x=start_x, y=lower_y, mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(59,130,246,0.13)", name="Scenario range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=start_x, y=center_y, mode="lines+markers", name="Central projection", line=dict(color="#38bdf8", width=3, dash="dash"), marker=dict(size=5)))
    fig.add_hline(y=forecast["price"], line_dash="dot", line_color="gray", annotation_text="Last completed close")
    fig.update_layout(
        title=f"{pair} · OANDA candlesticks + {forecast['horizon']}-candle projection",
        height=620, template="plotly_dark", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=15, r=15, t=75, b=15),
        yaxis_title="Price", hovermode="x unified"
    )
    return fig


def _block_candidate(item: dict, reason: str) -> None:
    """Convert a candidate to WAIT and remove actionable price levels."""
    if item.get("Raw_signal") not in ("BUY", "SELL"):
        item["Raw_signal"] = item.get("Signal", "WAIT")
    item["Signal"] = "WAIT"
    item["Gate_status"] = "BLOCKED"
    item["Blocked_reason"] = reason
    item["Entry"] = item["Stop"] = item["Target_1"] = item["Target_2"] = np.nan
    item["Risk_pips"] = np.nan


def _quote_age_seconds(quote: dict) -> float | None:
    stamp = quote.get("time")
    if not stamp:
        return None
    parsed = pd.to_datetime(stamp, utc=True, errors="coerce")
    if pd.isna(parsed):
        return None
    return (pd.Timestamp.now(tz="UTC") - parsed).total_seconds()


def scan_pairs(pairs, interval, token, environment, timeframe,
               confirmation_intervals: list[str], max_spread_pips: float = 4.0):
    """Scan closed candles, then apply higher-timeframe, live-quote and projection vetoes."""
    output, errors = [], []
    progress = st.progress(0, text="Connecting to market data…")
    status = st.empty()
    for i, pair in enumerate(pairs, 1):
        status.write(f"Fetching {pair} ({i}/{len(pairs)}) from OANDA…")
        item = None
        try:
            candles = fetch_candles(pair, interval, token, environment)
            item = analyze(pair, candles, timeframe)
            if item is None:
                errors.append(f"{pair}: insufficient valid completed candle history")
                progress.progress(i / len(pairs), text=f"Analysed {i}/{len(pairs)} pairs")
                continue

            if item["Signal"] in ("BUY", "SELL"):
                direction = item["Signal"]
                htf_states = {}
                for confirm_interval in confirmation_intervals:
                    confirm_candles = fetch_candles(pair, confirm_interval, token, environment, outputsize=400)
                    htf_states[confirm_interval] = _strict_trend_direction(confirm_candles)
                item["HTF_bias"] = " · ".join(f"{k}={v}" for k, v in htf_states.items())
                if not all(v == direction for v in htf_states.values()):
                    mismatches = ", ".join(f"{k}: {v}" for k, v in htf_states.items() if v != direction)
                    _block_candidate(item, f"Higher-timeframe confirmation failed ({mismatches}).")
                else:
                    # Use executable side of bid/ask, not the prior candle midpoint, for planned entry.
                    quote = fetch_current_quote(pair, token, environment)
                    spread_pips = (float(quote["ask"]) - float(quote["bid"])) / pip_size(pair)
                    item["Spread_pips"] = spread_pips
                    item["Quote_time"] = quote.get("time")
                    quote_age = _quote_age_seconds(quote)
                    status_value = str(quote.get("status", "")).lower()
                    if status_value and status_value != "tradeable":
                        _block_candidate(item, f"OANDA instrument status is {status_value}; market is not tradeable.")
                    elif quote_age is None or quote_age > 180 or quote_age < -60:
                        _block_candidate(item, "Live OANDA quote is missing a valid timestamp, older than 3 minutes, or has an unexpected future timestamp.")
                    elif spread_pips > float(max_spread_pips):
                        _block_candidate(item, f"Spread is too wide ({spread_pips:.1f} pips > {max_spread_pips:.1f}-pip limit).")
                    else:
                        entry = float(quote["ask"] if direction == "BUY" else quote["bid"])
                        item["Price"] = float(quote["mid"])
                        stop_dist = 1.5 * float(item["ATR"])
                        item["Entry"] = entry
                        item["Stop"] = entry - stop_dist if direction == "BUY" else entry + stop_dist
                        item["Target_1"] = entry + 2 * stop_dist if direction == "BUY" else entry - 2 * stop_dist
                        item["Target_2"] = entry + 3 * stop_dist if direction == "BUY" else entry - 3 * stop_dist
                        item["Risk_pips"] = stop_dist / pip_size(pair)

                        # The projection is a veto only. Agreement is not proof of edge.
                        forecast = projection_model(item["Raw"], horizon=12)
                        item["Projection_direction"] = forecast["direction"]
                        item["Projection_hit_rate"] = forecast["hit_rate"] if forecast["hit_rate"] is not None else np.nan
                        item["Projection_samples"] = int(forecast["samples"])
                        expected = "UP" if direction == "BUY" else "DOWN"
                        if forecast["samples"] < 20 or forecast["hit_rate"] is None:
                            _block_candidate(item, "Projection check has too few historical validation samples; no trade signal released.")
                        elif forecast["direction"] != expected:
                            _block_candidate(item, f"Direction conflict: scanner={direction}, central projection={forecast['direction']}. Treat as WAIT.")
                        else:
                            item["Gate_status"] = "PASSED"
                            item["Blocked_reason"] = ""
            output.append(item)
        except Exception as exc:
            errors.append(f"{pair}: {exc}")
            if item is not None:
                _block_candidate(item, f"A required data/validation check failed: {exc}")
                output.append(item)
        progress.progress(i / len(pairs), text=f"Analysed {i}/{len(pairs)} pairs")
    progress.empty()
    status.empty()
    output.sort(key=lambda x: (x["Signal"] != "WAIT", x["Score"]), reverse=True)
    return output, errors

with st.sidebar:
    st.header("Scanner controls")
    st.caption("Market data provider: OANDA v20")
    st.selectbox("OANDA environment", ["practice", "live"], index=0,
                 format_func=lambda x: "Practice / demo" if x == "practice" else "Live account",
                 key="oanda_environment",
                 help="Choose the environment that matches your OANDA token. The scanner reads market data and does not place orders.")

    # Populate saved credentials once per session before creating the input widgets.
    if "oanda_token" not in st.session_state:
        st.session_state["oanda_token"] = (
            _streamlit_secret("OANDA_ACCESS_TOKEN") or get_saved_api_setting("OANDA_ACCESS_TOKEN")
        )
    if "narwhal_api_key" not in st.session_state:
        st.session_state["narwhal_api_key"] = (
            _streamlit_secret("NARWHAL_API_KEY") or get_saved_api_setting("NARWHAL_API_KEY")
        )

    with st.expander("🔐 API keys & connections", expanded=True):
        st.text_input(
            "OANDA API access token", type="password", key="oanda_token",
            help="Your OANDA personal access token. Use Streamlit Secrets for the most secure hosted setup."
        )
        st.text_input(
            "Narwhal API key", type="password", key="narwhal_api_key",
            help="Your Narwhal key for the economic-calendar/news provider. This field saves the key for later use."
        )
        if st.button("💾 Save API keys", key="save_api_credentials", width="stretch"):
            saved_count = 0
            oanda_to_save = str(st.session_state.get("oanda_token", "") or "").strip()
            narwhal_to_save = str(st.session_state.get("narwhal_api_key", "") or "").strip()
            try:
                if oanda_to_save:
                    save_api_setting("OANDA_ACCESS_TOKEN", oanda_to_save)
                    saved_count += 1
                if narwhal_to_save:
                    save_api_setting("NARWHAL_API_KEY", narwhal_to_save)
                    saved_count += 1
                if saved_count:
                    st.success(f"Saved {saved_count} API key(s) in the app's local settings database.")
                else:
                    st.warning("Enter at least one API key before saving.")
            except Exception as exc:
                st.error(f"Could not save API keys: {exc}")
        if st.button("Clear locally saved API keys", key="clear_api_credentials", width="stretch"):
            try:
                delete_api_setting("OANDA_ACCESS_TOKEN")
                delete_api_setting("NARWHAL_API_KEY")
                st.session_state["oanda_token"] = ""
                st.session_state["narwhal_api_key"] = ""
                st.success("Locally saved API keys cleared. Keys configured in Streamlit Secrets remain active.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not clear saved API keys: {exc}")
        st.caption("Local database storage is not encrypted. Do not commit forex_trades.db to GitHub. For a hosted app, use Streamlit Secrets or a persistent private volume.")

    token = oanda_token_value()
    narwhal_key = narwhal_api_key_value()
    environment = oanda_environment_value()
    if token:
        st.caption("OANDA token available · account ID will be detected automatically")
    else:
        st.caption("Add and save your OANDA API token to enable market-data scans")
    if narwhal_key:
        st.caption("Narwhal API key available")
    st.divider()
    capital = st.number_input("Account capital (USD)", min_value=50.0, max_value=1000000.0,
                              value=1000.0, step=50.0)
    st.caption("Risk controls are USD-denominated. If your OANDA account is in CAD, convert its equity and today's loss to USD before entering them here.")
    risk_pct = st.slider("Risk per trade (%)", min_value=0.25, max_value=1.0, value=0.5, step=0.25)
    risk_cash = capital * risk_pct / 100
    st.metric("Planned risk per trade", f"${risk_cash:.2f}")
    daily_loss_usd = st.number_input(
        "Today's realized loss (USD, enter manually)", min_value=0.0, max_value=100000.0,
        value=0.0, step=5.0, help="The scanner cannot infer all broker P/L from its saved ideas. Update this from your OANDA account."
    )
    daily_loss_limit_pct = 1.5
    daily_loss_limit_cash = capital * daily_loss_limit_pct / 100.0
    st.caption(f"Daily stop threshold: ${daily_loss_limit_cash:.2f} ({daily_loss_limit_pct:.1f}%). This is a self-reported guard, not an automatic broker lock.")
    max_spread_pips = st.number_input("Maximum allowed spread (pips)", min_value=0.5, max_value=20.0, value=4.0, step=0.5)
    daily_loss_limit_hit = daily_loss_usd >= daily_loss_limit_cash
    if daily_loss_limit_hit:
        st.error("Daily loss threshold reached. new recommendations are blocked while this entered loss remains at or above the threshold.")
    pair_count = st.selectbox("Scan universe", [6, 12, 28], index=0,
                              format_func=lambda x: f"{x} major pairs" if x == 6 else ("12 liquid pairs" if x == 12 else "28 major + cross pairs"))
    selected_pairs = PAIRS[:pair_count]
    st.caption("Each candidate may require primary candles, higher-timeframe candles, a live bid/ask quote and a projection check. Scanning 28 pairs can take noticeably longer than scanning 6.")
    st.divider()
    st.caption("OANDA market-data connection only. No orders are placed, modified or closed by this scanner. Daily loss input is self-reported.")

tab_intraday, tab_swing, tab_gold, tab_risk, tab_duration, tab_prediction, tab_tracker, tab_lab = st.tabs([
    "⚡ Intraday scanner", "📈 Swing scanner", "🥇 Gold specialist", "🧮 Position sizing", "⏳ Trade duration calculator", "🔮 Pro prediction engine", "📌 Saved trades", "🧪 Strategy Lab"
])

def show_scan(tab, label, interval, confirmation_intervals):
    with tab:
        interval_names = {"15min": "15-minute", "1hour": "1-hour", "4hour": "4-hour", "1day": "daily"}
        interval_label = interval_names.get(interval, interval)
        confirmation_label = " + ".join(interval_names.get(x, x) for x in confirmation_intervals)
        st.subheader(label)
        st.caption(
            f"Primary chart: {interval_label} completed candles · Higher-timeframe confirmation: {confirmation_label}. "
            "Signals are watchlist research only; this app does not place orders."
        )
        with st.expander("How signals are filtered"):
            st.markdown("""
            - **Primary setup:** EMA20/50/200 trend stack and slope, ADX/DI trend strength, RSI range, MACD histogram momentum, and a confirming candle at an EMA20 pullback or 20-bar breakout.
            - **Higher-timeframe gate:** every listed higher timeframe must agree with the primary BUY/SELL direction.
            - **Execution check:** the plan uses the current OANDA ask for BUY and bid for SELL, and blocks stale quotes or spreads above your limit.
            - **Projection veto:** a conflicting/flat/insufficiently validated central projection blocks the candidate. Projection agreement is not proof that a trade has an edge.
            - **Scores:** confluence points only, not the probability that a trade will win.
            """)
        if not token:
            st.warning("Add your OANDA API token under Scanner controls → API keys & connections, then select Save API keys.")
            return

        c1, c2 = st.columns([1, 3])
        with c1:
            go = st.button(f"Scan {label}", type="primary", key=f"scan_{interval}", width="stretch")
        with c2:
            st.caption("Manual scans only. Run a fresh scan immediately before considering any entry; the app is not monitoring continuously.")

        state_key = f"results_{interval}"
        errors_key = f"errors_{interval}"
        if go:
            fetch_candles.clear()
            fetch_current_quote.clear()
            with st.spinner("Checking completed candles, higher timeframes, live spreads and projection conflicts…"):
                results, errors = scan_pairs(
                    selected_pairs, interval, token, environment, label,
                    confirmation_intervals=confirmation_intervals,
                    max_spread_pips=float(max_spread_pips),
                )
            st.session_state[state_key] = results
            st.session_state[errors_key] = errors
            st.session_state[f"time_{interval}"] = datetime.now(timezone.utc).isoformat()

        results = st.session_state.get(state_key, [])
        errors = st.session_state.get(errors_key, [])
        if results:
            results_for_display = [dict(x) for x in results]
            scan_stamp = pd.to_datetime(st.session_state.get(f"time_{interval}"), utc=True, errors="coerce")
            now_utc = pd.Timestamp.now(tz="UTC")
            age_seconds = (now_utc - scan_stamp).total_seconds() if not pd.isna(scan_stamp) else float("inf")
            max_age_seconds = 300 if interval == "15min" else 1800
            snapshot_stale = age_seconds > max_age_seconds
            if snapshot_stale:
                for item in results_for_display:
                    if item.get("Signal") in ("BUY", "SELL"):
                        _block_candidate(item, f"Scan snapshot expired ({age_seconds/60:.1f} minutes old). Run a fresh scan.")
            if daily_loss_limit_hit:
                for item in results_for_display:
                    if item.get("Signal") in ("BUY", "SELL"):
                        _block_candidate(item, "Daily self-reported loss limit reached; new signals blocked.")

            actionable = [x for x in results_for_display if x["Signal"] in ("BUY", "SELL") and x.get("Gate_status") == "PASSED"]
            blocked_count = sum(x.get("Gate_status") == "BLOCKED" for x in results_for_display)
            buys = sum(x["Signal"] == "BUY" for x in actionable)
            sells = sum(x["Signal"] == "SELL" for x in actionable)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pairs analysed", len(results_for_display))
            m2.metric("BUY candidates passed", buys)
            m3.metric("SELL candidates passed", sells)
            m4.metric("Candidates blocked", blocked_count)
            stamp_text = scan_stamp.strftime("%Y-%m-%d %H:%M UTC") if not pd.isna(scan_stamp) else "Unknown"
            st.caption(f"Last scan: {stamp_text} · Snapshot age: {max(0, age_seconds)/60:.1f} minutes")

            if snapshot_stale:
                st.error("This scan is stale. All previously passing candidates have been changed to WAIT until you run a fresh scan.")
            elif daily_loss_limit_hit:
                st.error("Daily loss guard is active. Do not open new trades today.")
            elif not actionable:
                st.warning("No candidates passed every required filter. WAIT is a valid result; do not force a trade.")
            else:
                st.success(f"{len(actionable)} candidate(s) passed all configured filters. This is not a guarantee of profitability; review the risk and broker order ticket.")

            st.subheader("Top 3 candidates that passed all gates")
            top_picks = actionable[:3]
            if not top_picks:
                st.info("No BUY/SELL candidate currently passes the complete filter chain.")
            else:
                cards = st.columns(len(top_picks))
                for rank, (col, item) in enumerate(zip(cards, top_picks), start=1):
                    with col:
                        color = "good" if item["Signal"] == "BUY" else "bad"
                        st.markdown(f"**#{rank} {item['Pair']}** · <span class='{color}'>{item['Signal']}</span>", unsafe_allow_html=True)
                        st.markdown(f"**{item['Grade']} · {item['Score']}/100 confluence points**")
                        st.caption(item["Setup"])
                        st.write(f"Entry (current side quote): `{fmt_price(item['Pair'], item['Entry'])}`")
                        st.write(f"Stop: `{fmt_price(item['Pair'], item['Stop'])}`")
                        st.write(f"Target 1 (2R): `{fmt_price(item['Pair'], item['Target_1'])}`")
                        st.write(f"Target 2 (3R): `{fmt_price(item['Pair'], item['Target_2'])}`")
                        st.write(f"Risk distance: `{item['Risk_pips']:.1f} pips`")
                        st.write(f"Spread: `{item['Spread_pips']:.1f} pips`")
                        st.write(f"ADX: `{item['ADX']:.1f}` · RSI: `{item['RSI']:.1f}`")
                        st.caption(f"HTF: {item['HTF_bias']} · projection: {item['Projection_direction']} ({item['Projection_samples']} validation samples)")
                        if st.button("＋ Save passed setup", key=f"save_pick_{interval}_{rank}_{item['Pair']}", width="stretch"):
                            try:
                                trade_id = save_scanner_pick(item, f"{label} scanner")
                                st.success(f"Saved to Trade Tracker · ID {trade_id}")
                            except Exception as exc:
                                st.error(f"Could not save trade: {exc}")

                for rank, item in enumerate(top_picks, start=1):
                    with st.expander(f"#{rank} {item['Pair']} · {item['Signal']} · projection and price chart", expanded=(rank == 1)):
                        try:
                            forecast = projection_model(item["Raw"], horizon=12)
                            pfig = build_projection_chart(item["Raw"], forecast, item["Pair"], interval)
                            st.plotly_chart(pfig, width="stretch", key=f"top_pick_projection_{interval}_{rank}_{item['Pair']}")
                            pm1, pm2, pm3 = st.columns(3)
                            pm1.metric("Central scenario", forecast["direction"])
                            pm2.metric("Historical direction match", f"{forecast['hit_rate']:.1f}%" if forecast["hit_rate"] is not None else "—")
                            pm3.metric("Validation samples", forecast["samples"])
                            st.caption(
                                "The forecast is only a conflict veto in this scanner. The historical direction-match figure is not a win rate, "
                                "not a probability of profit, and not evidence that the whole strategy is profitable."
                            )
                        except Exception as exc:
                            st.warning(f"Projection chart unavailable: {exc}")

            rows = []
            for x in results_for_display:
                rows.append({
                    "Pair": x["Pair"], "Signal": x["Signal"], "Original setup": x.get("Raw_signal", "WAIT"),
                    "Gate": x.get("Gate_status", "WAIT"), "Blocked reason": x.get("Blocked_reason", ""),
                    "Rule points": x["Score"], "Trend": x.get("Trend_bias"), "Momentum": x.get("Momentum_bias"),
                    "HTF confirmation": x.get("HTF_bias"), "Projection": x.get("Projection_direction"),
                    "Price": x.get("Price"), "Spread (pips)": x.get("Spread_pips"),
                    "ADX": x.get("ADX"), "RSI": x.get("RSI"), "Last candle": x.get("Time"),
                })
            frame = pd.DataFrame(rows)
            st.subheader("All pairs — including blocked/WAIT results")
            st.dataframe(frame, width="stretch", hide_index=True)
            chart_pair = st.selectbox("Chart pair", [x["Pair"] for x in results_for_display], key=f"chart_{interval}")
            chosen = next(x for x in results_for_display if x["Pair"] == chart_pair)
            st.subheader(f"{chart_pair} · completed-candle trend")
            chart = chosen["Chart"].rename(columns={
                "close": "Closing price", "EMA20": "Short-term average (20)",
                "EMA50": "Medium-term average (50)", "EMA200": "Long-term average (200)"
            })
            st.line_chart(chart, height=320)
            csv = frame.to_csv(index=False).encode("utf-8")
            st.download_button("Download scan CSV", csv, file_name=f"forex_{interval}_scan.csv", mime="text/csv", key=f"csv_{interval}")
        elif errors:
            st.warning("No scan results were produced. Check the OANDA token, environment, account permissions and instrument availability.")
        if errors:
            with st.expander(f"Provider/data messages ({len(errors)})"):
                for e in errors:
                    st.write("• " + e)

show_scan(tab_intraday, "Intraday setups", "15min", ["1hour", "4hour"])
show_scan(tab_swing, "Swing setups", "4hour", ["1day"])

with tab_gold:
    st.subheader("XAU/USD · dedicated Gold analysis")
    st.caption("Gold has separate multi-timeframe rules and OANDA instrument metadata. Signals use completed candles; nothing here places an order.")
    if not token:
        st.warning("Enter your OANDA API token in the sidebar to run the Gold analysis.")
    else:
        try:
            gold_spec = get_oanda_instrument_spec("XAU/USD", token, environment)
            gold_pip = pip_size("XAU/USD", gold_spec)
            gold_precision = int(gold_spec.get("displayPrecision", 3))
            st.info(f"OANDA instrument: {gold_spec.get('name', 'XAU_USD')} · pip size: {gold_pip:g} · price precision: {gold_precision} decimals · unit precision: {gold_spec.get('tradeUnitsPrecision', 'account-defined')}")
        except Exception as exc:
            gold_spec = None
            gold_pip = 0.01
            st.error(f"Could not verify Gold's OANDA contract settings: {exc}. Gold calculations are disabled until account metadata is available.")

        run_gold = st.button("Analyze Gold (M15 + H1 + H4)", type="primary", key="analyze_gold", disabled=gold_spec is None)
        if run_gold:
            fetch_candles.clear()
            fetch_current_quote.clear()
            with st.spinner("Loading OANDA Gold candles and current bid/ask…"):
                try:
                    gold_m15 = fetch_candles("XAU/USD", "15min", token, environment, outputsize=500)
                    gold_h1 = fetch_candles("XAU/USD", "1hour", token, environment, outputsize=500)
                    gold_h4 = fetch_candles("XAU/USD", "4hour", token, environment, outputsize=500)
                    gold_quote = fetch_current_quote("XAU/USD", token, environment)
                    price_increment = 10.0 ** (-int(gold_spec.get("displayPrecision", 3)))
                    gold_analysis = analyze_gold(gold_m15, gold_h1, gold_h4, gold_pip, price_increment)
                    st.session_state["gold_analysis_state"] = {
                        "analysis": gold_analysis, "m15": gold_m15, "quote": gold_quote,
                        "spec": gold_spec, "pip": gold_pip, "stamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                    }
                    st.session_state["gold_analysis_error"] = None
                except Exception as exc:
                    st.session_state["gold_analysis_error"] = str(exc)

        if st.session_state.get("gold_analysis_error"):
            st.error("Gold analysis failed: " + st.session_state["gold_analysis_error"])
        gold_state = st.session_state.get("gold_analysis_state")
        if gold_state:
            ga = gold_state["analysis"]
            quote = gold_state["quote"]
            spec = gold_state["spec"]
            gold_pip = gold_state["pip"]
            live_mid = float(quote["mid"])
            a, b, c, dcol = st.columns(4)
            a.metric("Gold signal", ga["Signal"])
            b.metric("Rule confluence", f"{ga['Score']}/100", help="Rule-match score, not a probability or expected win rate.")
            c.metric("Live midpoint", fmt_price("XAU/USD", live_mid, spec))
            dcol.metric("Live spread", f"{(quote['ask'] - quote['bid']) / gold_pip:.1f} pips")
            st.caption(f"Analysis generated {gold_state['stamp']} · Last completed M15 candle: {ga['Candle_time']} · OANDA quote time: {quote.get('time', 'not supplied')}")
            t1, t2, t3 = st.columns(3)
            t1.metric("H4 trend", ga["H4 trend"])
            t2.metric("H1 trend", ga["H1 trend"])
            t3.metric("M15 RSI", f"{ga['RSI']:.1f}")
            if ga["Signal"] in ("BUY", "SELL"):
                entry = float(ga["Entry"])
                executable_side_price = float(quote["ask"] if ga["Signal"] == "BUY" else quote["bid"])
                label, proximity, dist_pips = gold_entry_proximity(ga["Signal"], executable_side_price, entry, float(ga["ATR"]), gold_pip)
                st.subheader("Entry proximity")
                st.progress(int(proximity), text=f"{label} · {proximity:.0f}% proximity · {abs(dist_pips):.1f} pips from trigger")
                st.warning("The proximity percentage only measures distance to the planned trigger. It is not a probability of a winning trade.")
                x1, x2, x3, x4 = st.columns(4)
                x1.metric("Entry trigger", fmt_price("XAU/USD", entry, spec))
                x2.metric("Stop loss", fmt_price("XAU/USD", float(ga["Stop"]), spec))
                x3.metric("Target 1 · 2R", fmt_price("XAU/USD", float(ga["Target_1"]), spec))
                x4.metric("Target 2 · 3R", fmt_price("XAU/USD", float(ga["Target_2"]), spec))
                risk_cash_gold = capital * risk_pct / 100.0
                risk_move = abs(entry - float(ga["Stop"]))
                units_est = risk_cash_gold / risk_move if risk_move > 0 else 0.0
                units_precision = int(spec.get("tradeUnitsPrecision", 0))
                units_est = round(units_est, units_precision)
                min_units = float(spec.get("minimumTradeSize", 1))
                z1, z2, z3 = st.columns(3)
                z1.metric("Risk budget", f"${risk_cash_gold:.2f}")
                z2.metric("Approx. OANDA units", f"{units_est:,.{units_precision}f}")
                z3.metric("Estimated risk at stop", f"${risk_move * units_est:.2f}")
                if units_est < min_units:
                    st.error(f"Calculated size is below OANDA's minimum trade size ({min_units:g} units). Do not force a larger position; reduce risk or skip the setup.")
                st.caption("Gold USD P/L estimate uses OANDA's price-difference × units convention. Financing, spread, slippage and conversion/fees can change the realized result. Verify the order ticket before trading.")
                if st.button("＋ Save Gold setup to Trade Tracker", key="save_gold_setup", width="stretch"):
                    try:
                        trade_id = save_trade("XAU/USD", ga["Signal"], entry, float(ga["Stop"]), float(ga["Target_1"]),
                                              gold_pip, max(10.0, float(ga["ATR_pips"]) * 0.5), "Gold specialist", "; ".join(ga["Notes"]))
                        st.success(f"Gold setup saved · Trade ID {trade_id}")
                    except Exception as exc:
                        st.error(f"Could not save Gold setup: {exc}")
            else:
                st.warning("No Gold entry is confirmed. The specialist model requires H4/H1 agreement plus an M15 pullback, momentum and candle confirmation. It is designed to say WAIT rather than force a trade.")
            st.markdown("**Why the model scored this setup**")
            for note in ga["Notes"]:
                st.write("• " + note)
            st.write(f"Nearby 20-candle support: `{fmt_price('XAU/USD', ga['Support'], spec)}` · resistance: `{fmt_price('XAU/USD', ga['Resistance'], spec)}` · M15 ATR: `{ga['ATR_pips']:.1f} OANDA pips`.")

            hist = gold_state["m15"].tail(120)
            fig = go.Figure(data=[go.Candlestick(x=hist.index, open=hist.open, high=hist.high, low=hist.low, close=hist.close, name="OANDA XAU/USD")])
            ind_gold = indicators(hist)
            if len(ind_gold):
                fig.add_trace(go.Scatter(x=ind_gold.index, y=ind_gold.EMA20, name="EMA20", line=dict(width=1.3)))
                fig.add_trace(go.Scatter(x=ind_gold.index, y=ind_gold.EMA50, name="EMA50", line=dict(width=1.3)))
            if ga["Signal"] in ("BUY", "SELL"):
                for level, name in [(ga["Entry"], "Entry trigger"), (ga["Stop"], "Stop loss"), (ga["Target_1"], "Target 1"), (ga["Target_2"], "Target 2")]:
                    fig.add_hline(y=float(level), line_dash="dash", annotation_text=name)
            fig.update_layout(title="Gold · 15-minute completed candles", template="plotly_dark", height=560, xaxis_rangeslider_visible=False, yaxis_title="USD per troy ounce")
            st.plotly_chart(fig, width="stretch", key="gold_specialist_chart")
            st.caption("This is a rule-based research tool, not a validated predictive edge. Test it on historical data and OANDA practice before risking live funds. The account-specific instrument metadata, bid/ask spread and units are used for Gold-specific calculations.")

with tab_risk:
    st.subheader("How much should I trade? — position size calculator")
    st.write("Enter how far away your stop-loss will be. The calculator estimates a trade size so that a stop-loss would cost about your chosen risk amount. This simplified version is accurate only for pairs where USD is the second currency (for example EUR/USD).")
    st.markdown("#### Profit target and pip calculator · EUR/USD")
    p1, p2, p3 = st.columns(3)
    with p1:
        calc_lots = st.number_input("Lot size", min_value=0.01, max_value=10.0, value=0.10, step=0.01, key="pip_calc_lots")
    with p2:
        calc_profit = st.number_input("Desired profit (USD)", min_value=1.0, max_value=100000.0, value=200.0, step=10.0, key="pip_calc_profit")
    with p3:
        calc_sl = st.number_input("Stop loss (pips)", min_value=1.0, max_value=5000.0, value=50.0, step=1.0, key="pip_calc_sl")
    pip_usd = calc_lots * 10.0  # EUR/USD approximate USD pip value per standard lot
    required_pips = calc_profit / pip_usd
    r1, r2, r3 = st.columns(3)
    r1.metric("Approx. pip value", f"${pip_usd:.2f}/pip")
    r2.metric("Pips for target", f"{required_pips:.1f}")
    r3.metric("Loss at stop", f"${calc_sl * pip_usd:.2f}")
    st.caption("EUR/USD estimate: 1.00 standard lot ≈ $10 per pip; 0.10 lot ≈ $1 per pip. Costs and execution can change results. This calculator is not a position recommendation.")
    st.divider()
    pair = st.selectbox("Pair / instrument", ["EUR/USD","GBP/USD","AUD/USD","NZD/USD","USD/JPY","USD/CAD","USD/CHF","XAU/USD"])
    stop_pips = st.number_input("Distance from entry to stop-loss (pips)", min_value=1.0, max_value=500.0, value=20.0, step=1.0)
    risk_amount = capital * risk_pct / 100
    if pair == "XAU/USD":
        if not token:
            st.warning("Enter your OANDA token to load Gold's account-specific pip size and unit precision.")
        else:
            try:
                spec = get_oanda_instrument_spec(pair, token, environment)
                ps = pip_size(pair, spec)
                stop_price_move = stop_pips * ps
                units = risk_amount / stop_price_move
                precision = int(spec.get("tradeUnitsPrecision", 0))
                units = round(units, precision)
                st.metric("OANDA Gold units (approx.)", f"{units:,.{precision}f}")
                st.metric("Gold price move to stop", f"${stop_price_move:.{int(spec.get('displayPrecision', 3))}f} per oz")
                st.metric("Planned loss at stop", f"${stop_price_move * units:.2f}")
                st.caption(f"Uses OANDA pipLocation={spec.get('pipLocation')} and tradeUnitsPrecision={precision}. P/L is estimated as price difference × units before spread, slippage and fees.")
            except Exception as exc:
                st.error(f"Could not calculate Gold size from OANDA instrument settings: {exc}")
    elif pair.endswith("/USD"):
        pip_value_per_standard_lot = 10.0
        lots = risk_amount / (stop_pips * pip_value_per_standard_lot)
        units = lots * 100000
        st.metric("Estimated trade size", f"{lots:.3f} standard lots")
        st.metric("Approximate units", f"{units:,.0f}")
        st.caption(f"With {risk_pct:.2f}% risk, the planned loss at the stop is about ${risk_amount:.2f}. Real costs and currency conversion can change the result.")
    else:
        st.info("The value of a pip for this pair changes with the exchange rate. This basic calculator does not yet calculate that conversion. Check the pip value with your broker before placing a trade.")


# Pro prediction chart engine: separate from the existing signal rules and calculators.
with tab_prediction:
    st.subheader("Pro prediction chart engine")
    st.caption("Candlestick history, a central statistical projection, expanding bullish/bearish scenarios, and rolling-origin historical validation.")
    if not token:
        st.warning("Add your OANDA live-account API token in the sidebar to use the prediction engine.")
    else:
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            pred_pair = st.selectbox("Prediction instrument", PAIRS + ["XAU/USD"], index=0, key="prediction_pair")
        with pc2:
            pred_interval_label = st.selectbox("Prediction timeframe", ["15-minute", "Daily"], key="prediction_tf")
            pred_interval = "15min" if pred_interval_label == "15-minute" else "1day"
        with pc3:
            pred_horizon = st.slider("Projection length (candles)", 4, 24, 12, key="prediction_horizon")
        st.info("The projection is a scenario tool, not a guaranteed price target or a trade signal. It does not place orders.")
        if st.button("Generate pro projection", type="primary", key="generate_projection"):
            with st.spinner("Loading completed OANDA candles and validating the model…"):
                try:
                    projection_raw = fetch_candles(pred_pair, pred_interval, token, environment, outputsize=500)
                    projection_result = projection_model(projection_raw, pred_horizon)
                    pred_spec = get_oanda_instrument_spec(pred_pair, token, environment) if pred_pair == "XAU/USD" else None
                    pred_pip = pip_size(pred_pair, pred_spec)
                    st.session_state["latest_projection"] = {
                        "pair": pred_pair, "interval": pred_interval,
                        "raw": projection_raw, "result": projection_result, "pip": pred_pip, "spec": pred_spec,
                    }
                    st.session_state["projection_error"] = None
                except Exception as exc:
                    st.session_state["projection_error"] = str(exc)
        if st.session_state.get("projection_error"):
            st.error("Projection could not be generated: " + st.session_state["projection_error"])
        projection_state = st.session_state.get("latest_projection")
        if projection_state:
            f = projection_state["result"]
            st.caption(f"Latest projection: {projection_state['pair']} · {'15-minute' if projection_state['interval']=='15min' else 'Daily'} candles · based on {len(projection_state['raw'])} completed candles")
            if projection_state["pair"] != pred_pair or projection_state["interval"] != pred_interval:
                st.warning("The displayed projection belongs to the last generated pair/timeframe. Press Generate pro projection to refresh it for the current selection.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Last completed close", fmt_price(projection_state["pair"], f["price"]))
            prediction_pip = projection_state.get("pip", pip_size(projection_state["pair"]))
            m2.metric("ATR per candle", f"{f['atr']/prediction_pip:.1f} pips")
            m3.metric("Projection horizon", f"{f['horizon']} candles")
            m4.metric("Historical directional hit rate", f"{f['hit_rate']:.1f}%" if f["hit_rate"] is not None else "Not enough samples", help="Walk-forward historical direction checks; not a probability of profit.")
            fig = build_projection_chart(projection_state["raw"], f, projection_state["pair"], projection_state["interval"])
            st.plotly_chart(fig, width="stretch")
            direction = "upward" if f["center"][-1] > f["price"] else "downward" if f["center"][-1] < f["price"] else "flat"
            st.write(f"**Central scenario:** {direction} drift of approximately {abs(f['center'][-1]-f['price'])/prediction_pip:.1f} pips by the final projected candle.")
            st.write(f"**Validation sample:** {f['samples']} past rolling-origin forecasts, each checked over {f['eval_horizon']} candles.")
            st.caption("The shaded band is an ATR-scaled scenario range, not a confidence interval. Historical hit rate measures directional calls in this sample only; it does not predict future win rate or account for spread, slippage, news, or execution.")



# Historical strategy validation lab. This is deliberately separate from live signals.
with tab_lab:
    st.subheader("Historical backtesting & strategy validation")
    st.caption("Tests the scanner's documented entry rules on completed OANDA candles. Entries occur after the signal candle; costs are user assumptions because this OHLC history does not contain historical bid/ask spreads.")
    if not token:
        st.warning("Add your OANDA API token in the sidebar to load historical candles for backtesting.")
    else:
        bl1, bl2, bl3 = st.columns(3)
        with bl1:
            bt_instrument = st.selectbox("Instrument", PAIRS + ["XAU/USD"], key="bt_instrument")
        with bl2:
            bt_bars = st.selectbox("History depth", [1000, 2000, 5000], index=1, format_func=lambda v: f"{v:,} completed candles", key="bt_bars")
        with bl3:
            bt_rr = st.select_slider("Take-profit target", options=[1.5, 2.0, 2.5, 3.0], value=2.0, format_func=lambda v: f"{v:g}R", key="bt_rr")
        bcost1, bcost2, bcost3 = st.columns(3)
        is_gold_bt = bt_instrument == "XAU/USD"
        with bcost1:
            bt_spread = st.number_input("Assumed full spread (pips)", min_value=0.0, max_value=500.0,
                                         value=20.0 if is_gold_bt else 1.5, step=0.5, key="bt_spread")
        with bcost2:
            bt_slippage = st.number_input("Slippage per side (pips)", min_value=0.0, max_value=100.0,
                                            value=2.0 if is_gold_bt else 0.2, step=0.1, key="bt_slippage")
        with bcost3:
            bt_commission = st.number_input("Round-turn commission (pip equivalent)", min_value=0.0, max_value=100.0,
                                              value=0.0, step=0.1, key="bt_commission")
        bmore1, bmore2, bmore3 = st.columns(3)
        with bmore1:
            bt_risk_cash = st.number_input("Cash risk per trade (USD)", min_value=1.0, max_value=5000.0,
                                           value=float(max(1.0, risk_cash)), step=1.0, key="bt_risk_cash")
        with bmore2:
            bt_hold = st.number_input("Maximum holding candles", min_value=2, max_value=500,
                                      value=64 if is_gold_bt else 48, step=1, key="bt_hold")
        with bmore3:
            bt_holdout = st.slider("Recent holdout sample", min_value=20, max_value=50, value=30, step=5,
                                   format="%d%%", key="bt_holdout")
        if is_gold_bt:
            st.info("Gold test uses the dedicated Gold model: completed H4/H1 trend agreement, M15 pullback/rejection confirmation, then a stop-entry trigger. It requests M15, H1 and H4 history separately.")
        else:
            bt_interval_label = st.selectbox("FX strategy timeframe", ["15-minute", "1-hour", "4-hour", "Daily"], index=0, key="bt_interval_label")
            bt_interval = {"15-minute":"15min", "1-hour":"1hour", "4-hour":"4hour", "Daily":"1day"}[bt_interval_label]
            st.info("FX test simulates the strict single-timeframe entry rules and enters at the next candle open. It does NOT include the live higher-timeframe, live-spread, quote-age or projection-veto gates used by the scanner, so it is a baseline test—not a full validation of every live filter.")
        st.warning("Backtest estimates are not live results or guarantees. OHLC bars cannot reveal the exact order in which stop and target traded; when both are touched in one candle, the simulator assumes the stop was hit first. Spread/slippage assumptions materially affect results.")
        if st.button("Run historical backtest", type="primary", key="run_strategy_backtest"):
            try:
                fetch_candles.clear()
                with st.spinner("Downloading completed OANDA candles and simulating trades…"):
                    if is_gold_bt:
                        spec_bt = get_oanda_instrument_spec("XAU/USD", token, environment)
                        pip_bt = pip_size("XAU/USD", spec_bt)
                        precision_bt = int(spec_bt.get("displayPrecision", 3))
                        increment_bt = 10.0 ** (-precision_bt)
                        m15_bt = fetch_candles("XAU/USD", "15min", token, environment, outputsize=bt_bars)
                        h1_bt = fetch_candles("XAU/USD", "1hour", token, environment, outputsize=bt_bars)
                        h4_bt = fetch_candles("XAU/USD", "4hour", token, environment, outputsize=bt_bars)
                        bt_result = backtest_gold_mtf(m15_bt, h1_bt, h4_bt, pip_bt, increment_bt,
                                                     reward_risk=float(bt_rr), max_hold_bars=int(bt_hold),
                                                     spread_pips=float(bt_spread), slippage_per_side_pips=float(bt_slippage),
                                                     commission_round_turn_pips=float(bt_commission), risk_cash=float(bt_risk_cash))
                        bt_meta = {"pair":"XAU/USD", "timeframe":"M15 entries · H1/H4 filters", "bars":len(m15_bt), "pip":pip_bt}
                    else:
                        raw_bt = fetch_candles(bt_instrument, bt_interval, token, environment, outputsize=bt_bars)
                        pip_bt = pip_size(bt_instrument)
                        bt_result = backtest_fx_rules(raw_bt, bt_instrument, pip_bt, reward_risk=float(bt_rr),
                                                      max_hold_bars=int(bt_hold), spread_pips=float(bt_spread),
                                                      slippage_per_side_pips=float(bt_slippage),
                                                      commission_round_turn_pips=float(bt_commission), risk_cash=float(bt_risk_cash))
                        bt_meta = {"pair":bt_instrument, "timeframe":bt_interval_label, "bars":len(raw_bt), "pip":pip_bt}
                    bt_split = split_backtest_results(bt_result, float(bt_holdout)/100.0, risk_cash=float(bt_risk_cash))
                    st.session_state["strategy_lab_error"] = None
                    st.session_state["strategy_lab_result"] = {"result":bt_result, "split":bt_split, "meta":bt_meta,
                                                                 "run_at":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                                                                 "settings":{"rr":bt_rr,"spread":bt_spread,"slippage":bt_slippage,"commission":bt_commission,"risk":bt_risk_cash,"hold":bt_hold}}
            except Exception as exc:
                st.session_state["strategy_lab_error"] = str(exc)
                st.session_state.pop("strategy_lab_result", None)
        if st.session_state.get("strategy_lab_error"):
            st.error("Backtest failed: " + st.session_state["strategy_lab_error"])
        lab_state = st.session_state.get("strategy_lab_result")
        if lab_state:
            res, split, meta = lab_state["result"], lab_state["split"], lab_state["meta"]
            st.markdown(f"**{meta['pair']} · {meta['timeframe']} · {meta['bars']:,} completed candles · {res['strategy']}**")
            st.caption(f"Run: {lab_state['run_at']} · Settings: target {lab_state['settings']['rr']}R, spread {lab_state['settings']['spread']} pips, slippage {lab_state['settings']['slippage']} pips/side, risk ${lab_state['settings']['risk']:.2f} per trade.")
            allm = split["all"]
            m1,m2,m3,m4,m5 = st.columns(5)
            m1.metric("Trades", allm["trades"])
            m2.metric("Win rate", f"{allm['win_rate']:.1f}%" if allm["win_rate"] is not None else "—")
            m3.metric("Profit factor", f"{allm['profit_factor']:.2f}" if allm["profit_factor"] is not None and np.isfinite(allm["profit_factor"]) else ("∞" if allm["profit_factor"] == float("inf") else "—"))
            m4.metric("Expectancy", f"{allm['expectancy_R']:+.2f}R" if allm["expectancy_R"] is not None else "—")
            m5.metric("Max drawdown", f"{allm['max_drawdown_R']:.2f}R")
            dev, test = split["development"], split["holdout"]
            st.subheader("Chronological holdout check")
            hc1,hc2,hc3,hc4 = st.columns(4)
            hc1.metric("Earlier sample trades", dev["trades"])
            hc2.metric("Earlier expectancy", f"{dev['expectancy_R']:+.2f}R" if dev["expectancy_R"] is not None else "—")
            hc3.metric("Recent holdout trades", test["trades"])
            hc4.metric("Recent holdout expectancy", f"{test['expectancy_R']:+.2f}R" if test["expectancy_R"] is not None else "—")
            if test["trades"] < 20:
                st.warning("The recent holdout has fewer than 20 trades. Treat its statistics as very uncertain; collect more data or broaden the test period.")
            elif test["expectancy_R"] is not None and test["expectancy_R"] <= 0:
                st.error("The recent holdout did not show positive expectancy after the selected estimated costs. Do not treat this configuration as validated.")
            elif test["expectancy_R"] is not None:
                st.success("The recent holdout has positive historical expectancy under the selected cost assumptions. This is encouraging, not proof of future profitability.")
            st.caption(f"Holdout starts at {split['cutoff']} when trades are available. The split is chronological; it is not a claim that the model has been optimised or independently audited.")
            if res["trades"]:
                tdf = pd.DataFrame(res["trades"])
                tdf["cumulative_R"] = tdf["net_R"].cumsum()
                eqfig = go.Figure()
                eqfig.add_trace(go.Scatter(x=tdf["exit_time"], y=tdf["cumulative_R"], mode="lines+markers", name="Net cumulative R"))
                eqfig.update_layout(title="Historical trade sequence · cumulative net R", template="plotly_dark", height=360,
                                    xaxis_title="Exit time", yaxis_title="Cumulative R", margin=dict(l=15,r=15,t=55,b=15))
                st.plotly_chart(eqfig, width="stretch", key="strategy_lab_equity")
                show_cols = ["signal_time","entry_time","exit_time","direction","entry","stop","target","exit","exit_reason","gross_pips","cost_pips","net_pips","net_R"]
                tdf_display = tdf[show_cols].copy()
                st.dataframe(tdf_display, width="stretch", hide_index=True)
                csv_bt = tdf.to_csv(index=False).encode("utf-8")
                st.download_button("Download backtest trades (CSV)", csv_bt, file_name=f"{meta['pair'].replace('/','_')}_backtest.csv", mime="text/csv", key="download_backtest_trades")
            else:
                st.info("No trades met all rules in this historical sample. That is a valid outcome; the system should not force trades.")
            with st.expander("How to interpret the results"):
                st.markdown("""
                - **Win rate:** share of simulated trades with positive net R after the selected estimated costs.
                - **Profit factor:** total positive R divided by the absolute total negative R.
                - **Expectancy:** average net R per trade. Positive is better; zero or negative is not a demonstrated edge.
                - **Maximum drawdown:** largest peak-to-trough decline in cumulative R.
                - **1R:** the initial stop distance. Dollar results assume the same cash risk on every trade and do not compound.
                - **Costs:** historical spread is unavailable in this candle request, so the spread, slippage and commission are assumptions you control. Re-run with more conservative costs to stress-test the strategy.
                - **Limitations:** OHLC-only tests cannot reconstruct intrabar tick order, real fills, rejected orders, financing, market gaps or news execution. Same-bar stop/target conflicts are treated pessimistically.
                """)

# Trade-duration calculator: estimates a rough holding-time range from the target distance
# and the recent/entered average movement per candle. It is a planning aid, not a forecast.
with tab_duration:
    st.subheader("How long might I stay in this trade?")
    st.caption(
        "Estimate a rough time range for price to travel from your entry to your take-profit target. "
        "The estimate uses the target distance and the pair's usual movement per candle."
    )

    scan_choices = []
    for interval_key, interval_name in [("15min", "Intraday · 15-minute candles"), ("1day", "Swing · daily candles")]:
        for scanned in st.session_state.get(f"results_{interval_key}", []):
            if scanned.get("Signal") in ("BUY", "SELL") and np.isfinite(scanned.get("Entry", np.nan)):
                scan_choices.append({
                    "label": f"{scanned['Pair']} · {scanned['Signal']} · {interval_name} · {scanned['Grade']} grade",
                    "record": scanned,
                    "interval_key": interval_key,
                    "interval_name": interval_name,
                })

    use_scan = False
    selected_scan = None
    if scan_choices:
        source = st.radio(
            "Where should the numbers come from?",
            ["Use a setup from my latest scan", "Enter my own trade details"],
            horizontal=True,
            key="duration_source",
        )
        use_scan = source == "Use a setup from my latest scan"
    else:
        st.info("Run an intraday or swing scan first to use its suggested entry, target and typical movement automatically. You can also enter the numbers manually below.")

    if use_scan:
        selected_label = st.selectbox(
            "Choose a scanned setup",
            [x["label"] for x in scan_choices],
            key="duration_scan_choice",
        )
        selected_scan = next(x for x in scan_choices if x["label"] == selected_label)
        scanned = selected_scan["record"]
        pair = scanned["Pair"]
        interval_key = selected_scan["interval_key"]
        timeframe_minutes = 15 if interval_key == "15min" else 1440
        timeframe_label = "15 minutes" if interval_key == "15min" else "1 trading day"
        atr_pips = float(scanned["Typical_move_pips"])
        target_choice = st.radio(
            "Which profit target should I estimate?",
            ["Target 1 (closer target)", "Target 2 (further target)"],
            horizontal=True,
            key="duration_target_choice",
        )
        target_price = float(scanned["Target_1"] if target_choice.startswith("Target 1") else scanned["Target_2"])
        target_distance_pips = abs(target_price - float(scanned["Entry"])) / pip_size(pair)
        c1, c2, c3 = st.columns(3)
        c1.metric("Pair and direction", f"{pair} · {scanned['Signal']}")
        c2.metric("Entry price", fmt_price(pair, float(scanned["Entry"])))
        c3.metric("Target price", fmt_price(pair, target_price))
        st.caption(
            f"Using {timeframe_label} candles. The scanner's recent usual movement is "
            f"{atr_pips:.1f} pips per candle. Target distance: {target_distance_pips:.1f} pips."
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            pair = st.selectbox("Currency pair", PAIRS + ["XAU/USD"], index=0, key="duration_pair")
            timeframe_options = {
                "5 minutes": 5,
                "15 minutes": 15,
                "30 minutes": 30,
                "1 hour": 60,
                "4 hours": 240,
                "1 trading day": 1440,
            }
            timeframe_label = st.selectbox(
                "Chart candle size",
                list(timeframe_options.keys()),
                index=1,
                key="duration_timeframe",
            )
            timeframe_minutes = timeframe_options[timeframe_label]
        with c2:
            target_distance_pips = st.number_input(
                "Distance from entry to profit target (pips)",
                min_value=0.1,
                max_value=10000.0,
                value=30.0,
                step=1.0,
                key="duration_target_pips",
                help="For example, if your entry is 1.0800 and your target is 1.0830 on EUR/USD, the distance is 30 pips.",
            )
            atr_pips = st.number_input(
                "Usual price movement per candle (pips)",
                min_value=0.1,
                max_value=5000.0,
                value=8.0,
                step=0.5,
                key="duration_typical_move",
                help="Use the scanner's 'usual movement per candle' value where available. It is the average size of movement, not a promise of movement in your trade's direction.",
            )

    st.markdown("#### How the estimate is calculated")
    st.write(
        "A market can move back and forth, so it will not travel toward your target on every candle. "
        "The calculator shows three planning scenarios: slower progress (25% of usual movement), "
        "middle progress (50%), and faster progress (75%). These are assumptions, not probabilities."
    )

    if atr_pips <= 0 or target_distance_pips <= 0 or timeframe_minutes <= 0:
        st.error("Enter a target distance and usual candle movement greater than zero.")
    else:
        slow_bars = target_distance_pips / (atr_pips * 0.25)
        middle_bars = target_distance_pips / (atr_pips * 0.50)
        fast_bars = target_distance_pips / (atr_pips * 0.75)

        def describe_holding_time(bars: float, candle_minutes: int) -> str:
            if candle_minutes == 1440:
                return f"{bars:.1f} trading days ({bars:.1f} daily candles)"
            total_minutes = bars * candle_minutes
            total_hours = total_minutes / 60
            if total_hours < 1:
                return f"about {total_minutes:.0f} minutes ({bars:.1f} candles)"
            if total_hours < 24:
                return f"about {total_hours:.1f} trading hours ({bars:.1f} candles)"
            return f"about {total_hours / 24:.1f} 24-hour periods ({bars:.1f} candles)"

        m1, m2, m3 = st.columns(3)
        m1.metric("Faster-market scenario", describe_holding_time(fast_bars, timeframe_minutes))
        m2.metric("Middle planning estimate", describe_holding_time(middle_bars, timeframe_minutes))
        m3.metric("Slower-market scenario", describe_holding_time(slow_bars, timeframe_minutes))

        st.success(
            f"A practical planning range is roughly {describe_holding_time(fast_bars, timeframe_minutes)} "
            f"to {describe_holding_time(slow_bars, timeframe_minutes)}. "
            f"The middle scenario is {describe_holding_time(middle_bars, timeframe_minutes)}."
        )

        st.markdown("#### Set a time-based review point")
        default_review_bars = 16 if timeframe_minutes <= 15 else (8 if timeframe_minutes <= 60 else (6 if timeframe_minutes <= 240 else 5))
        review_bars = st.number_input(
            f"After how many {timeframe_label} candles should I review the trade if neither target nor stop has been reached?",
            min_value=1,
            max_value=500,
            value=default_review_bars,
            step=1,
            key="duration_review_bars",
        )
        st.info(
            "Review reminder: " + describe_holding_time(float(review_bars), timeframe_minutes) +
            ". At that point, check whether the original reason for entering still holds. This is a review point, "
            "not an instruction to close automatically."
        )

        with st.expander("What do these numbers mean?"):
            st.markdown("""
            - **Target distance:** How far price must move from your planned entry to reach your profit target.
            - **Usual movement per candle:** How much the pair has typically moved during one candle. The scanner uses ATR for this figure.
            - **Candle:** One bar on your chart. A 15-minute candle represents 15 minutes; a daily candle represents one trading day.
            - **Middle estimate:** A planning example that assumes price makes progress toward the target equal to half its usual candle movement on average.
            - **Review point:** A time to check whether the trade still makes sense. It is not a guaranteed exit time.
            """)

    st.warning(
        "Important: this calculator cannot know how long a trade will actually take. Price may reach the stop-loss first, "
        "move sideways, or never reach the target. Use your stop-loss and trading plan—not this time estimate—to control risk. "
        "Weekend closures, news, spreads and changing volatility can make the actual holding time longer or shorter."
    )

# Saved ideas and manually entered positions. Live quotes are refreshed while the app is open.
with tab_tracker:
    st.subheader("Saved Trades & Live Trade Tracker")
    st.caption("Save scanner ideas, monitor entry distance, record actual fills, track open P/L and keep a trade journal. Saving a setup never places an OANDA order.")
    try:
        init_trade_db()
        trades = get_trades()
    except Exception as exc:
        trades = []
        st.error(f"Trade database could not be opened: {exc}. Check that the app's storage directory is writable or set TRADES_DB_PATH to a persistent volume.")

    with st.expander("＋ Add a trade manually", expanded=not bool(trades)):
        with st.form("manual_trade_form", clear_on_submit=True):
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                manual_pair = st.selectbox("Instrument", PAIRS + ["XAU/USD"], key="manual_pair")
                manual_direction = st.selectbox("Direction", ["BUY", "SELL"], key="manual_direction")
            with mc2:
                manual_entry = st.number_input("Planned entry price", min_value=0.0, value=0.0, format="%.6f", key="manual_entry", help="Enter the price for the selected instrument.")
                manual_stop = st.number_input("Stop-loss price", min_value=0.0, value=0.0, format="%.6f", key="manual_stop")
            with mc3:
                manual_target = st.number_input("Take-profit price", min_value=0.0, value=0.0, format="%.6f", key="manual_target")
                manual_zone = st.number_input("Entry proximity zone (pips)", min_value=0.1, max_value=10000.0, value=10.0, step=1.0, key="manual_zone")
            manual_notes = st.text_input("Reason / notes", key="manual_notes")
            manual_submit = st.form_submit_button("Save trade idea", type="primary")
            if manual_submit:
                try:
                    manual_spec = get_oanda_instrument_spec(manual_pair, token, environment) if manual_pair == "XAU/USD" and token else None
                    manual_pip = pip_size(manual_pair, manual_spec)
                    if min(manual_entry, manual_stop, manual_target) <= 0:
                        st.error("Enter positive entry, stop-loss and take-profit prices.")
                    elif manual_direction == "BUY" and not (manual_stop < manual_entry < manual_target):
                        st.error("For a BUY, use Stop < Entry < Target.")
                    elif manual_direction == "SELL" and not (manual_target < manual_entry < manual_stop):
                        st.error("For a SELL, use Target < Entry < Stop.")
                    else:
                        tid = save_trade(manual_pair, manual_direction, manual_entry, manual_stop, manual_target, manual_pip, manual_zone, "Manual", manual_notes)
                        st.success(f"Saved trade idea #{tid}.")
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not save trade: {exc}")

    trades = get_trades() if not st.session_state.get("trade_db_error") else trades
    open_count = sum(t["status"] == "OPEN" for t in trades)
    watch_count = sum(t["status"] in ("WATCHING", "ENTRY_REACHED") for t in trades)
    closed_count = sum(t["status"] == "CLOSED" for t in trades)
    sm1, sm2, sm3 = st.columns(3)
    sm1.metric("Watching setups", watch_count)
    sm2.metric("Open trades", open_count)
    sm3.metric("Closed trades", closed_count)
    if trades:
        all_trades_csv = pd.DataFrame(trades).to_csv(index=False).encode("utf-8")
        st.download_button("Download full saved-trades backup (CSV)", all_trades_csv, file_name="forex_all_saved_trades.csv", mime="text/csv", key="download_all_saved_trades")

    refresh_col, note_col = st.columns([1, 3])
    with refresh_col:
        refresh_trades = st.button("↻ Refresh live prices", type="primary", key="refresh_saved_trades")
    with note_col:
        st.caption("Live prices are fetched from OANDA when you refresh this page. The app must be running; this tracker does not monitor markets while the app/server is stopped.")
    if refresh_trades:
        fetch_current_quote.clear()

    if not trades:
        st.info("No trades saved yet. Use 'Save this setup' on a scanner pick, 'Save Gold setup', or add a trade manually.")
    else:
        live_quotes = {}
        for t in trades:
            try:
                if token and t["status"] != "CLOSED":
                    live_quotes[t["id"]] = fetch_current_quote(t["pair"], token, environment)
            except Exception as exc:
                live_quotes[t["id"]] = {"error": str(exc)}

        for t in trades:
            with st.container(border=True):
                title_cols = st.columns([2, 1, 1, 1])
                title_cols[0].markdown(f"**#{t['id']} · {t['pair']} · {t['direction']}**")
                title_cols[1].metric("Status", t["status"].replace("_", " "))
                title_cols[2].metric("Planned entry", fmt_price(t["pair"], float(t["planned_entry"])))
                title_cols[3].metric("Target", fmt_price(t["pair"], float(t["target"])) if t["target"] is not None else "—")
                quote = live_quotes.get(t["id"])
                if quote and "error" not in quote:
                    live_executable = quote_for_trade(t["pair"], t["direction"], quote)
                    st.caption(f"OANDA quote: bid {fmt_price(t['pair'], quote['bid'])} · ask {fmt_price(t['pair'], quote['ask'])} · updated {quote.get('time', 'time unavailable')}")
                    if t["status"] in ("WATCHING", "ENTRY_REACHED"):
                        entry_side_price = float(quote["ask"] if t["direction"] == "BUY" else quote["bid"])
                        label, pct, dist = get_entry_proximity(t["direction"], entry_side_price, t["planned_entry"], t["pip_size"], t["entry_zone_pips"])
                        st.progress(int(pct), text=f"Entry proximity: {pct:.0f}% · {label} · {dist:.1f} pips away")
                        if label == "Entry level passed — review; do not chase":
                            st.warning("The planned entry level has been crossed. Re-check the setup rather than chasing price.")
                        elif pct >= 75:
                            st.success("Price is close to the planned entry zone.")
                    elif t["status"] == "OPEN" and t["actual_entry"] is not None and float(t["units"]) > 0:
                        exit_px = live_executable
                        pnl_quote = (exit_px - float(t["actual_entry"])) * float(t["units"]) * (1 if t["direction"] == "BUY" else -1)
                        quote_ccy = "USD" if t["pair"] == "XAU/USD" else t["pair"].split("/")[1]
                        pips_now = ((exit_px - float(t["actual_entry"])) / float(t["pip_size"])) * (1 if t["direction"] == "BUY" else -1)
                        pm1, pm2 = st.columns(2)
                        pm1.metric("Unrealized P/L", f"{pnl_quote:+.2f} {quote_ccy}")
                        pm2.metric("Move since entry", f"{pips_now:+.1f} pips")
                        stop_touched = t["stop"] is not None and ((t["direction"] == "BUY" and exit_px <= float(t["stop"])) or (t["direction"] == "SELL" and exit_px >= float(t["stop"])))
                        target_touched = t["target"] is not None and ((t["direction"] == "BUY" and exit_px >= float(t["target"])) or (t["direction"] == "SELL" and exit_px <= float(t["target"])))
                        if stop_touched:
                            st.error("Live quote is at or beyond the planned stop-loss level. Verify your broker position immediately; this tracker does not close it.")
                        elif target_touched:
                            st.success("Live quote is at or beyond the planned take-profit level. Verify your broker position; this tracker does not close it.")
                        if quote_ccy != "USD":
                            st.caption("P/L is shown in the instrument's quote currency, not USD. Currency conversion is not applied in this tracker view.")
                elif quote and "error" in quote:
                    st.warning(f"Live quote unavailable: {quote['error']}")
                elif t["status"] == "CLOSED":
                    st.caption("Closed trade journal record.")
                else:
                    st.caption("Enter an OANDA token and refresh to see the live price and entry distance.")

                st.caption(f"Source: {t['source']} · Saved: {t['created_at']} · Notes: {t['notes'] or '—'}")
                if t["status"] in ("WATCHING", "ENTRY_REACHED"):
                    with st.form(f"open_trade_form_{t['id']}"):
                        oc1, oc2, oc3 = st.columns(3)
                        with oc1:
                            fill_default = float(t["planned_entry"])
                            actual_fill = st.number_input("Actual fill price", min_value=0.000001, value=fill_default, format="%.6f", key=f"fill_{t['id']}")
                        with oc2:
                            actual_units = st.number_input("Position units (not lots)", min_value=0.0, value=10000.0, step=1000.0, key=f"units_{t['id']}")
                            st.caption("For major FX pairs, 10,000 units is usually 0.10 standard lot. Use the exact units shown by OANDA.")
                        with oc3:
                            actual_notes = st.text_input("Update notes", value=t["notes"] or "", key=f"notes_{t['id']}")
                        open_submit = st.form_submit_button("Mark as OPEN (record actual fill)")
                        if open_submit:
                            if actual_units <= 0:
                                st.error("Enter position units greater than zero.")
                            else:
                                update_trade(t["id"], status="OPEN", actual_entry=float(actual_fill), units=float(actual_units), opened_at=datetime.now(timezone.utc).isoformat(), notes=actual_notes)
                                st.success("Trade marked OPEN. No order was sent to OANDA.")
                                st.rerun()
                elif t["status"] == "OPEN":
                    with st.form(f"close_trade_form_{t['id']}"):
                        exit_default = float(quote_for_trade(t["pair"], t["direction"], quote)) if quote and "error" not in quote else float(t["actual_entry"] or t["planned_entry"])
                        close_price = st.number_input("Exit price when closing", min_value=0.000001, value=exit_default, format="%.6f", key=f"exit_{t['id']}")
                        close_submit = st.form_submit_button("Close and journal this trade")
                        if close_submit:
                            update_trade(t["id"], status="CLOSED", exit_price=float(close_price), closed_at=datetime.now(timezone.utc).isoformat())
                            st.success("Trade closed in the journal. No order was sent to OANDA.")
                            st.rerun()
                if st.button("Delete saved record", key=f"delete_trade_{t['id']}"):
                    delete_trade(t["id"])
                    st.rerun()

        closed = [t for t in trades if t["status"] == "CLOSED" and t["actual_entry"] is not None and t["exit_price"] is not None and float(t["units"]) > 0]
        if closed:
            journal_rows = []
            for t in closed:
                pnl = (float(t["exit_price"]) - float(t["actual_entry"])) * float(t["units"]) * (1 if t["direction"] == "BUY" else -1)
                ccy = "USD" if t["pair"] == "XAU/USD" else t["pair"].split("/")[1]
                journal_rows.append({"ID":t["id"], "Instrument":t["pair"], "Direction":t["direction"], "Units":t["units"], "Entry":t["actual_entry"], "Exit":t["exit_price"], "P/L":round(pnl,2), "P/L currency":ccy, "Source":t["source"], "Notes":t["notes"]})
            st.subheader("Closed-trade journal")
            st.dataframe(pd.DataFrame(journal_rows), width="stretch", hide_index=True)
            csv_journal = pd.DataFrame(journal_rows).to_csv(index=False).encode("utf-8")
            st.download_button("Download trade journal CSV", csv_journal, file_name="forex_trade_journal.csv", mime="text/csv")


st.divider()
st.markdown("""
<div class="note">
<b>Important:</b> The A/B/C/D grade is a setup-strength score, not a win probability. Forex is leveraged and can lose more quickly than expected.
The scanner does not yet account for your broker's exact spread, swaps, commissions, execution slippage, or all scheduled economic releases.
Market prices and spreads are specific to OANDA and may differ from other brokers. Check the selected account environment and confirm prices before trading.
The scanner reads OANDA market data only; it does not place, modify or close orders.
</div>
""", unsafe_allow_html=True)
