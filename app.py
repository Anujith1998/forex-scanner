from __future__ import annotations

from datetime import datetime, timezone, timedelta, time as clock_time
from zoneinfo import ZoneInfo
import time
import json
import os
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

st.markdown("""
<div class="hero">
  <h1>💱 FOREX SCANNER PRO</h1>
  <p>Intraday + swing setups · Live-feed API connection · Technical ranking · $500 USD risk controls</p>
</div>
""", unsafe_allow_html=True)

# API credentials are saved outside the project folder so they are not accidentally
# committed with app.py. When the optional `keyring` package is installed, credentials
# use the operating-system credential store; otherwise a user-profile JSON file is used.
CREDENTIAL_DIR = Path.home() / ".forex_scanner_pro"
CREDENTIAL_FILE = CREDENTIAL_DIR / "credentials.json"
KEYRING_SERVICE = "ForexScannerPro"


def _read_local_credentials() -> dict:
    try:
        if CREDENTIAL_FILE.exists():
            data = json.loads(CREDENTIAL_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}
    return {}


def get_saved_credential(name: str) -> str:
    try:
        import keyring  # Optional dependency; uses Windows Credential Manager / OS keychain.
        value = keyring.get_password(KEYRING_SERVICE, name)
        if value:
            return value.strip()
    except Exception:
        pass
    return str(_read_local_credentials().get(name, "")).strip()


def save_credential(name: str, value: str) -> str:
    value = str(value).strip()
    if not value:
        raise ValueError("Enter an API key before saving.")
    try:
        import keyring
        keyring.set_password(KEYRING_SERVICE, name, value)
        if keyring.get_password(KEYRING_SERVICE, name) == value:
            return "operating-system credential store"
    except Exception:
        pass
    CREDENTIAL_DIR.mkdir(parents=True, exist_ok=True)
    data = _read_local_credentials()
    data[name] = value
    temporary = CREDENTIAL_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        pass
    temporary.replace(CREDENTIAL_FILE)
    try:
        os.chmod(CREDENTIAL_FILE, 0o600)
    except OSError:
        pass
    return "local user-profile file (not encrypted; keep your computer account protected)"


def delete_credential(name: str) -> None:
    try:
        import keyring
        keyring.delete_password(KEYRING_SERVICE, name)
    except Exception:
        pass
    data = _read_local_credentials()
    if name in data:
        data.pop(name, None)
        if data:
            CREDENTIAL_DIR.mkdir(parents=True, exist_ok=True)
            CREDENTIAL_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
            try:
                os.chmod(CREDENTIAL_FILE, 0o600)
            except OSError:
                pass
        else:
            try:
                CREDENTIAL_FILE.unlink(missing_ok=True)
            except OSError:
                pass


def forget_oanda_key():
    delete_credential("oanda_token")
    st.session_state["oanda_token"] = ""


def forget_narwhal_key():
    delete_credential("narwhal_api_key")
    st.session_state["narwhal_api_key"] = ""


def _streamlit_secret(name: str) -> str:
    try:
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def oanda_token_value():
    typed = st.session_state.get("oanda_token", "").strip()
    return (typed or os.getenv("OANDA_ACCESS_TOKEN", "").strip()
            or _streamlit_secret("OANDA_ACCESS_TOKEN")
            or get_saved_credential("oanda_token"))


def narwhal_token_value():
    typed = st.session_state.get("narwhal_api_key", "").strip()
    return (typed or os.getenv("NARWHAL_API_KEY", "").strip()
            or _streamlit_secret("NARWHAL_API_KEY")
            or get_saved_credential("narwhal_api_key"))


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


def pip_size(pair: str) -> float:
    if pair == "XAU/USD":
        return 0.01  # $0.01 price increment for display; broker contract sizing is separate.
    return 0.01 if pair.endswith("JPY") else 0.0001

def fmt_price(pair: str, value: float) -> str:
    if pair == "XAU/USD":
        return f"{value:.2f}"
    return f"{value:.3f}" if pair.endswith("JPY") else f"{value:.5f}"

@st.cache_data(ttl=60, show_spinner=False)
def fetch_candles(pair: str, interval: str, token: str, environment: str, outputsize: int = 300):
    """Fetch completed OANDA candles; indicator calculations remain provider-independent."""
    account_id = get_oanda_account_id(token, environment)
    instrument = pair.replace("/", "_")
    granularity = {"15min": "M15", "1day": "D"}.get(interval)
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
    return df.sort_values("datetime").set_index("datetime")


def indicators(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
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
    ema12 = d.close.ewm(span=12, adjust=False).mean()
    ema26 = d.close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIGNAL"] = d.MACD.ewm(span=9, adjust=False).mean()
    prev = d.close.shift(1)
    tr = pd.concat([
        d.high - d.low,
        (d.high - prev).abs(),
        (d.low - prev).abs()
    ], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d["PRIOR20_HIGH"] = d.high.shift(1).rolling(20).max()
    d["PRIOR20_LOW"] = d.low.shift(1).rolling(20).min()
    return d.dropna()

def analyze(pair: str, raw: pd.DataFrame, timeframe: str):
    if len(raw) < 210:
        return None
    d = indicators(raw)
    if len(d) < 3:
        return None
    row, prev = d.iloc[-1], d.iloc[-2]
    price = float(row.close)
    atr = float(row.ATR)
    rsi = float(row.RSI)
    uptrend = price > row.EMA50 > row.EMA200 and row.EMA20 > row.EMA50
    downtrend = price < row.EMA50 < row.EMA200 and row.EMA20 < row.EMA50
    bullish_momentum = row.MACD > row.MACD_SIGNAL
    bearish_momentum = row.MACD < row.MACD_SIGNAL

    near_ema_long = price >= row.EMA20 * 0.997 and price <= row.EMA20 * 1.006
    near_ema_short = price <= row.EMA20 * 1.003 and price >= row.EMA20 * 0.994
    breakout_long = price > row.PRIOR20_HIGH
    breakout_short = price < row.PRIOR20_LOW

    long_setup = uptrend and 48 <= rsi <= 68 and bullish_momentum and (near_ema_long or breakout_long)
    short_setup = downtrend and 32 <= rsi <= 52 and bearish_momentum and (near_ema_short or breakout_short)

    score_buy = 0
    score_sell = 0
    if uptrend: score_buy += 30
    if downtrend: score_sell += 30
    if 50 <= rsi <= 65: score_buy += 20
    elif 45 <= rsi <= 70: score_buy += 10
    if 35 <= rsi <= 50: score_sell += 20
    elif 30 <= rsi <= 55: score_sell += 10
    if bullish_momentum: score_buy += 15
    if bearish_momentum: score_sell += 15
    if near_ema_long: score_buy += 15
    if near_ema_short: score_sell += 15
    if breakout_long: score_buy += 20
    if breakout_short: score_sell += 20
    if atr / price < 0.012: 
        score_buy += 5
        score_sell += 5

    # Keep displayed scores on a true 0–100 scale.
    score_buy = min(100, score_buy)
    score_sell = min(100, score_sell)
    direction = "WAIT"
    score = max(score_buy, score_sell)
    setup = "No confirmed setup"
    if long_setup:
        direction, score, setup = "BUY", score_buy, "Price pulled back during an upward trend" if near_ema_long else "Price moved above recent highs"
    elif short_setup:
        direction, score, setup = "SELL", score_sell, "Price pulled back during a downward trend" if near_ema_short else "Price moved below recent lows"
    elif uptrend:
        setup = "Price is generally rising — waiting for a good entry"
    elif downtrend:
        setup = "Price is generally falling — waiting for a good entry"

    grade = "A" if direction != "WAIT" and score >= 80 else (
        "B" if score >= 60 else ("C" if score >= 40 else "D")
    )
    stop_dist = 1.5 * atr
    if direction == "BUY":
        entry, stop = price, price - stop_dist
        target1, target2, target3 = price + 2*stop_dist, price + 3*stop_dist, price + 4*stop_dist
    elif direction == "SELL":
        entry, stop = price, price + stop_dist
        target1, target2, target3 = price - 2*stop_dist, price - 3*stop_dist, price - 4*stop_dist
    else:
        entry = stop = target1 = target2 = target3 = np.nan

    ps = pip_size(pair)
    return {
        "Pair": pair, "Signal": direction, "Grade": grade, "Score": int(score),
        "Setup": setup, "Price": price, "Pressure": rsi, "Typical_move_pips": atr/ps,
        "Entry": entry, "Stop": stop, "Target_1": target1, "Target_2": target2, "Target_3": target3,
        "Risk_pips": stop_dist/ps, "Time": d.index[-1],
        "Chart": d[["close", "EMA20", "EMA50", "EMA200"]].tail(120),
        "Raw": raw.tail(300).copy(),
    }

@st.cache_data(ttl=120, show_spinner=False)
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

    # Rolling-origin validation: each forecast is generated from past candles only.
    # Trend direction is inferred from a 20-candle least-squares slope.
    closes = raw.close.astype(float).to_numpy()
    eval_horizon = min(horizon, 12)
    start = max(210, len(closes) - 150)
    predictions, actuals, abs_errors = [], [], []
    x = np.arange(20, dtype=float)
    for idx in range(start, len(closes) - eval_horizon, 2):
        window = closes[idx - 20:idx]
        if len(window) != 20 or not np.isfinite(window).all():
            continue
        slope = float(np.polyfit(x, window, 1)[0])
        future_return = float(closes[idx + eval_horizon] - closes[idx])
        if abs(future_return) <= 1e-12:
            continue
        predictions.append(1 if slope > 0 else -1 if slope < 0 else 0)
        actuals.append(1 if future_return > 0 else -1)
        abs_errors.append(abs(future_return))

    valid = [(a, b) for a, b in zip(predictions, actuals) if a != 0]
    hit_rate = (sum(a == b for a, b in valid) / len(valid) * 100) if valid else None
    return {
        "price": price, "atr": atr, "drift": drift, "center": center,
        "upper": upper, "lower": lower, "horizon": horizon,
        "hit_rate": hit_rate, "samples": len(valid),
        "eval_horizon": eval_horizon,
        "mean_abs_move": float(np.mean(abs_errors)) if abs_errors else None,
        "history": d.tail(120),
    }


def build_projection_chart(raw: pd.DataFrame, forecast: dict, pair: str, interval: str, trade_plan: dict | None = None):
    """Show price history, forecast scenarios and the selected trade's actual plan levels."""
    hist = raw.tail(100).copy()
    ind = indicators(hist)
    last_time = hist.index[-1]
    step = timedelta(minutes=15) if interval == "15min" else timedelta(days=1)
    future_times = [last_time + step * i for i in range(1, forecast["horizon"] + 1)]
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=hist.index, open=hist.open, high=hist.high, low=hist.low, close=hist.close,
        name="OANDA candles", increasing_line_color="#16a34a", decreasing_line_color="#ef4444"
    ))
    if len(ind):
        fig.add_trace(go.Scatter(x=ind.index, y=ind.EMA20, name="EMA 20", line=dict(color="#f59e0b", width=1.3)))
        fig.add_trace(go.Scatter(x=ind.index, y=ind.EMA50, name="EMA 50", line=dict(color="#8b5cf6", width=1.3)))

    start_x = [last_time] + future_times
    center_y = [forecast["price"]] + list(forecast["center"])
    upper_y = [forecast["price"]] + list(forecast["upper"])
    lower_y = [forecast["price"]] + list(forecast["lower"])
    fig.add_trace(go.Scatter(x=start_x, y=upper_y, mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip", name="Upper scenario"))
    fig.add_trace(go.Scatter(x=start_x, y=lower_y, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(59,130,246,0.16)",
                             name="Forecast range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=start_x, y=center_y, mode="lines+markers",
                             name="Central projection",
                             line=dict(color="#38bdf8", width=3, dash="dash"), marker=dict(size=5)))
    fig.add_hline(y=forecast["price"], line_dash="dot", line_color="#9ca3af",
                  annotation_text="Last completed close", annotation_position="top left")

    # Mark recent 20-candle support and resistance, excluding the current candle.
    sr = hist.iloc[:-1].tail(20)
    if not sr.empty:
        support = float(sr["low"].min())
        resistance = float(sr["high"].max())
        fig.add_hline(y=support, line_dash="dot", line_color="#a78bfa", opacity=0.8,
                      annotation_text=f"Support · {fmt_price(pair, support)}", annotation_position="bottom left")
        fig.add_hline(y=resistance, line_dash="dot", line_color="#a78bfa", opacity=0.8,
                      annotation_text=f"Resistance · {fmt_price(pair, resistance)}", annotation_position="top left")

    # Overlay actionable levels for the selected BUY/SELL candidate.
    signal = "WAIT"
    if trade_plan:
        signal = str(trade_plan.get("Signal", "WAIT"))
        level_specs = [
            ("Entry", "Entry", "#facc15", "solid"),
            ("Stop", "Stop loss", "#fb7185", "dash"),
            ("Target_1", "TP1", "#4ade80", "dash"),
            ("Target_2", "TP2", "#22c55e", "dash"),
            ("Target_3", "TP3", "#16a34a", "dash"),
        ]
        for key, label, line_color, dash in level_specs:
            value = trade_plan.get(key)
            try:
                level = float(value)
            except (TypeError, ValueError):
                continue
            if np.isfinite(level):
                fig.add_hline(y=level, line_dash=dash, line_color=line_color, line_width=1.8,
                              annotation_text=f"{label} · {fmt_price(pair, level)}",
                              annotation_position="right")

    title_suffix = f"{signal} trade plan" if signal in {"BUY", "SELL"} else "market scenario"
    fig.update_layout(
        title=f"{pair} · {title_suffix} + {forecast['horizon']}-candle projection",
        height=700, template="plotly_dark", xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=145, t=85, b=20),
        yaxis_title="Price", hovermode="x unified",
        xaxis_title="OANDA completed candles → projected candles",
    )
    return fig


def scan_pairs(pairs, interval, token, environment, timeframe):
    output, errors = [], []
    progress = st.progress(0, text="Connecting to market data…")
    status = st.empty()
    for i, pair in enumerate(pairs, 1):
        status.write(f"Fetching {pair} ({i}/{len(pairs)}) from OANDA…")
        try:
            candles = fetch_candles(pair, interval, token, environment)
            item = analyze(pair, candles, timeframe)
            if item:
                output.append(item)
            else:
                errors.append(f"{pair}: not enough candle history returned")
        except Exception as exc:
            errors.append(f"{pair}: {exc}")
        progress.progress(i / len(pairs), text=f"Analysed {i}/{len(pairs)} pairs")
    progress.empty()
    status.empty()
    output.sort(key=lambda x: (x["Signal"] != "WAIT", x["Score"]), reverse=True)
    return output, errors

# Narwhal calendar: currency codes mapped to Narwhal's ISO alpha-3 country filters.
CURRENCY_COUNTRY = {
    "USD": "USA", "CAD": "CAN", "GBP": "GBR", "EUR": "EMU",
    "JPY": "JPN", "CHF": "CHE", "AUD": "AUS", "NZD": "NZL",
}
ALL_CALENDAR_COUNTRIES = tuple(sorted(set(CURRENCY_COUNTRY.values())))
GOLD_INSTRUMENT = "XAU/USD"
LOCAL_TZ = ZoneInfo("America/Toronto")


@st.cache_data(ttl=600, show_spinner=False)
def fetch_narwhal_calendar(api_key: str, countries: tuple, start_date: str, end_date: str):
    """Fetch one shared calendar snapshot; the same cached payload serves all scan tabs."""
    url = "https://api.narwhalapi.com/v1/economics/calendar"
    params = [("countries", country) for country in countries]
    params.extend([("start_date", start_date), ("end_date", end_date), ("limit", "100")])
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
    releases = []
    cursor = None
    for _ in range(3):  # Normally one request; page only if the API reports more results.
        page_params = list(params)
        if cursor:
            page_params.append(("cursor", cursor))
        response = requests.get(url, headers=headers, params=page_params, timeout=20)
        if response.status_code == 401:
            raise RuntimeError("Narwhal rejected this API key (401). Check or replace the saved key.")
        if response.status_code == 402:
            raise RuntimeError("Narwhal account has no remaining API credit (402). Check its dashboard.")
        if response.status_code == 429:
            raise RuntimeError("Narwhal rate limit reached (429). Wait before refreshing the calendar.")
        if not response.ok:
            raise RuntimeError(f"Narwhal calendar request failed ({response.status_code}): {response.text[:300]}")
        payload = response.json()
        releases.extend(payload.get("releases", []))
        cursor = payload.get("next_cursor")
        if not cursor:
            break
    return releases


def currencies_for_instrument(instrument: str) -> set:
    if instrument == GOLD_INSTRUMENT:
        return {"USD"}
    return set(instrument.split("/"))


def relevant_releases(instrument: str, releases: list) -> list:
    countries = {CURRENCY_COUNTRY[c] for c in currencies_for_instrument(instrument) if c in CURRENCY_COUNTRY}
    selected = [r for r in releases if r.get("country") in countries and r.get("status") != "cancelled"]
    def sort_key(release):
        if release.get("at"):
            try:
                return pd.Timestamp(release["at"]).timestamp()
            except Exception:
                pass
        between = release.get("between") or []
        date_value = release.get("date") or (between[0] if between else None) or release.get("by") or "9999-12-31"
        try:
            return pd.Timestamp(date_value).timestamp()
        except Exception:
            return float("inf")
    return sorted(selected, key=sort_key)


def release_local_time(release: dict) -> str:
    if release.get("at"):
        try:
            when = pd.Timestamp(release["at"]).to_pydatetime()
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return when.astimezone(LOCAL_TZ).strftime("%b %d · %I:%M %p %Z")
        except Exception:
            return str(release.get("at"))
    if release.get("date"):
        return f"{release['date']} · time not supplied"
    if release.get("between"):
        span = release["between"]
        return f"Date window: {span[0]} to {span[-1]} · exact day/time not supplied"
    if release.get("by"):
        return f"Deadline: by {release['by']} · exact time not supplied"
    return "Publisher has not supplied a date/time"


def event_minutes_from_now(release: dict):
    if not release.get("at"):
        return None
    try:
        event_time = pd.Timestamp(release["at"]).to_pydatetime()
        if event_time.tzinfo is None:
            event_time = event_time.replace(tzinfo=timezone.utc)
        return (event_time - datetime.now(timezone.utc)).total_seconds() / 60
    except Exception:
        return None


def release_importance(release: dict) -> str:
    supplied = str(release.get("importance", "")).lower()
    if supplied in {"high", "medium", "low"}:
        return supplied
    # Fallback based on Narwhal's documented topic-to-importance rules.
    topic = str(release.get("topic", "")).lower()
    high_topics = {"policy_rate", "consumer_prices", "gdp", "labour_force", "employment"}
    medium_topics = {
        "producer_prices", "jobless_claims", "wages", "industrial_production",
        "manufacturing", "services", "retail_sales", "merchandise_trade",
        "balance_of_payments", "consumer_confidence", "business_confidence", "policy_minutes"
    }
    if topic in high_topics:
        return "high"
    if topic in medium_topics:
        return "medium"
    return "low"


def event_countdown_text(release: dict) -> str:
    minutes = event_minutes_from_now(release)
    if minutes is None:
        return ""
    if minutes >= 0:
        total = int(minutes)
        if total >= 1440:
            return f"in {total // 1440}d {(total % 1440) // 60}h"
        if total >= 60:
            return f"in {total // 60}h {total % 60}m"
        return f"in {total}m"
    elapsed = int(abs(minutes))
    if elapsed >= 60:
        return f"released {elapsed // 60}h {elapsed % 60}m ago"
    return f"released {elapsed}m ago"


def event_values_text(release: dict) -> str:
    values = release.get("values") or []
    parts = []
    for value in values[:2]:
        fields = []
        for key, label in (("actual", "Actual"), ("consensus", "Forecast"), ("previous", "Previous")):
            if value.get(key) is not None:
                fields.append(f"{label}: {value[key]}")
        if fields:
            parts.append(" · ".join(fields))
    return " | ".join(parts)


def pair_news_status(instrument: str, releases: list) -> tuple[str, list]:
    matched = relevant_releases(instrument, releases)
    now_window = []
    for item in matched:
        minutes = event_minutes_from_now(item)
        importance = release_importance(item)
        if minutes is None:
            continue
        # Short caution windows around scheduled releases; this is a risk flag, not a direction call.
        before, after = (45, 15) if importance == "high" else (20, 10) if importance == "medium" else (0, 0)
        if -after <= minutes <= before:
            now_window.append(item)
    if now_window:
        high = any(release_importance(x) == "high" for x in now_window)
        return ("HIGH-IMPACT EVENT WINDOW" if high else "EVENT WINDOW", now_window)
    today = datetime.now(timezone.utc).date().isoformat()
    high_today_no_time = [x for x in matched if release_importance(x) == "high"
                          and x.get("date") == today and not x.get("at")]
    if high_today_no_time:
        return ("High-impact release today (publisher did not supply a time)", high_today_no_time[:3])
    high_upcoming = [x for x in matched if release_importance(x) == "high"
                     and event_minutes_from_now(x) is not None and event_minutes_from_now(x) > 0]
    if high_upcoming:
        return ("High-impact event upcoming", high_upcoming[:3])
    return ("No immediate high-impact event identified", [])


def render_pair_news(instrument: str, api_key: str, releases: list | None = None):
    st.markdown(f"**Economic news affecting {instrument}**")
    if not api_key:
        st.info("Add and save your Narwhal API key in the sidebar to show economic-calendar events.")
        return
    if releases is None:
        try:
            today = datetime.now(timezone.utc).date()
            releases = fetch_narwhal_calendar(
                api_key, ALL_CALENDAR_COUNTRIES,
                today.isoformat(), (today + timedelta(days=14)).isoformat()
            )
        except Exception as exc:
            st.warning(f"Economic calendar unavailable: {exc}")
            return
    matched = relevant_releases(instrument, releases)
    status, caution_events = pair_news_status(instrument, releases)
    if caution_events:
        labels = ", ".join(f"{x.get('name', 'Economic release')} ({release_importance(x)})" for x in caution_events[:2])
        st.warning(f"{status}: {labels}. Consider avoiding a fresh entry until volatility settles.")
    else:
        st.caption(status)
    if not matched:
        st.caption("No matching releases were returned for this instrument in the current 14-day calendar window.")
        return
    shown = 0
    for release in matched:
        mins = event_minutes_from_now(release)
        # Keep upcoming events and very recent published events visible; do not invent times for date-only records.
        if mins is not None and mins < -30 and release.get("status") != "published":
            continue
        if release.get("date") and release.get("date") < datetime.now(timezone.utc).date().isoformat():
            continue
        importance = release_importance(release).upper()
        basis = " · indicative date" if release.get("date_basis") == "indicative" else ""
        details = event_values_text(release)
        countdown = event_countdown_text(release)
        countdown_label = f" · {countdown}" if countdown else ""
        title = f"{importance} · {release.get('name', 'Economic release')} · {release_local_time(release)}{countdown_label}{basis}"
        st.write(title)
        if details:
            st.caption(details)
        if release.get("notice"):
            st.caption(str(release["notice"]))
        shown += 1
        if shown >= 6:
            break
    if shown == 0:
        st.caption("No upcoming timed releases in the current calendar window. Date-only notices may still appear above when scheduled for today.")


@st.cache_data(ttl=60, show_spinner=False)
def fetch_quote_to_usd(token: str, environment: str, quote_currency: str) -> float:
    """Return USD value of one unit of quote currency using OANDA pricing."""
    if quote_currency == "USD":
        return 1.0
    account_id = get_oanda_account_id(token, environment)
    candidates = [f"{quote_currency}_USD", f"USD_{quote_currency}"]
    response = requests.get(
        f"{oanda_base_url(environment)}/v3/accounts/{account_id}/pricing",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        params={"instruments": ",".join(candidates)}, timeout=15
    )
    if not response.ok:
        raise RuntimeError(f"OANDA conversion-rate lookup failed ({response.status_code}).")
    prices = response.json().get("prices", [])
    mids = {}
    for price in prices:
        instrument = price.get("instrument", "").replace("_", "/")
        try:
            bid = float(price.get("bids", [{}])[0].get("price"))
            ask = float(price.get("asks", [{}])[0].get("price"))
            mids[instrument] = (bid + ask) / 2
        except Exception:
            continue
    direct = f"{quote_currency}/USD"
    inverse = f"USD/{quote_currency}"
    if direct in mids and mids[direct] > 0:
        return mids[direct]
    if inverse in mids and mids[inverse] > 0:
        return 1.0 / mids[inverse]
    raise RuntimeError(f"OANDA did not return a conversion quote for {quote_currency}/USD.")


def estimate_position_size(instrument: str, entry: float, stop: float, risk_cash: float,
                           token: str, environment: str):
    if instrument == GOLD_INSTRUMENT:
        raise RuntimeError("Gold contract/units can differ by broker account. Use the USD risk amount and confirm XAU/USD unit specifications in OANDA before sizing.")
    quote_currency = instrument.split("/")[1]
    quote_to_usd = fetch_quote_to_usd(token, environment, quote_currency)
    loss_per_unit_usd = abs(entry - stop) * quote_to_usd
    if loss_per_unit_usd <= 0:
        raise RuntimeError("Stop distance is not valid.")
    units = risk_cash / loss_per_unit_usd
    return units, units / 100000.0


def estimated_duration_text(item: dict, interval: str) -> str:
    distance = abs(float(item["Target_1"]) - float(item["Entry"]))
    usual_move = float(item["Typical_move_pips"]) * pip_size(item["Pair"])
    if distance <= 0 or usual_move <= 0:
        return "Unavailable"
    # Planning convention: assume only 25–75% of typical candle movement is progress toward target.
    middle_bars = distance / (usual_move * 0.50)
    minutes_per_candle = 15 if interval == "15min" else 1440
    total_minutes = middle_bars * minutes_per_candle
    if interval == "1day":
        return f"about {middle_bars:.1f} trading days (middle scenario)"
    if total_minutes < 60:
        return f"about {total_minutes:.0f} minutes (middle scenario)"
    return f"about {total_minutes / 60:.1f} trading hours (middle scenario)"


with st.sidebar:
    st.header("Scanner controls")
    st.caption("Market data provider: OANDA v20 · Economic calendar: Narwhal API")
    st.selectbox("OANDA environment", ["practice", "live"], index=1,
                 format_func=lambda x: "Practice / demo" if x == "practice" else "Live account",
                 key="oanda_environment",
                 help="The scanner reads market data only. It does not place orders.")
    st.text_input("OANDA API access token", type="password", key="oanda_token",
                  help="Paste your OANDA personal access token. Save it below to reuse it after restarting.")
    token = oanda_token_value()
    environment = oanda_environment_value()
    save_col, delete_col = st.columns(2)
    with save_col:
        if st.button("Save OANDA key", use_container_width=True, key="save_oanda_key"):
            try:
                location = save_credential("oanda_token", st.session_state.get("oanda_token", ""))
                st.success(f"OANDA key saved in your {location}.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with delete_col:
        st.button("Forget OANDA", use_container_width=True, key="delete_oanda_key", on_click=forget_oanda_key)
    if token:
        st.caption("OANDA key available · account ID detected automatically")
    else:
        st.caption("Enter and save your OANDA live-account API token to enable market-data scans.")

    st.divider()
    st.subheader("Economic calendar")
    st.text_input("Narwhal API key", type="password", key="narwhal_api_key",
                  help="Enter once and save. The scanner uses it for scheduled economic releases.")
    narwhal_key = narwhal_token_value()
    nsave, ndelete = st.columns(2)
    with nsave:
        if st.button("Save news key", use_container_width=True, key="save_narwhal_key"):
            try:
                location = save_credential("narwhal_api_key", st.session_state.get("narwhal_api_key", ""))
                st.success(f"Narwhal key saved in your {location}.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    with ndelete:
        st.button("Forget news key", use_container_width=True, key="delete_narwhal_key", on_click=forget_narwhal_key)
    st.caption("Narwhal calendar is cached for 10 minutes and shared across all scan sections.")

    st.divider()
    capital = st.number_input("Account capital (USD)", min_value=50.0, max_value=1000000.0,
                              value=500.0, step=50.0)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)
    risk_cash = capital * risk_pct / 100
    st.metric("Planned risk per trade", f"${risk_cash:.2f}")
    pair_count = st.selectbox("Forex scan universe", [6, 12, 28], index=0,
                              format_func=lambda x: f"{x} major pairs" if x == 6 else ("12 liquid pairs" if x == 12 else "28 major + cross pairs"))
    selected_pairs = PAIRS[:pair_count]
    st.caption("Manual scans only. OANDA candles are cached for 60 seconds.")
    st.divider()
    st.caption("Saved keys stay on this computer. The app uses the OS credential store when available; otherwise it uses a local user-profile file that is not encrypted. Do not share or sync that file.")


tab_fx_intra, tab_fx_swing, tab_gold_intra, tab_gold_swing = st.tabs([
    "⚡ Forex Intraday", "📈 Forex Swing", "🥇 Gold Intraday", "🥇 Gold Swing"
])


def show_scan(tab, label: str, interval: str, pairs: list, state_id: str):
    with tab:
        st.subheader(label)
        interval_label = "15-minute candles" if interval == "15min" else "daily candles"
        asset_label = "XAU/USD" if pairs == [GOLD_INSTRUMENT] else "forex pairs"
        st.caption(f"{asset_label} · {interval_label} · OANDA completed candles · economic news, risk sizing and trade-duration estimates are integrated below.")
        with st.expander("Technical terms explained in simple language"):
            st.markdown("""
            - **RSI:** A 0–100 gauge of recent buying versus selling pressure.
            - **ATR:** Typical candle movement; it measures volatility, not direction.
            - **EMA:** Smoothed average-price lines used to assess short- and long-term trend.
            - **MACD:** A momentum comparison between faster and slower price averages.
            - **Stop-loss:** The planned level used to limit a trade loss.
            - **Targets:** Planned profit-taking levels; none is guaranteed to be reached.
            - **A/B/C/D grade:** How strongly the scanner's rules agree. It is not a win probability.
            """)
        if not token:
            st.warning("Add your OANDA API token in the sidebar to scan the market.")
            return
        c1, c2 = st.columns([1, 3])
        with c1:
            run_scan = st.button(f"Scan {label}", type="primary", key=f"scan_{state_id}", use_container_width=True)
        with c2:
            st.caption("Manual scan only. No background polling and no automatic orders.")
        state_key = f"results_{state_id}"
        errors_key = f"errors_{state_id}"
        if run_scan:
            fetch_candles.clear()
            with st.spinner("Fetching OANDA candles and calculating setups…"):
                results, errors = scan_pairs(pairs, interval, token, environment, label)
            st.session_state[state_key] = results
            st.session_state[errors_key] = errors
            st.session_state[f"time_{state_id}"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        results = st.session_state.get(state_key, [])
        errors = st.session_state.get(errors_key, [])
        if not results:
            if errors:
                st.warning("No results were produced. Check the OANDA API key, environment and instrument availability.")
                with st.expander(f"Provider messages ({len(errors)})"):
                    for error in errors:
                        st.write("• " + error)
            else:
                st.info("Press the scan button to generate current setups.")
            if narwhal_key:
                with st.expander("Economic calendar for this section", expanded=False):
                    try:
                        today = datetime.now(timezone.utc).date()
                        releases = fetch_narwhal_calendar(narwhal_key, ALL_CALENDAR_COUNTRIES, today.isoformat(), (today + timedelta(days=14)).isoformat())
                        render_pair_news(GOLD_INSTRUMENT if pairs == [GOLD_INSTRUMENT] else pairs[0], narwhal_key, releases)
                    except Exception as exc:
                        st.warning(f"Economic calendar unavailable: {exc}")
            return

        stamp = st.session_state.get(f"time_{state_id}", "")
        actionable = [x for x in results if x["Signal"] != "WAIT"]
        buys = sum(x["Signal"] == "BUY" for x in results)
        sells = sum(x["Signal"] == "SELL" for x in results)
        top_quality = sum(x["Grade"] == "A" and x["Signal"] != "WAIT" for x in results)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Instruments analysed", len(results))
        m2.metric("BUY setups", buys)
        m3.metric("SELL setups", sells)
        m4.metric("A-grade setups", top_quality)
        st.caption(f"Last scan: {stamp}")
        if not actionable:
            st.warning("No confirmed entry setup passed all scanner rules. Do not force a trade.")
        elif top_quality:
            st.success(f"{top_quality} A-grade setup(s) matched the scanner rules. Check event risk, spread and live price before considering an entry.")
        else:
            st.info("Possible setups appeared, but none met the scanner's A-grade rules.")

        releases = []
        calendar_error = None
        if narwhal_key:
            try:
                today = datetime.now(timezone.utc).date()
                releases = fetch_narwhal_calendar(narwhal_key, ALL_CALENDAR_COUNTRIES,
                                                  today.isoformat(), (today + timedelta(days=14)).isoformat())
            except Exception as exc:
                calendar_error = str(exc)

        st.subheader("Top trade candidates")
        top_picks = actionable[:3]
        if not top_picks:
            st.caption("No BUY or SELL candidates are confirmed right now. The news panel below still shows relevant scheduled events.")
        for rank, item in enumerate(top_picks, start=1):
            with st.container():
                left, right = st.columns([1.2, 1])
                with left:
                    signal_colour = "good" if item["Signal"] == "BUY" else "bad"
                    st.markdown(f"### #{rank} {item['Pair']} · <span class='{signal_colour}'>{item['Signal']}</span>", unsafe_allow_html=True)
                    st.markdown(f"**{item['Grade']} grade · {item['Score']}/100 rule-match score**")
                    st.write(item["Setup"])
                    st.write(f"Entry: `{fmt_price(item['Pair'], item['Entry'])}`  ·  Stop: `{fmt_price(item['Pair'], item['Stop'])}`")
                    st.write(f"TP1: `{fmt_price(item['Pair'], item['Target_1'])}`  ·  TP2: `{fmt_price(item['Pair'], item['Target_2'])}`  ·  TP3: `{fmt_price(item['Pair'], item['Target_3'])}`")
                    unit_word = "price points" if item["Pair"] == GOLD_INSTRUMENT else "pips"
                    st.caption(f"Stop distance: {item['Risk_pips']:.1f} {unit_word} · Typical candle movement: {item['Typical_move_pips']:.1f} {unit_word}")
                    st.caption(f"RSI: {item['Pressure']:.1f}/100 · Expected TP1 timing: {estimated_duration_text(item, interval)}. This is a planning estimate, not a forecast.")
                    planned_risk = capital * risk_pct / 100
                    try:
                        units, lots = estimate_position_size(item["Pair"], float(item["Entry"]), float(item["Stop"]), planned_risk, token, environment)
                        st.metric("Indicative position size", f"{units:,.0f} units", f"about {lots:.3f} standard lots")
                        st.caption(f"Designed around ${planned_risk:.2f} planned risk ({risk_pct:.2f}% of ${capital:,.2f}). Actual loss may differ due to spread, slippage and conversion changes.")
                    except Exception as exc:
                        st.info(f"Position sizing: {exc}")
                    if narwhal_key and not calendar_error:
                        news_status, _events = pair_news_status(item["Pair"], releases)
                        if news_status == "HIGH-IMPACT EVENT WINDOW":
                            st.warning(news_status)
                        elif news_status == "EVENT WINDOW":
                            st.warning(news_status)
                        else:
                            st.caption(f"News check: {news_status}")
                    elif calendar_error:
                        st.caption(f"News check unavailable: {calendar_error}")
                    else:
                        st.caption("News check: add a Narwhal API key in the sidebar.")
                with right:
                    with st.expander("Economic events affecting this trade", expanded=False):
                        if calendar_error:
                            st.warning(calendar_error)
                        else:
                            render_pair_news(item["Pair"], narwhal_key, releases)
                    with st.expander("Prediction chart and model validation", expanded=(rank == 1)):
                        try:
                            forecast = projection_model(item["Raw"], horizon=12)
                            pfig = build_projection_chart(item["Raw"], forecast, item["Pair"], interval, trade_plan=item)
                            st.plotly_chart(pfig, use_container_width=True, key=f"projection_{state_id}_{rank}_{item['Pair']}")
                            pm1, pm2, pm3 = st.columns(3)
                            pm1.metric("Central scenario", "UP" if forecast["center"][-1] > forecast["price"] else ("DOWN" if forecast["center"][-1] < forecast["price"] else "FLAT"))
                            pm2.metric("Historical direction hit rate", f"{forecast['hit_rate']:.1f}%" if forecast["hit_rate"] is not None else "Insufficient sample")
                            pm3.metric("Validation forecasts", forecast["samples"])
                            move_units = abs(float(forecast["center"][-1]) - forecast["price"]) / pip_size(item["Pair"])
                            st.caption(f"Central scenario move: approximately {move_units:.1f} {unit_word} over {forecast['horizon']} candles. This is a statistical scenario, not a probability of profit.")
                        except Exception as exc:
                            st.warning(f"Prediction chart unavailable: {exc}")

        rows = []
        for result in results:
            rows.append({k: result[k] for k in ["Pair", "Signal", "Grade", "Score", "Setup", "Price", "Pressure", "Typical_move_pips", "Risk_pips", "Time"]})
        frame = pd.DataFrame(rows).rename(columns={
            "Grade": "Quality", "Score": "Rule-match score", "Setup": "Why it appeared",
            "Pressure": "RSI pressure (0–100)", "Typical_move_pips": "Typical movement (pips / points)",
            "Risk_pips": "Stop distance (pips / points)", "Time": "Last candle time"
        })
        st.subheader("All scan results")
        st.dataframe(frame, use_container_width=True, hide_index=True)
        with st.expander("Economic calendar affecting the scanned instruments", expanded=False):
            if calendar_error:
                st.warning(calendar_error)
            elif not narwhal_key:
                render_pair_news(GOLD_INSTRUMENT if pairs == [GOLD_INSTRUMENT] else pairs[0], narwhal_key, releases)
            else:
                news_instrument = st.selectbox("Choose an instrument for its news", [x["Pair"] for x in results], key=f"news_pair_{state_id}")
                render_pair_news(news_instrument, narwhal_key, releases)
        csv = frame.to_csv(index=False).encode("utf-8")
        st.download_button("Download scan CSV", csv, file_name=f"{state_id}_scan.csv", mime="text/csv", key=f"csv_{state_id}")


show_scan(tab_fx_intra, "Forex intraday setups", "15min", selected_pairs, "fx_intraday")
show_scan(tab_fx_swing, "Forex swing setups", "1day", selected_pairs, "fx_swing")
show_scan(tab_gold_intra, "Gold intraday setups · XAU/USD", "15min", [GOLD_INSTRUMENT], "gold_intraday")
show_scan(tab_gold_swing, "Gold swing setups · XAU/USD", "1day", [GOLD_INSTRUMENT], "gold_swing")

st.divider()
st.markdown("""
<div class="note">
<b>Important:</b> The A/B/C/D grade is a setup-strength score, not a win probability. Forex is leveraged and can lose more quickly than expected.
Economic events are provided by the Narwhal economic-release calendar (not a breaking-headline feed); coverage, scheduled times and consensus values may be incomplete or indicative.
The position-size estimate uses OANDA quote-currency conversion for forex pairs. Gold sizing is deliberately not guessed because contract/unit specifications must be confirmed for your OANDA account.
Market prices and spreads are specific to OANDA and may differ from other brokers. Check spreads, swaps, commissions, execution slippage and live prices before trading.
The scanner reads OANDA market data only; it does not place, modify or close orders.
</div>
""", unsafe_allow_html=True)
