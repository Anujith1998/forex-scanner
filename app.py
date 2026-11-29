from __future__ import annotations

from datetime import datetime, timezone, timedelta, time as clock_time
from zoneinfo import ZoneInfo
import time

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

def oanda_token_value():
    typed = st.session_state.get("oanda_token", "").strip()
    try:
        saved = st.secrets.get("OANDA_ACCESS_TOKEN", "")
    except Exception:
        saved = ""
    return typed or saved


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
    return 0.01 if pair.endswith("JPY") else 0.0001

def fmt_price(pair: str, value: float) -> str:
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
        target1, target2 = price + 2*stop_dist, price + 3*stop_dist
    elif direction == "SELL":
        entry, stop = price, price + stop_dist
        target1, target2 = price - 2*stop_dist, price - 3*stop_dist
    else:
        entry = stop = target1 = target2 = np.nan

    ps = pip_size(pair)
    return {
        "Pair": pair, "Signal": direction, "Grade": grade, "Score": int(score),
        "Setup": setup, "Price": price, "Pressure": rsi, "Typical_move_pips": atr/ps,
        "Entry": entry, "Stop": stop, "Target_1": target1, "Target_2": target2,
        "Risk_pips": stop_dist/ps, "Time": d.index[-1],
        "Chart": d[["close", "EMA20", "EMA50", "EMA200"]].tail(120),
        "Raw": raw.tail(300).copy(),
    }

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


def build_projection_chart(raw: pd.DataFrame, forecast: dict, pair: str, interval: str):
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

with st.sidebar:
    st.header("Scanner controls")
    st.caption("Market data provider: OANDA v20")
    st.selectbox("OANDA environment", ["practice", "live"], index=1,
                 format_func=lambda x: "Practice / demo" if x == "practice" else "Live account",
                 key="oanda_environment",
                 help="Set to Live because you use a live OANDA account. The scanner only reads market data and does not place orders.")
    st.text_input("OANDA API access token", type="password", key="oanda_token",
                  help="Paste your OANDA personal access token. Prefer Streamlit Secrets for a deployed app.")
    token = oanda_token_value()
    environment = oanda_environment_value()
    if token:
        st.caption("OANDA token entered · account ID will be detected automatically")
    else:
        st.caption("Add your OANDA live-account API token to enable market-data scans")
    st.divider()
    capital = st.number_input("Account capital (USD)", min_value=50.0, max_value=1000000.0,
                              value=500.0, step=50.0)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)
    risk_cash = capital * risk_pct / 100
    st.metric("Planned risk per trade", f"${risk_cash:.2f}")
    pair_count = st.selectbox("Scan universe", [6, 12, 28], index=0,
                              format_func=lambda x: f"{x} major pairs" if x == 6 else ("12 liquid pairs" if x == 12 else "28 major + cross pairs"))
    selected_pairs = PAIRS[:pair_count]
    st.caption("Each pair uses one API request per scan. Requests are spaced to reduce rate-limit errors.")
    st.divider()
    st.caption("OANDA market-data connection only. No orders are placed by this scanner.")

tab_intraday, tab_swing, tab_risk, tab_duration, tab_prediction = st.tabs([
    "⚡ Intraday scanner", "📈 Swing scanner", "🧮 Position sizing", "⏳ Trade duration calculator", "🔮 Pro prediction engine"
])

def show_scan(tab, label, interval):
    with tab:
        st.subheader(label)
        interval_label = "15-minute candles" if interval == "15min" else "daily candles"
        st.caption(f"Chart interval: {interval_label} · Up to 300 completed OANDA candles. Signals are watchlist ideas, not orders.")
        with st.expander("Technical terms explained in simple language"):
            st.markdown("""
            - **RSI — buying/selling pressure:** A 0–100 reading showing which side has been stronger recently. It can show when a move is stretched, but it does not predict a reversal.
            - **ATR — typical movement:** An estimate of how far price usually moves in one candle. It measures movement, not direction.
            - **EMA — average price line:** A smoothed line that helps show price direction. The 20 line reacts faster; the 50 and 200 show broader direction.
            - **MACD — momentum check:** Compares faster and slower averages to show whether upward or downward momentum is strengthening.
            - **Pip:** A small standard unit of currency movement. Most pairs use 0.0001; yen pairs usually use 0.01.
            - **Breakout:** Price moves above a recent high. A breakdown is a move below a recent low.
            - **Stop-loss:** The planned exit level intended to limit a loss.
            - **Target:** A planned price level where you may take profit. It is not guaranteed to be reached.
            - **A/B/C/D grade:** A summary of how many scanner rules agree. It is not a win rate or a probability of profit.
            """)
        if not token:
            st.warning("Add your OANDA live-account API token in the sidebar to use the currency scanner. The trade-duration calculator works without an API token.")
            st.markdown("""
            1. Sign in to your existing [OANDA account](https://www.oanda.com/).
            2. Open OANDA Hub → Trading Tools → OANDA API (or Manage API Access).
            3. Generate and securely save your **live-account** API token.
            4. Paste it into the password field and keep the environment set to **Live account**.

            **Security:** Your API token is sensitive and can authorize account actions. Never share it in chat or commit it to GitHub. Prefer Streamlit Secrets.
            """)
            return
        c1, c2 = st.columns([1, 3])
        with c1:
            go = st.button(f"Scan {label}", type="primary", key=f"scan_{interval}", use_container_width=True)
        with c2:
            st.caption("Manual scans only. Refresh when you want a new snapshot; this avoids burning API credits in the background.")
        state_key = f"results_{interval}"
        errors_key = f"errors_{interval}"
        if go:
            fetch_candles.clear()
            with st.spinner("Scanning selected currency pairs…"):
                results, errors = scan_pairs(selected_pairs, interval, token, environment, label)
            st.session_state[state_key] = results
            st.session_state[errors_key] = errors
            st.session_state[f"time_{interval}"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        results = st.session_state.get(state_key, [])
        errors = st.session_state.get(errors_key, [])
        if results:
            stamp = st.session_state.get(f"time_{interval}", "")
            a_count = sum(x["Grade"] == "A" and x["Signal"] != "WAIT" for x in results)
            buys = sum(x["Signal"] == "BUY" for x in results)
            sells = sum(x["Signal"] == "SELL" for x in results)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Pairs analysed", len(results))
            m2.metric("BUY setups", buys)
            m3.metric("SELL setups", sells)
            m4.metric("Best-quality setups", a_count)
            st.caption(f"Last scan: {stamp}")
            actionable = [x for x in results if x["Signal"] != "WAIT"]
            if not actionable:
                st.warning("No confirmed entry setup passed all rules. Do not force a trade.")
            elif a_count:
                st.success(f"{a_count} high-quality setup(s) matched the scanner rules. Check trading costs, news and the live price before considering a trade.")
            else:
                st.info("Some possible setups appeared, but none met the highest quality level. Treat them as watchlist candidates.")
            st.subheader("Top 3 trade picks · with prediction charts")
            top_picks = actionable[:3]
            if not top_picks:
                st.info("No BUY or SELL setups are confirmed right now. Prediction charts will appear here when qualifying picks are found.")
            else:
                st.caption("Ranked by scanner rule-match score. Charts show completed OANDA candles, a statistical central projection and an ATR-scaled scenario range. These are scenarios, not guaranteed outcomes.")
                cards = st.columns(len(top_picks))
                for rank, (col, item) in enumerate(zip(cards, top_picks), start=1):
                    with col:
                        color = "good" if item["Signal"] == "BUY" else "bad"
                        st.markdown(f"**#{rank} {item['Pair']}** · <span class='{color}'>{item['Signal']}</span>", unsafe_allow_html=True)
                        st.markdown(f"**{item['Grade']} · {item['Score']}/100 strength**")
                        st.caption(item["Setup"])
                        st.write(f"Entry: `{fmt_price(item['Pair'], item['Entry'])}`")
                        st.write(f"Stop: `{fmt_price(item['Pair'], item['Stop'])}`")
                        st.write(f"Target 1: `{fmt_price(item['Pair'], item['Target_1'])}`")
                        st.write(f"Target 2: `{fmt_price(item['Pair'], item['Target_2'])}`")
                        st.write(f"Stop distance: `{item['Risk_pips']:.1f} pips`")
                        st.write(f"Buying/selling pressure: {item['Pressure']:.1f}/100")
                        st.write(f"Typical movement: {item['Typical_move_pips']:.1f} pips/candle")

                for rank, item in enumerate(top_picks, start=1):
                    with st.expander(f"#{rank} {item['Pair']} · {item['Signal']} · Open prediction chart", expanded=(rank == 1)):
                        try:
                            forecast = projection_model(item["Raw"], horizon=12)
                            pfig = build_projection_chart(item["Raw"], forecast, item["Pair"], interval)
                            st.plotly_chart(pfig, use_container_width=True, key=f"top_pick_projection_{interval}_{rank}_{item['Pair']}")
                            pm1, pm2, pm3 = st.columns(3)
                            pm1.metric("Projected central direction", "UP" if forecast["center"][-1] > forecast["price"] else ("DOWN" if forecast["center"][-1] < forecast["price"] else "FLAT"))
                            pm2.metric("Historical direction hit rate", f"{forecast['hit_rate']:.1f}%" if forecast["hit_rate"] is not None else "Insufficient sample")
                            pm3.metric("Validation forecasts", forecast["samples"])
                            move_pips = abs(float(forecast["center"][-1]) - forecast["price"]) / pip_size(item["Pair"])
                            st.caption(f"Central scenario move: approximately {move_pips:.1f} pips over {forecast['horizon']} candles. Historical validation is a past sample, not a future win probability.")
                        except Exception as exc:
                            st.warning(f"Prediction chart unavailable for {item['Pair']}: {exc}")

            rows = []
            for x in results:
                rows.append({k: x[k] for k in ["Pair","Signal","Grade","Score","Setup","Price","Pressure","Typical_move_pips","Risk_pips","Time"]})
            frame = pd.DataFrame(rows).rename(columns={
                "Grade": "Quality level", "Score": "Rule match score", "Setup": "Why it appeared",
                "Pressure": "Buying/selling pressure (0–100)", "Typical_move_pips": "Usual movement (pips)",
                "Risk_pips": "Stop distance (pips)", "Time": "Last candle time"
            })
            st.subheader("All results, ranked from strongest match")
            st.dataframe(frame, use_container_width=True, hide_index=True,
                         column_config={"Price": st.column_config.NumberColumn("Current price", format="%.5f"),
                                        "Buying/selling pressure (0–100)": st.column_config.NumberColumn(format="%.1f"),
                                        "Usual movement (pips)": st.column_config.NumberColumn(format="%.1f"),
                                        "Stop distance (pips)": st.column_config.NumberColumn(format="%.1f")})
            chart_pair = st.selectbox("Chart pair", [x["Pair"] for x in results], key=f"chart_{interval}")
            chosen = next(x for x in results if x["Pair"] == chart_pair)
            st.subheader(f"{chart_pair} · price direction")
            chart = chosen["Chart"].rename(columns={
                "close": "Closing price", "EMA20": "Short-term average (20)",
                "EMA50": "Medium-term average (50)", "EMA200": "Long-term average (200)"
            })
            st.line_chart(chart, height=320)
            with st.expander("What do these numbers mean?"):
                st.markdown("""
                - **Buying/selling pressure:** A 0–100 reading of which side has been stronger recently. It is not a prediction. Very high or low readings can mean a move is stretched.
                - **Typical movement:** About how far the pair has usually moved in one candle, measured in pips. It helps estimate how much room a stop-loss may need.
                - **Price averages:** Smoothed price lines that help show the general direction over short, medium and longer periods.
                - **Setup strength:** How many of the scanner's conditions agree. It is **not** the percentage chance of winning.
                """)
            csv = frame.to_csv(index=False).encode("utf-8")
            st.download_button("Download scan CSV", csv, file_name=f"forex_{interval}_scan.csv",
                               mime="text/csv", key=f"csv_{interval}")
        elif errors:
            st.warning("No scan results were produced. Check the OANDA token, account type, environment, and instrument availability.")
        if errors:
            with st.expander(f"Provider messages ({len(errors)})"):
                for e in errors:
                    st.write("• " + e)

show_scan(tab_intraday, "Intraday setups", "15min")
show_scan(tab_swing, "Swing setups", "1day")

with tab_risk:
    st.subheader("How much should I trade? — position size calculator")
    st.write("Enter how far away your stop-loss will be. The calculator estimates a trade size so that a stop-loss would cost about your chosen risk amount. This simplified version is accurate only for pairs where USD is the second currency (for example EUR/USD).")
    pair = st.selectbox("Pair", ["EUR/USD","GBP/USD","AUD/USD","NZD/USD","USD/JPY","USD/CAD","USD/CHF"])
    stop_pips = st.number_input("Distance from entry to stop-loss (pips)", min_value=1.0, max_value=500.0, value=20.0, step=1.0)
    risk_amount = capital * risk_pct / 100
    if pair.endswith("/USD"):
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
            pred_pair = st.selectbox("Prediction currency pair", PAIRS, index=0, key="prediction_pair")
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
                    st.session_state["latest_projection"] = {
                        "pair": pred_pair, "interval": pred_interval,
                        "raw": projection_raw, "result": projection_result,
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
            m2.metric("ATR per candle", f"{f['atr']/pip_size(projection_state['pair']):.1f} pips")
            m3.metric("Projection horizon", f"{f['horizon']} candles")
            m4.metric("Historical directional hit rate", f"{f['hit_rate']:.1f}%" if f["hit_rate"] is not None else "Not enough samples", help="Walk-forward historical direction checks; not a probability of profit.")
            fig = build_projection_chart(projection_state["raw"], f, projection_state["pair"], projection_state["interval"])
            st.plotly_chart(fig, use_container_width=True)
            direction = "upward" if f["center"][-1] > f["price"] else "downward" if f["center"][-1] < f["price"] else "flat"
            st.write(f"**Central scenario:** {direction} drift of approximately {abs(f['center'][-1]-f['price'])/pip_size(projection_state['pair']):.1f} pips by the final projected candle.")
            st.write(f"**Validation sample:** {f['samples']} past rolling-origin forecasts, each checked over {f['eval_horizon']} candles.")
            st.caption("The shaded band is an ATR-scaled scenario range, not a confidence interval. Historical hit rate measures directional calls in this sample only; it does not predict future win rate or account for spread, slippage, news, or execution.")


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
            pair = st.selectbox("Currency pair", PAIRS, index=0, key="duration_pair")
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

st.divider()
st.markdown("""
<div class="note">
<b>Important:</b> The A/B/C/D grade is a setup-strength score, not a win probability. Forex is leveraged and can lose more quickly than expected.
The scanner does not yet account for your broker's exact spread, swaps, commissions, execution slippage, or all scheduled economic releases.
Market prices and spreads are specific to OANDA and may differ from other brokers. Check the selected account environment and confirm prices before trading.
The scanner reads OANDA market data only; it does not place, modify or close orders.
</div>
""", unsafe_allow_html=True)
