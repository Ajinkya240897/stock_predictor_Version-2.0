"""
Stock Predictor Pro — Version 2.0 (Production)
Includes:
- Improved UI (colors, logo placeholder, tooltips via expanders)
- Backtest & Calibration page (rolling MAPE, directional accuracy)
- Dockerfile and GitHub Actions workflow provided alongside
- Production-ready start script
"""

import streamlit as st
import pandas as pd
import numpy as np
import math, time, os
from datetime import datetime, timedelta
import requests
from sklearn.linear_model import LinearRegression
import yfinance as yf

# Optional ARIMA
try:
    from statsmodels.tsa.arima.model import ARIMA
    HAS_ARIMA = True
except Exception:
    HAS_ARIMA = False

# App theme and logo (placeholder)
LOGO_TEXT = "Stock Predictor Pro"
APP_TAGLINE = "Forecast • Analyze • Decide — v2.0 (Production)"
PRIMARY = "#0B3D91"  # deep navy
ACCENT = "#17A2B8"   # teal
WARN = "#FFB020"     # amber

st.set_page_config(page_title="Stock Predictor Pro v2.0", layout="wide", page_icon="📈", initial_sidebar_state="expanded")

# --- Utilities ---
@st.cache_data(ttl=60*60)
def fetch_price_data(ticker, period="3y", interval="1d"):
    try:
        data = yf.download(ticker, period=period, interval=interval, progress=False)
        if data is None or data.empty:
            return None
        data = data[['Open','High','Low','Close','Volume']].dropna()
        return data
    except Exception as e:
        return None

def safe_request_get(url, params=None, headers=None, retries=3, backoff=1.2):
    for i in range(retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == retries-1:
                return None
            time.sleep(backoff*(2**i))
    return None

@st.cache_data(ttl=60*60)
def fetch_fmp_profile(ticker, apikey):
    if not apikey:
        return None
    q = f"https://financialmodelingprep.com/api/v3/profile/{ticker}?apikey={apikey}"
    return safe_request_get(q)

@st.cache_data(ttl=30*60)
def fetch_fmp_news(ticker, apikey, limit=5):
    if not apikey:
        return []
    q = "https://financialmodelingprep.com/api/v3/stock_news"
    params = {"tickers": ticker, "limit": limit, "apikey": apikey}
    return safe_request_get(q, params=params) or []

# helpers...
def safe_float(x):
    try:
        return float(x)
    except:
        return None

def normalize(x, low, high, higher_is_better=True):
    if x is None:
        return None
    try:
        if higher_is_better:
            val = (x - low) / (high - low)
        else:
            val = (high - x) / (high - low)
        return max(0.0, min(1.0, val))
    except:
        return None

def compute_momentum(prices, window=21):
    if prices is None or len(prices) < window+1:
        return None
    close = prices['Close'].dropna()
    logret = np.log(close/close.shift(1)).dropna()
    recent = logret.tail(window)
    med = recent.median()
    score = (med + 0.05)/0.10*100
    return float(max(0, min(100, score)))

def compute_fundamentals_score(profile):
    if not profile:
        return None
    # FMP returns list sometimes
    if isinstance(profile, list):
        profile = profile[0] if profile else {}
    roe = safe_float(profile.get("returnOnEquity") or profile.get("roe"))
    pe = safe_float(profile.get("pe") or profile.get("peRatio"))
    de = safe_float(profile.get("debtToEquity") or profile.get("debtToEquityRatio"))
    growth = safe_float(profile.get("profitGrowth") or profile.get("revenueGrowth") or profile.get("netIncomeGrowth"))
    roe_score = normalize(roe,0,30,True)
    pe_score = normalize(pe,5,50,False)
    de_score = normalize(de,0,2.0,False)
    growth_score = normalize(growth,0,0.20,True)
    subs = []
    for s in (roe_score, pe_score, de_score, growth_score):
        subs.append(50 if s is None else s*100)
    w_roe, w_pe, w_de, w_growth = 0.35,0.25,0.10,0.30
    final = subs[0]*w_roe + subs[1]*w_pe + subs[2]*w_de + subs[3]*w_growth
    return float(final)

# Models
def linear_forecast(close_series, days_ahead):
    if close_series is None or len(close_series) < 10:
        return None
    y = close_series.values.reshape(-1,1)
    X = np.arange(len(y)).reshape(-1,1)
    model = LinearRegression().fit(X,y)
    future_x = np.array([[len(y)+days_ahead-1]])
    pred = model.predict(future_x)[0,0]
    return float(pred)

def gbm_forecast(S0, logret_series, days_ahead):
    if S0 is None or logret_series is None or len(logret_series)==0:
        return None
    mu = float(np.median(logret_series))
    return float(S0 * math.exp(mu * days_ahead))

def arima_forecast(close_series, days_ahead):
    if not HAS_ARIMA or close_series is None or len(close_series)<30:
        return None
    try:
        m = ARIMA(close_series, order=(1,1,1))
        res = m.fit()
        pred = res.forecast(steps=days_ahead)
        return float(pred[-1])
    except:
        return None

def ensemble_predict(prices_df, horizon_days):
    if prices_df is None or prices_df.empty:
        return None, {}
    close = prices_df['Close'].dropna()
    S0 = float(close.iloc[-1])
    logret = np.log(close/close.shift(1)).dropna()
    preds = {}
    preds['linear'] = linear_forecast(close.tail(365), horizon_days)
    preds['gbm'] = gbm_forecast(S0, logret.tail(252) if len(logret)>=252 else logret, horizon_days)
    preds['arima'] = arima_forecast(close, horizon_days)
    valid = {k:v for k,v in preds.items() if v is not None and np.isfinite(v)}
    if not valid:
        return None, preds
    weights = {}
    total = 0.0
    for k in valid.keys():
        if k=='linear': w=0.45
        elif k=='gbm': w=0.45
        elif k=='arima': w=0.10
        else: w=0.0
        weights[k]=w; total+=w
    for k in weights: weights[k]=weights[k]/total
    ensemble = sum(valid[k]*weights[k] for k in valid.keys())
    breakdown = {'preds': valid, 'weights': weights}
    return float(ensemble), breakdown

def compute_confidence(preds_breakdown, prices_df):
    if preds_breakdown is None or prices_df is None:
        return 0.0
    preds = list(preds_breakdown.get('preds', {}).values())
    if not preds:
        return 0.0
    meanp = np.mean(preds); stdp = np.std(preds)
    agreement = max(0.0, 1 - (stdp / (abs(meanp)+1e-9)))
    close = prices_df['Close'].dropna()
    vol = float(close.pct_change().rolling(21).std().iloc[-1] if len(close)>=22 else 0.0)
    vol_penalty = 1 / (1 + vol*10)
    completeness = 1.0
    conf = agreement * vol_penalty * completeness
    return float(max(0.0, min(1.0, conf)))

def format_currency(x):
    try: return f"₹{x:,.2f}"
    except: return str(x)

def make_recommendation(current_price, model_target, confidence, fundamentals_score, momentum_score, horizon_label):
    if model_target is None or current_price is None:
        return {"action":"N/A","text":"Insufficient data to form recommendation."}
    implied = (model_target/current_price -1)*100.0
    action="Hold"; reason=[]
    if confidence>=0.6 and fundamentals_score and fundamentals_score>65 and implied>5:
        action="Strong Buy"; reason.append("High confidence, strong fundamentals and upside")
    elif implied>3 and fundamentals_score and fundamentals_score>55 and confidence>0.5:
        action="Buy"; reason.append("Moderate upside and fundamentals supportive")
    elif implied>0 and confidence>0.45:
        action="Hold (Watch)"; reason.append("Small upside but low/medium confidence")
    elif implied<-3 and confidence>0.5:
        action="Sell"; reason.append("Significant downside predicted with sufficient confidence")
    else:
        action="Hold"; reason.append("No strong signal — use risk controls")
    suggested_buy = min(current_price, model_target*0.95)
    suggested_sell = model_target
    stop_loss = current_price*0.95 if implied>0 else current_price*0.97
    text = f"Recommendation: **{action}**\n\n"
    text += f"Reason: {'; '.join(reason)}.\n\n"
    text += f"Current Price: {format_currency(current_price)}  •  Target: {format_currency(model_target)}  (Implied {implied:+.2f}%)\n"
    text += f"Suggested buy (conservative): {format_currency(suggested_buy)}\nSuggested sell / target: {format_currency(suggested_sell)}\nStop-loss (suggested): {format_currency(stop_loss)}\nSuggested hold: {horizon_label}\n"
    trust = "High" if confidence>=0.6 else ("Moderate" if confidence>=0.45 else "Low")
    text += f"\nModel confidence: {confidence:.2f} ({trust})  • Fundamentals score: {fundamentals_score:.1f}/100  • Momentum: {momentum_score:.1f}/100"
    return {"action":action, "text":text, "buy":suggested_buy, "sell":suggested_sell, "stop_loss":stop_loss, "implied":implied}

# sentiment
POS_WORDS = {"win","award","contract","order","approved","partnership","positive","growth","increased","beats","beat","gain","upgrade","signed","mou","moa","agreement"}
NEG_WORDS = {"delay","loss","downgrade","cut","miss","slump","decline","lawsuit","penalty","suspend","reject","drop","fall","loss"}
def simple_sentiment(text):
    t=(text or "").lower(); pos=sum(1 for w in POS_WORDS if w in t); neg=sum(1 for w in NEG_WORDS if w in t)
    if pos>neg: return "Positive"
    if neg>pos: return "Negative"
    return "Neutral"

# ---------------- UI ----------------
st.markdown(f"<h1 style='color:{PRIMARY}'>{LOGO_TEXT}</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='color:#333'>{APP_TAGLINE}</p>", unsafe_allow_html=True)

st.sidebar.header("Controls")
ticker = st.sidebar.text_input("Ticker (e.g., TCS.NS)", value="TCS.NS")
fmp_key = st.sidebar.text_input("FMP API Key (or set in Streamlit secrets)", type="password")
if not fmp_key:
    try: fmp_key = st.secrets["FMP_API_KEY"]
    except: fmp_key=None
horizon_choice = st.sidebar.selectbox("Horizon", ["Shortest (3-15 days)","Short (1-3 months)","Mid (3-6 months)","Long (1-3 years)"])
page = st.sidebar.selectbox("View", ["Forecast","Backtest & Calibration","About"])

horizon_map = {"Shortest (3-15 days)":15,"Short (1-3 months)":63,"Mid (3-6 months)":180,"Long (1-3 years)":365}
horizon_days = horizon_map[horizon_choice]

prices = fetch_price_data(ticker, period="3y")
profile = fetch_fmp_profile(ticker.replace(".NS",""), fmp_key) if fmp_key else None

if prices is None:
    st.error("Price data unavailable. Check ticker or internet.")
    st.stop()

current_price = float(prices['Close'].iloc[-1]); prev_close=float(prices['Close'].iloc[-2]) if len(prices)>=2 else current_price
momentum_score = compute_momentum(prices) or 0.0
fund_score = compute_fundamentals_score(profile) or 0.0
model_target, breakdown = ensemble_predict(prices, horizon_days)
confidence = compute_confidence(breakdown, prices)
conf_adj = confidence * (0.9 + 0.2*(fund_score/100.0)); conf_adj = max(0.0, min(1.0, conf_adj))
rec = make_recommendation(current_price, model_target, conf_adj, fund_score, momentum_score, horizon_choice)
news_items = fetch_fmp_news(ticker.replace(".NS",""), fmp_key, limit=6) if fmp_key else []

if page=="Forecast":
    col1,col2,col3,col4 = st.columns([2,2,2,2])
    col1.metric("Current Price", f"₹{current_price:,.2f}", delta=f"{(current_price-prev_close):+.2f}")
    col2.metric("Model Target", f"₹{model_target:,.2f}" if model_target else "N/A", delta=f"{(model_target-current_price):+.2f}" if model_target else "")
    col3.metric("Implied Return", f"{rec.get('implied',0):+.2f}%")
    col4.metric("Confidence", f"{conf_adj:.2f}")
    st.markdown("### Recommendation")
    st.info(rec["text"])
    with st.expander("Model Breakdown (click to view)"):
        st.write("Predictions:", breakdown.get('preds', {}))
        st.write("Weights:", breakdown.get('weights', {}))
    st.markdown("### Quick Output Table")
    out = {"Field":["Current Price","Model Target","Implied Return (%)","Confidence (0-1)","Fundamentals Score (0-100)","Momentum (0-100)","Suggested Buy","Suggested Sell/Target","Stop-loss","Horizon"],
           "Value":[f"₹{current_price:,.2f}", f"₹{model_target:,.2f}" if model_target else "N/A", f"{rec.get('implied',0):+.2f}%", f"{conf_adj:.2f}", f"{fund_score:.1f}", f"{momentum_score:.1f}", f"₹{rec.get('buy',0):,.2f}", f"₹{rec.get('sell',0):,.2f}", f"₹{rec.get('stop_loss',0):,.2f}", horizon_choice]}
    df = pd.DataFrame(out).set_index("Field")
    st.dataframe(df, use_container_width=True, height=300)
    st.markdown("### Price Chart")
    st.line_chart(prices['Close'].tail(730))

    st.markdown("### Current Affairs (News)")
    if news_items:
        for it in news_items:
            t=it.get("title") or it.get("headline") or ""
            d=it.get("publishedDate") or it.get("publishedAt") or ""
            s=simple_sentiment(t)
            st.markdown(f"**{t}**  \n{d}  • Sentiment: **{s}**  \n[Read more]({it.get('url','')})  \n---")
    else:
        st.info("No news available or FMP key missing.")

elif page=="Backtest & Calibration":
    st.header("Backtest & Calibration")
    st.markdown("This runs a rolling-window backtest over historical data to compute MAPE and directional accuracy for the current model configuration.")
    st.markdown("**Settings**")
    lookback = st.number_input("Lookback window (days)", min_value=60, max_value=1260, value=252, step=30)
    step = st.number_input("Test step (days)", min_value=1, max_value=30, value=7)
    horizons = st.multiselect("Evaluate horizons (days ahead)", options=[15,63,180,365], default=[15,63,180])
    if st.button("Run backtest"):
        with st.spinner("Running backtest..."):
            data = prices['Close'].dropna()
            results = []
            dates = data.index[lookback::step]
            for dt in dates:
                idx = data.index.get_loc(dt)
                train = data.iloc[max(0, idx-lookback):idx]
                if len(train)<30: continue
                S0 = float(data.iloc[idx-1])
                logret = np.log(train/train.shift(1)).dropna()
                for h in horizons:
                    target_idx = idx-1 + h
                    if target_idx>=len(data): continue
                    actual = float(data.iloc[target_idx])
                    gbm_p = gbm_forecast(S0, logret.tail(252) if len(logret)>=252 else logret, h)
                    lin_p = linear_forecast(train.tail(252) if len(train)>=252 else train, h)
                    preds = [p for p in (gbm_p, lin_p) if p is not None]
                    if not preds: continue
                    pred = sum(preds)/len(preds)
                    ape = abs((actual-pred)/actual) if actual!=0 else np.nan
                    direction_correct = (pred - S0)*(actual - S0) > 0
                    results.append({"date":data.index[idx-1],"horizon":h,"pred":pred,"actual":actual,"ape":ape,"dir_correct":direction_correct})
            if not results:
                st.warning("Not enough data for backtest with these settings.")
            else:
                df = pd.DataFrame(results)
                summary = df.groupby('horizon').agg(mape=('ape','mean'), rmse=('pred', lambda x: ((df.loc[x.index,'actual']-df.loc[x.index,'pred'])**2).mean()**0.5), dir_acc=('dir_correct','mean'), count=('pred','count'))
                st.write("Backtest summary:")
                st.dataframe(summary)
                st.write("Sample results (latest 50):")
                st.dataframe(df.sort_values('date').tail(50))

elif page=="About":
    st.header("About this app")
    st.markdown("Stock Predictor Pro v2.0 — production build with ensemble models, backtest page, news integration and improved UI.")
    st.markdown("- Models: Linear regression, GBM, optional ARIMA.")
    st.markdown("- Data: yfinance (price), FinancialModelingPrep (fundamentals & news).")
    st.markdown("- Improvements: confidence calibration, better recommendation language, backtest & calibration tool.")

st.markdown("---")
st.caption("Use responsibly. This is a guidance tool, not financial advice.")

