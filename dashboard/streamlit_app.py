# dashboard/streamlit_app.py
# MAIN ENTRY POINT

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import yfinance as yf
import sys
import os
from datetime import datetime

ROOT     = "C:/Users/sagar/Documents/stock-prediction"
BASE_URL = "http://localhost:5000"

# ── Page Configuration ────────────────────────────
st.set_page_config(
    page_title = "StockAI Pro",
    page_icon  = "📈",
    layout     = "wide",
    initial_sidebar_state = "expanded"
)

# ── Custom CSS ────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main {
        background-color: #0a0c0f;
    }

    /* Metric cards */
    div[data-testid="metric-container"] {
        background-color: #111318;
        border: 1px solid #1e2530;
        border-radius: 8px;
        padding: 15px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #111318;
        border-right: 1px solid #1e2530;
    }

    /* Headers */
    h1, h2, h3 {
        color: #e8edf5 !important;
    }

    /* Success color */
    .positive { color: #00e5a0; font-weight: bold; }
    .negative { color: #ff4757; font-weight: bold; }
    .neutral  { color: #ffb800; font-weight: bold; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer    {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/stock-market.png",
             width=60)
    st.title("StockAI Pro")
    st.caption("ML-Powered Stock Predictions")
    st.divider()

    # Stock selector
    st.subheader("⚙️ Settings")
    ticker = st.selectbox(
        "Select Stock",
        ["AAPL","TSLA","MSFT","GOOGL",
         "AMZN","META","NVDA","NFLX"],
        index=0
    )

    model = st.radio(
        "Prediction Model",
        ["lstm", "linear"],
        captions=["Deep Learning", "Baseline"]
    )

    period = st.selectbox(
        "Chart Period",
        ["1mo","3mo","6mo","1y","2y","5y"],
        index=3
    )

    st.divider()

    # API Status
    st.subheader("🔌 API Status")
    try:
        health = requests.get(
            f"{BASE_URL}/health", timeout=3
        ).json()
        st.success("Flask API: Online")
        st.caption(f"Models: LSTM + Linear")
    except:
        st.error("Flask API: Offline")
        st.caption("Start api/app.py first!")

    st.divider()
    st.caption(
        f"Last updated: "
        f"{datetime.now().strftime('%H:%M:%S')}"
    )

# ── Helper Functions ──────────────────────────────
@st.cache_data(ttl=300)
def get_stock_data(ticker, period):
    """Fetch stock data with caching."""
    try:
        stock = yf.Ticker(ticker)
        df    = stock.history(period=period)
        df    = df.reset_index()
        df['Date'] = pd.to_datetime(df['Date'])
        if df['Date'].dt.tz is not None:
            df['Date'] = df['Date'].dt.tz_localize(None)
        return df
    except:
        return pd.DataFrame()

@st.cache_data(ttl=60)
def get_prediction(ticker, model):
    """Get prediction from Flask API."""
    try:
        res = requests.post(
            f"{BASE_URL}/predict",
            json={"ticker": ticker, "model": model},
            timeout=60
        )
        return res.json()
    except Exception as e:
        return {"error": str(e)}

def signal_color(signal):
    if signal == "BUY":  return "🟢"
    if signal == "SELL": return "🔴"
    return "🟡"

# ── Main Page ─────────────────────────────────────
st.title(f"📈 StockAI Pro Dashboard")
st.caption(
    f"AI-powered stock predictions using "
    f"LSTM + Sentiment Analysis"
)
st.divider()

# ── Top Metrics Row ───────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

# Load stock data
df = get_stock_data(ticker, period)

if not df.empty:
    current_price  = df['Close'].iloc[-1]
    prev_price     = df['Close'].iloc[-2]
    price_change   = current_price - prev_price
    price_change_p = (price_change/prev_price)*100
    high_52w       = df['Close'].tail(252).max()
    low_52w        = df['Close'].tail(252).min()
    avg_volume     = df['Volume'].tail(20).mean()

    col1.metric(
        "Current Price",
        f"${current_price:.2f}",
        f"{price_change_p:+.2f}%"
    )
    col2.metric(
        "52W High",
        f"${high_52w:.2f}"
    )
    col3.metric(
        "52W Low",
        f"${low_52w:.2f}"
    )
    col4.metric(
        "Avg Volume",
        f"{avg_volume/1e6:.1f}M"
    )

# Get prediction
pred = get_prediction(ticker, model)
if 'error' not in pred:
    col5.metric(
        "AI Prediction",
        f"${pred.get('predicted_price','N/A')}",
        f"{pred.get('change_pct',0):+.2f}%"
    )
    signal = pred.get('signal','HOLD')
    emoji  = signal_color(signal)
    st.subheader(
        f"{emoji} Signal: **{signal}** for {ticker}"
    )
else:
    col5.metric("AI Prediction", "N/A")
    st.warning(
        f"Prediction error: {pred.get('error')}"
    )

st.divider()

# ── Main Chart ────────────────────────────────────
st.subheader(f"📊 {ticker} Price Chart")

if not df.empty:
    tab1, tab2, tab3 = st.tabs([
        "📈 Candlestick",
        "📉 Line Chart",
        "📊 Volume"
    ])

    with tab1:
        fig = go.Figure(data=[
            go.Candlestick(
                x=df['Date'],
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                increasing_line_color='#00e5a0',
                decreasing_line_color='#ff4757',
                name=ticker
            )
        ])
        fig.update_layout(
            template    = 'plotly_dark',
            height      = 500,
            title       = f"{ticker} Candlestick",
            xaxis_title = "Date",
            yaxis_title = "Price ($)",
            showlegend  = False,
            xaxis_rangeslider_visible = False
        )
        st.plotly_chart(
            fig, use_container_width=True
        )

    with tab2:
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df['Date'],
            y=df['Close'],
            mode='lines',
            name='Close',
            line=dict(color='#00e5a0', width=2)
        ))
        fig2.update_layout(
            template    = 'plotly_dark',
            height      = 500,
            title       = f"{ticker} Close Price",
            xaxis_title = "Date",
            yaxis_title = "Price ($)"
        )
        st.plotly_chart(
            fig2, use_container_width=True
        )

    with tab3:
        colors = [
            '#00e5a0' if c >= o else '#ff4757'
            for c, o in zip(df['Close'], df['Open'])
        ]
        fig3 = go.Figure(data=[
            go.Bar(
                x=df['Date'],
                y=df['Volume'],
                marker_color=colors,
                name='Volume'
            )
        ])
        fig3.update_layout(
            template    = 'plotly_dark',
            height      = 400,
            title       = f"{ticker} Volume",
            xaxis_title = "Date",
            yaxis_title = "Volume"
        )
        st.plotly_chart(
            fig3, use_container_width=True
        )

# ── Bottom Row ────────────────────────────────────
st.divider()
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔮 Prediction Details")
    if 'error' not in pred:
        pred_df = pd.DataFrame([{
            'Metric':     'Current Price',
            'Value':      f"${pred.get('current_price','N/A')}"
        },{
            'Metric':     'Predicted Price',
            'Value':      f"${pred.get('predicted_price','N/A')}"
        },{
            'Metric':     'Expected Change',
            'Value':      f"${pred.get('change','N/A')}"
        },{
            'Metric':     'Change %',
            'Value':      f"{pred.get('change_pct','N/A')}%"
        },{
            'Metric':     'Signal',
            'Value':      pred.get('signal','N/A')
        },{
            'Metric':     'Model Used',
            'Value':      pred.get('model','N/A').upper()
        },{
            'Metric':     'Data Points',
            'Value':      str(pred.get('data_points','N/A'))
        }])
        st.dataframe(
            pred_df,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.error("Start Flask API first!")
        st.code("python api/app.py")

with col_right:
    st.subheader("📰 Quick Stats")
    if not df.empty:
        stats_df = pd.DataFrame([{
            'Metric': 'Open Today',
            'Value':  f"${df['Open'].iloc[-1]:.2f}"
        },{
            'Metric': 'High Today',
            'Value':  f"${df['High'].iloc[-1]:.2f}"
        },{
            'Metric': 'Low Today',
            'Value':  f"${df['Low'].iloc[-1]:.2f}"
        },{
            'Metric': 'Close Today',
            'Value':  f"${df['Close'].iloc[-1]:.2f}"
        },{
            'Metric': 'Volume Today',
            'Value':  f"{df['Volume'].iloc[-1]/1e6:.2f}M"
        },{
            'Metric': 'Data Period',
            'Value':  period
        },{
            'Metric': 'Total Days',
            'Value':  str(len(df))
        }])
        st.dataframe(
            stats_df,
            use_container_width=True,
            hide_index=True
        )