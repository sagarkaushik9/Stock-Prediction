# dashboard/pages/02_analysis.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf

st.set_page_config(
    page_title = "Technical Analysis",
    page_icon  = "📊",
    layout     = "wide"
)

st.title("📊 Technical Analysis")
st.caption("RSI, MACD, Bollinger Bands and more")
st.divider()

# Controls
col1, col2 = st.columns(2)
with col1:
    ticker = st.selectbox(
        "Stock",
        ["AAPL","TSLA","MSFT","GOOGL",
         "AMZN","META","NVDA","NFLX"]
    )
with col2:
    period = st.selectbox(
        "Period",
        ["3mo","6mo","1y","2y"],
        index=2
    )

@st.cache_data(ttl=300)
def load_and_calculate(ticker, period):
    stock = yf.Ticker(ticker)
    df    = stock.history(period=period)
    df    = df.reset_index()
    df['Date'] = pd.to_datetime(df['Date'])
    if df['Date'].dt.tz is not None:
        df['Date'] = df['Date'].dt.tz_localize(None)

    # Add indicators
    df['MA_20'] = df['Close'].rolling(20).mean()
    df['MA_50'] = df['Close'].rolling(50).mean()

    # Bollinger Bands
    std20          = df['Close'].rolling(20).std()
    df['BB_Upper'] = df['MA_20'] + (2*std20)
    df['BB_Lower'] = df['MA_20'] - (2*std20)

    # RSI
    delta = df['Close'].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI'] = 100-(100/(1+gain/loss))

    # MACD
    ema12          = df['Close'].ewm(span=12).mean()
    ema26          = df['Close'].ewm(span=26).mean()
    df['MACD']     = ema12-ema26
    df['Signal']   = df['MACD'].ewm(span=9).mean()
    df['MACD_Hist']= df['MACD']-df['Signal']

    return df.dropna()

df = load_and_calculate(ticker, period)

if not df.empty:
    # 4-panel chart
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=(
            f'{ticker} Price + Bollinger Bands',
            'Volume',
            'RSI',
            'MACD'
        ),
        row_heights=[0.5,0.15,0.2,0.15]
    )

    # Panel 1: Candlestick + Bollinger
    fig.add_trace(go.Candlestick(
        x=df['Date'],
        open=df['Open'], high=df['High'],
        low=df['Low'],   close=df['Close'],
        increasing_line_color='#00e5a0',
        decreasing_line_color='#ff4757',
        name='Price'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['MA_20'],
        line=dict(color='#0080ff', width=1),
        name='MA20'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['BB_Upper'],
        line=dict(color='#ffb800',
                  width=1, dash='dash'),
        name='BB Upper'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['BB_Lower'],
        fill='tonexty',
        fillcolor='rgba(255,184,0,0.05)',
        line=dict(color='#ffb800',
                  width=1, dash='dash'),
        name='BB Lower'
    ), row=1, col=1)

    # Panel 2: Volume
    colors_vol = [
        '#00e5a0' if c >= o else '#ff4757'
        for c, o in zip(df['Close'], df['Open'])
    ]
    fig.add_trace(go.Bar(
        x=df['Date'], y=df['Volume'],
        marker_color=colors_vol,
        name='Volume'
    ), row=2, col=1)

    # Panel 3: RSI
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['RSI'],
        line=dict(color='#ff7b72', width=1.5),
        name='RSI'
    ), row=3, col=1)
    fig.add_hline(
        y=70, line_dash="dash",
        line_color="red", row=3, col=1
    )
    fig.add_hline(
        y=30, line_dash="dash",
        line_color="green", row=3, col=1
    )

    # Panel 4: MACD
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['MACD'],
        line=dict(color='#0080ff', width=1),
        name='MACD'
    ), row=4, col=1)
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['Signal'],
        line=dict(color='#ffb800', width=1),
        name='Signal'
    ), row=4, col=1)

    colors_macd = [
        '#00e5a0' if v >= 0 else '#ff4757'
        for v in df['MACD_Hist']
    ]
    fig.add_trace(go.Bar(
        x=df['Date'], y=df['MACD_Hist'],
        marker_color=colors_macd,
        name='Histogram'
    ), row=4, col=1)

    fig.update_layout(
        template    = 'plotly_dark',
        height      = 900,
        showlegend  = True,
        xaxis_rangeslider_visible = False
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    # Current indicator values
    st.divider()
    st.subheader("📋 Current Indicator Values")

    i1, i2, i3, i4 = st.columns(4)
    rsi_val  = df['RSI'].iloc[-1]
    macd_val = df['MACD'].iloc[-1]
    bb_pct   = (
        (df['Close'].iloc[-1] - df['BB_Lower'].iloc[-1]) /
        (df['BB_Upper'].iloc[-1] - df['BB_Lower'].iloc[-1])
    ) * 100

    rsi_signal = (
        "Overbought ⚠️" if rsi_val > 70
        else "Oversold 💡" if rsi_val < 30
        else "Neutral ✅"
    )

    i1.metric("RSI",    f"{rsi_val:.1f}",   rsi_signal)
    i2.metric("MACD",   f"{macd_val:.3f}")
    i3.metric("BB %",   f"{bb_pct:.1f}%")
    i4.metric("MA20",   f"${df['MA_20'].iloc[-1]:.2f}")