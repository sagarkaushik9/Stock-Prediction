# dashboard/pages/01_predictions.py

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import time

BASE_URL = "http://localhost:5000"

st.set_page_config(
    page_title = "Predictions",
    page_icon  = "🔮",
    layout     = "wide"
)

st.title("🔮 Stock Predictions")
st.caption("Real-time predictions using LSTM and Linear Regression")
st.divider()

STOCKS = [
    "AAPL","TSLA","MSFT","GOOGL",
    "AMZN","META","NVDA","NFLX"
]

# Model selector
col1, col2 = st.columns([1,3])
with col1:
    model = st.selectbox(
        "Model", ["lstm","linear"]
    )

# Predict all button
if st.button(
    "🚀 Predict All Stocks",
    type="primary",
    use_container_width=True
):
    results = []
    progress = st.progress(0)
    status   = st.empty()

    for i, ticker in enumerate(STOCKS):
        status.text(
            f"Predicting {ticker}... "
            f"({i+1}/{len(STOCKS)})"
        )
        try:
            res  = requests.post(
                f"{BASE_URL}/predict",
                json={
                    "ticker": ticker,
                    "model":  model
                },
                timeout=60
            )
            data = res.json()
            if 'error' not in data:
                results.append(data)
        except:
            pass
        progress.progress((i+1)/len(STOCKS))
        time.sleep(0.5)

    status.text("All predictions complete!")

    if results:
        st.divider()
        st.subheader("📊 Prediction Results")

        # Summary metrics
        buy_count  = sum(
            1 for r in results
            if r['signal']=='BUY'
        )
        sell_count = sum(
            1 for r in results
            if r['signal']=='SELL'
        )
        hold_count = sum(
            1 for r in results
            if r['signal']=='HOLD'
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("🟢 BUY Signals",  buy_count)
        m2.metric("🔴 SELL Signals", sell_count)
        m3.metric("🟡 HOLD Signals", hold_count)

        st.divider()

        # Results table
        df_results = pd.DataFrame(results)[[
            'ticker','current_price',
            'predicted_price',
            'change_pct','signal'
        ]]
        df_results.columns = [
            'Ticker','Current ($)',
            'Predicted ($)',
            'Change %','Signal'
        ]

        def color_signal(val):
            if val == 'BUY':
                return 'color: #00e5a0; font-weight: bold'
            if val == 'SELL':
                return 'color: #ff4757; font-weight: bold'
            return 'color: #ffb800; font-weight: bold'

        styled = df_results.style.applymap(
            color_signal, subset=['Signal']
        )
        st.dataframe(
            styled,
            use_container_width=True,
            hide_index=True
        )

        # Bar chart
        fig = go.Figure()
        colors = [
            '#00e5a0' if r['change_pct'] > 0
            else '#ff4757'
            for r in results
        ]
        fig.add_trace(go.Bar(
            x=[r['ticker'] for r in results],
            y=[r['change_pct'] for r in results],
            marker_color=colors,
            text=[
                f"{r['change_pct']:+.2f}%"
                for r in results
            ],
            textposition='auto'
        ))
        fig.update_layout(
            template    = 'plotly_dark',
            title       = 'Predicted Change % — All Stocks',
            xaxis_title = 'Stock',
            yaxis_title = 'Predicted Change (%)',
            height      = 400
        )
        st.plotly_chart(
            fig, use_container_width=True
        )