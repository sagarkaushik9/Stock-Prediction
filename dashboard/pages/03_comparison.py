# dashboard/pages/03_comparison.py

import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import os

BASE_URL = "http://localhost:5000"
ROOT     = "C:/Users/sagar/Documents/stock-prediction"

st.set_page_config(
    page_title = "Model Comparison",
    page_icon  = "🏆",
    layout     = "wide"
)

st.title("🏆 Model Comparison")
st.caption(
    "LSTM vs Linear Regression performance"
)
st.divider()

# Load saved results
results_path = (
    f"{ROOT}/data/processed/model_results.csv"
)

if os.path.exists(results_path):
    df = pd.read_csv(results_path)

    # Summary metrics
    st.subheader("📊 Overall Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Avg LSTM RMSE",
        f"{df['LSTM_RMSE'].mean():.2f}"
    )
    c2.metric(
        "Avg LR RMSE",
        f"{df['LR_RMSE'].mean():.2f}"
    )
    c3.metric(
        "Avg LSTM R²",
        f"{df['LSTM_R2'].mean():.4f}"
    )
    c4.metric(
        "LSTM Wins",
        f"{df['LSTM_Wins'].sum()}/{len(df)}"
    )

    st.divider()

    # RMSE comparison chart
    fig = go.Figure()
    fig.add_trace(go.Bar(
        name='Linear Regression',
        x=df['Ticker'],
        y=df['LR_RMSE'],
        marker_color='#0080ff',
        text=df['LR_RMSE'].round(2),
        textposition='auto'
    ))
    fig.add_trace(go.Bar(
        name='LSTM',
        x=df['Ticker'],
        y=df['LSTM_RMSE'],
        marker_color='#00e5a0',
        text=df['LSTM_RMSE'].round(2),
        textposition='auto'
    ))
    fig.update_layout(
        barmode     = 'group',
        template    = 'plotly_dark',
        title       = 'RMSE Comparison (Lower is Better)',
        xaxis_title = 'Stock',
        yaxis_title = 'RMSE',
        height      = 400
    )
    st.plotly_chart(fig, use_container_width=True)

    # R² comparison
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        name='Linear Regression',
        x=df['Ticker'],
        y=df['LR_R2'],
        marker_color='#0080ff'
    ))
    fig2.add_trace(go.Bar(
        name='LSTM',
        x=df['Ticker'],
        y=df['LSTM_R2'],
        marker_color='#00e5a0'
    ))
    fig2.update_layout(
        barmode     = 'group',
        template    = 'plotly_dark',
        title       = 'R² Score (Higher is Better)',
        xaxis_title = 'Stock',
        yaxis_title = 'R² Score',
        height      = 400
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Full results table
    st.subheader("📋 Detailed Results")
    st.dataframe(
        df, use_container_width=True,
        hide_index=True
    )

else:
    st.warning(
        "model_results.csv not found! "
        "Run Step 3 notebook first."
    )