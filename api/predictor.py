
import numpy as np
import pandas as pd
import pickle
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
from datetime import datetime, timedelta

ROOT = "C:/Users/sagar/Documents/stock-prediction"

# US Stocks — no suffix needed
TICKER_MAP = {
    "AAPL":  "AAPL",
    "TSLA":  "TSLA",
    "MSFT":  "MSFT",
    "GOOGL": "GOOGL",
    "AMZN":  "AMZN",
    "META":  "META",
    "NVDA":  "NVDA",
    "NFLX":  "NFLX"
}

LSTM_FEATURES = [
    'Close','Open','High','Low','Volume',
    'MA_7','MA_21','MA_50',
    'RSI','MACD','MACD_Signal',
    'BB_Upper','BB_Lower','BB_Width',
    'Daily_Return','Volatility_7',
    'Volume_Ratio','BB_Percent'
]

LR_FEATURES = [
    'Open','High','Low','Volume',
    'MA_7','MA_21','MA_50',
    'RSI','MACD','MACD_Signal',
    'BB_Upper','BB_Lower','BB_Width',
    'Daily_Return','Volatility_7',
    'Volume_Ratio'
]

LOOKBACK = 60
def find_model_file(ticker, file_type):
    models_dir = f"{ROOT}/models/v1"
    clean      = ticker.replace('.NS','').upper()

    if not os.path.exists(models_dir):
        return None

    for f in os.listdir(models_dir):
        fu = f.upper()
        if file_type == 'lstm':
            if (clean in fu and
                f.endswith('.h5') and
                'LSTM' in fu):
                return f"{models_dir}/{f}"
        elif file_type == 'scaler':
            if (clean in fu and
                'SCALER' in fu and
                f.endswith('.pkl')):
                return f"{models_dir}/{f}"
        elif file_type == 'linear':
            if (clean in fu and
                'LINEAR' in fu and
                f.endswith('.pkl')):
                return f"{models_dir}/{f}"
    return None


def add_indicators(df):
    df = df.copy()
    for col in ['Open','High','Low','Close']:
        df[col] = pd.to_numeric(
            df[col], errors='coerce'
        )
        df[col] = df[col].fillna(method='ffill')
        df[col] = df[col].fillna(method='bfill')
    df['Volume'] = pd.to_numeric(
        df['Volume'], errors='coerce'
    )
    df['Volume'] = df['Volume'].fillna(
        df['Volume'].median()
    )
    df['MA_7']  = df['Close'].rolling(7).mean()
    df['MA_21'] = df['Close'].rolling(21).mean()
    df['MA_50'] = df['Close'].rolling(50).mean()
    ema12 = df['Close'].ewm(
        span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(
        span=26, adjust=False).mean()
    df['MACD']        = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(
        span=9, adjust=False).mean()
    delta = df['Close'].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    df['RSI'] = 100 - (100/(1+gain/loss))
    sma20          = df['Close'].rolling(20).mean()
    std20          = df['Close'].rolling(20).std()
    df['BB_Upper'] = sma20 + (2*std20)
    df['BB_Lower'] = sma20 - (2*std20)
    df['BB_Width'] = df['BB_Upper'] - df['BB_Lower']
    df['BB_Percent'] = (
        (df['Close'] - df['BB_Lower']) /
        df['BB_Width']
    )
    df['Daily_Return'] = df['Close'].pct_change()
    df['Volume_MA']    = df['Volume'].rolling(20).mean()
    df['Volume_Ratio'] = df['Volume']/df['Volume_MA']
    df['Volatility_7'] = (
        df['Daily_Return'].rolling(7).std()
    )
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def fetch_data(ticker_yf, days=400):
    """Fetch stock data using most reliable method."""
    import yfinance as yf

    print(f"Fetching {ticker_yf}...")

    # Method 1: yf.download (most reliable)
    try:
        df = yf.download(
            ticker_yf,
            period="2y",
            progress=False,
            auto_adjust=True
        )

        if len(df) > 10:
            df = df.reset_index()

            # Fix column names
            if isinstance(df.columns,
                          pd.MultiIndex):
                df.columns = [
                    col[0] if col[1] == ''
                    else col[0]
                    for col in df.columns
                ]

            df['Date'] = pd.to_datetime(df['Date'])
            if hasattr(df['Date'].dt, 'tz') and \
               df['Date'].dt.tz is not None:
                df['Date'] = \
                    df['Date'].dt.tz_localize(None)

            # Keep needed columns
            keep = [
                'Date','Open','High',
                'Low','Close','Volume'
            ]
            available = [
                c for c in keep if c in df.columns
            ]
            df = df[available]
            df = df.dropna()
            print(f"  Got {len(df)} rows")
            return df

    except Exception as e:
        print(f"  Method 1 failed: {e}")

    # Method 2: Ticker history
    try:
        stock = yf.Ticker(ticker_yf)
        df    = stock.history(period="2y")

        if len(df) > 10:
            df = df.reset_index()
            df['Date'] = pd.to_datetime(df['Date'])
            if df['Date'].dt.tz is not None:
                df['Date'] = \
                    df['Date'].dt.tz_localize(None)
            keep = [
                'Date','Open','High',
                'Low','Close','Volume'
            ]
            available = [
                c for c in keep if c in df.columns
            ]
            df = df[available]
            print(f"  Got {len(df)} rows")
            return df

    except Exception as e:
        print(f"  Method 2 failed: {e}")

    print(f"  All methods failed!")
    return pd.DataFrame()

def predict_lstm(ticker):
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler

        clean     = ticker.upper()
        ticker_yf = TICKER_MAP.get(clean, clean)

        # Fetch data
        df = fetch_data(ticker_yf, days=400)
        if df.empty:
            return {'error': 'Could not fetch data'}

        df = add_indicators(df)
        print(f"Rows after indicators: {len(df)}")

        # Retry with more days if needed
        if len(df) < LOOKBACK:
            df = add_indicators(
                fetch_data(ticker_yf, days=600)
            )

        if len(df) < LOOKBACK:
            return {
                'error': (
                    f'Not enough data: '
                    f'{len(df)} rows'
                )
            }

        # Find files
        model_path  = find_model_file(clean,'lstm')
        scaler_path = find_model_file(clean,'scaler')

        if not model_path:
            return {
                'error': (
                    f'No LSTM model for {clean}. '
                    f'Run Step 3 notebook!'
                )
            }
        if not scaler_path:
            return {
                'error': f'No scaler for {clean}'
            }

        print(f"Model : "
              f"{os.path.basename(model_path)}")
        print(f"Scaler: "
              f"{os.path.basename(scaler_path)}")

        # Load
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        model = tf.keras.models.load_model(
            model_path
        )

        # Features
        available = [
            col for col in LSTM_FEATURES
            if col in df.columns
        ]

        # Scale
        try:
            scaled = scaler.transform(df[available])
        except Exception:
            scaler = MinMaxScaler()
            scaler.fit(df[available])
            scaled = scaler.transform(df[available])

        # Predict
        seq        = scaled[-LOOKBACK:].reshape(
            1, LOOKBACK, len(available)
        )
        ps         = model.predict(
            seq, verbose=0
        )[0][0]
        n          = len(available)
        dummy      = np.zeros((1,n))
        dummy[0,0] = ps
        pred       = float(
            scaler.inverse_transform(dummy)[0][0]
        )

        current = float(df['Close'].iloc[-1])
        change  = pred - current
        pct     = (change/current)*100

        return {
            'ticker':          clean,
            'model':           'lstm',
            'current_price':   round(current, 2),
            'predicted_price': round(pred, 2),
            'change':          round(change, 2),
            'change_pct':      round(pct, 2),
            'currency':        'USD',
            'data_points':     len(df),
            'signal': (
                'BUY'  if pct > 1  else
                'SELL' if pct < -1 else
                'HOLD'
            )
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'error': str(e)}


def predict_linear(ticker):
    try:
        clean     = ticker.upper()
        ticker_yf = TICKER_MAP.get(clean, clean)

        df = fetch_data(ticker_yf, days=400)
        if df.empty:
            return {'error': 'Could not fetch data'}

        df = add_indicators(df)

        model_path = find_model_file(clean,'linear')
        if not model_path:
            return {
                'error': (
                    f'No linear model for {clean}. '
                    f'Run Step 3 notebook!'
                )
            }

        with open(model_path,'rb') as f:
            model = pickle.load(f)

        available = [
            col for col in LR_FEATURES
            if col in df.columns
        ]
        X       = df[available].tail(1).values
        pred    = float(model.predict(X)[0])
        current = float(df['Close'].iloc[-1])
        change  = pred - current
        pct     = (change/current)*100

        return {
            'ticker':          clean,
            'model':           'linear',
            'current_price':   round(current, 2),
            'predicted_price': round(pred, 2),
            'change':          round(change, 2),
            'change_pct':      round(pct, 2),
            'currency':        'USD',
            'data_points':     len(df),
            'signal': (
                'BUY'  if pct > 1  else
                'SELL' if pct < -1 else
                'HOLD'
            )
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'error': str(e)}


if __name__ == '__main__':
    print("Testing predictor with US stocks...\n")
    result = predict_lstm("AAPL")
    print(f"Result: {result}")