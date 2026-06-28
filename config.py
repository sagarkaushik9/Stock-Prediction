
# config.py - Central configuration

# Stocks
TICKERS = ["AAPL", "TSLA", "MSFT", "GOOGL",
           "AMZN", "META", "NVDA", "NFLX"]

# Date Range
START_DATE = "2014-01-01"
END_DATE   = "2024-12-31"

# Paths
RAW_DATA_PATH       = "data/raw/"
PROCESSED_DATA_PATH = "data/processed/"
SENTIMENT_DATA_PATH = "data/sentiment/"
MODEL_PATH          = "models/"
LOG_PATH            = "logs/"

# Model Parameters
LOOKBACK         = 60
TEST_SPLIT       = 0.20
VALIDATION_SPLIT = 0.15
BATCH_SIZE       = 64
EPOCHS           = 200
LEARNING_RATE    = 0.001

# Feature Columns
FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "MA_7", "MA_21", "MA_50",
    "RSI", "MACD", "MACD_Signal",
    "BB_Upper", "BB_Lower", "BB_Width",
    "Daily_Return", "Volatility_10",
    "Volume_Ratio", "Price_Range"
]

TARGET_COL = "Close"
