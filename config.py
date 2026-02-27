"""
Central configuration for the Financial Market Forecasting Dashboard.
"""

import os

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models", "saved")

# Ensure directories exist
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    os.makedirs(_dir, exist_ok=True)

# ── Database ─────────────────────────────────────────────────────────────────
SQLITE_DB_PATH = os.path.join(PROCESSED_DATA_DIR, "market_data.db")
SQLALCHEMY_URI = f"sqlite:///{SQLITE_DB_PATH}"

# ── Data Generation ─────────────────────────────────────────────────────────
NUM_RECORDS = 250_000
START_DATE = "2015-01-01"
END_DATE = "2025-06-30"
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "TSLA", "JPM",
    "V", "JNJ", "WMT", "PG", "MA", "UNH", "HD", "DIS", "BAC", "XOM",
    "KO", "PFE", "CSCO", "ABT", "NFLX", "INTC", "AMD", "CRM", "ORCL",
    "QCOM", "TXN", "AVGO", "LLY", "MRK", "CVX", "ABBV", "TMO", "ACN",
    "DHR", "NEE", "LIN", "LOW", "COST", "MDT", "UPS", "HON", "PM",
    "SBUX", "GS", "BLK", "AXP", "CAT",
]
SECTORS = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "AMZN": "Consumer Discretionary", "META": "Technology", "NVDA": "Technology",
    "TSLA": "Consumer Discretionary", "JPM": "Financials", "V": "Financials",
    "JNJ": "Healthcare", "WMT": "Consumer Staples", "PG": "Consumer Staples",
    "MA": "Financials", "UNH": "Healthcare", "HD": "Consumer Discretionary",
    "DIS": "Communication Services", "BAC": "Financials", "XOM": "Energy",
    "KO": "Consumer Staples", "PFE": "Healthcare", "CSCO": "Technology",
    "ABT": "Healthcare", "NFLX": "Communication Services", "INTC": "Technology",
    "AMD": "Technology", "CRM": "Technology", "ORCL": "Technology",
    "QCOM": "Technology", "TXN": "Technology", "AVGO": "Technology",
    "LLY": "Healthcare", "MRK": "Healthcare", "CVX": "Energy",
    "ABBV": "Healthcare", "TMO": "Healthcare", "ACN": "Technology",
    "DHR": "Healthcare", "NEE": "Utilities", "LIN": "Materials",
    "LOW": "Consumer Discretionary", "COST": "Consumer Staples",
    "MDT": "Healthcare", "UPS": "Industrials", "HON": "Industrials",
    "PM": "Consumer Staples", "SBUX": "Consumer Discretionary",
    "GS": "Financials", "BLK": "Financials", "AXP": "Financials",
    "CAT": "Industrials",
}

# ── Model Parameters ────────────────────────────────────────────────────────
ARIMA_ORDER_RANGE = {
    "p": range(0, 4),
    "d": range(0, 3),
    "q": range(0, 4),
}
FORECAST_HORIZON = 30          # trading days to forecast
TRAIN_TEST_SPLIT = 0.8         # 80/20 split
TARGET_MAPE = 8.5              # target MAPE percentage

# ── Dashboard ────────────────────────────────────────────────────────────────
DASHBOARD_HOST = "0.0.0.0"
DASHBOARD_PORT = 8050
DASHBOARD_DEBUG = False
