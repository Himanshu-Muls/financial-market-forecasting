"""
Synthetic Financial Market Data Generator.

Generates 250,000+ realistic stock market records with OHLCV data,
technical indicators, and sector metadata for 50 major tickers
spanning 2015–2025.
"""

import numpy as np
import pandas as pd
from config import TICKERS, SECTORS, START_DATE, END_DATE, NUM_RECORDS, RAW_DATA_DIR
import os


def _geometric_brownian_motion(s0, mu, sigma, n_days):
    """Simulate a stock price path using Geometric Brownian Motion."""
    dt = 1 / 252  # trading day fraction
    prices = [s0]
    for _ in range(n_days - 1):
        shock = np.random.normal(mu * dt, sigma * np.sqrt(dt))
        prices.append(prices[-1] * np.exp(shock))
    return np.array(prices)


def _generate_ohlcv(close_prices):
    """Generate Open, High, Low, Volume from a close-price series."""
    n = len(close_prices)
    # Open: previous close with small jitter
    open_prices = np.roll(close_prices, 1) * (1 + np.random.normal(0, 0.002, n))
    open_prices[0] = close_prices[0] * (1 + np.random.normal(0, 0.002))

    # High/Low: close ± random spread
    spread = np.abs(np.random.normal(0.005, 0.003, n))
    high_prices = np.maximum(open_prices, close_prices) * (1 + spread)
    low_prices = np.minimum(open_prices, close_prices) * (1 - spread)

    # Volume: log-normal distribution
    base_volume = np.random.lognormal(mean=15, sigma=0.8, size=n).astype(int)

    return open_prices, high_prices, low_prices, base_volume


def generate_data() -> pd.DataFrame:
    """
    Generate synthetic financial market data.

    Returns:
        pd.DataFrame with columns:
            date, ticker, sector, open, high, low, close, volume,
            daily_return, volatility_20d, ma_50, ma_200
    """
    print("🔄 Generating synthetic financial market data...")

    trading_dates = pd.bdate_range(start=START_DATE, end=END_DATE)
    n_dates = len(trading_dates)

    # Pre-calculate how many records per ticker to reach ~NUM_RECORDS
    records_per_ticker = n_dates  # each ticker gets all trading dates
    total_expected = records_per_ticker * len(TICKERS)
    print(f"   Tickers: {len(TICKERS)}, Trading days: {n_dates}, "
          f"Expected records: {total_expected:,}")

    all_records = []

    # Sector-level correlated market drift
    sector_drift = {}
    unique_sectors = list(set(SECTORS.values()))
    for sector in unique_sectors:
        # Each sector has a slightly different drift and volatility regime
        sector_drift[sector] = {
            "mu": np.random.uniform(0.05, 0.15),
            "sigma_base": np.random.uniform(0.15, 0.35),
        }

    for ticker in TICKERS:
        sector = SECTORS[ticker]
        sd = sector_drift[sector]

        # Ticker-specific parameters (within sector band)
        mu = sd["mu"] + np.random.normal(0, 0.02)
        sigma = sd["sigma_base"] + np.random.normal(0, 0.03)
        s0 = np.random.uniform(20, 500)  # initial price

        # Simulate close prices with GBM
        close_prices = _geometric_brownian_motion(s0, mu, max(sigma, 0.05), n_dates)

        # Add market regime shifts (2 or 3 regime changes)
        n_regimes = np.random.randint(2, 4)
        regime_points = sorted(np.random.choice(range(100, n_dates - 100), n_regimes, replace=False))
        for rp in regime_points:
            shock = np.random.choice([-1, 1]) * np.random.uniform(0.05, 0.20)
            close_prices[rp:] *= (1 + shock)

        # Generate OHLCV
        open_p, high_p, low_p, volume = _generate_ohlcv(close_prices)

        # Build dataframe for this ticker
        ticker_df = pd.DataFrame({
            "date": trading_dates,
            "ticker": ticker,
            "sector": sector,
            "open": np.round(open_p, 2),
            "high": np.round(high_p, 2),
            "low": np.round(low_p, 2),
            "close": np.round(close_prices, 2),
            "volume": volume,
        })

        # Compute technical features
        ticker_df["daily_return"] = ticker_df["close"].pct_change()
        ticker_df["volatility_20d"] = ticker_df["daily_return"].rolling(20).std()
        ticker_df["ma_50"] = ticker_df["close"].rolling(50).mean().round(2)
        ticker_df["ma_200"] = ticker_df["close"].rolling(200).mean().round(2)

        all_records.append(ticker_df)

    df = pd.concat(all_records, ignore_index=True)

    # Drop rows with NaN from rolling calcs (first 200 rows per ticker)
    df.dropna(subset=["volatility_20d", "ma_50", "ma_200"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"✅ Generated {len(df):,} financial market records")
    return df


def save_raw_data(df: pd.DataFrame) -> str:
    """Save generated data to CSV in the raw data directory."""
    filepath = os.path.join(RAW_DATA_DIR, "market_data_raw.csv")
    df.to_csv(filepath, index=False)
    print(f"💾 Saved raw data to {filepath}")
    return filepath


if __name__ == "__main__":
    df = generate_data()
    save_raw_data(df)
    print(f"\nDataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Tickers: {df['ticker'].nunique()}")
    print(f"\nSample:\n{df.head()}")
