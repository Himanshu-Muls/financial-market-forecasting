"""
Real Financial Market Data Fetcher.

Downloads historical OHLCV data for 50 major tickers from Yahoo Finance
using yfinance, adds sector metadata and technical indicators, and
saves the result to CSV for the ETL pipeline.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import os

from config import TICKERS, SECTORS, START_DATE, END_DATE, RAW_DATA_DIR


def fetch_data() -> pd.DataFrame:
    """
    Fetch real historical market data from Yahoo Finance.

    Returns:
        pd.DataFrame with columns:
            date, ticker, sector, open, high, low, close, volume,
            daily_return, volatility_20d, ma_50, ma_200
    """
    print("🔄 Fetching real financial market data from Yahoo Finance...")
    print(f"   Tickers: {len(TICKERS)}, Date range: {START_DATE} → {END_DATE}")

    all_records = []
    failed_tickers = []

    for i, ticker in enumerate(TICKERS, 1):
        try:
            print(f"   [{i}/{len(TICKERS)}] Downloading {ticker}...", end=" ")
            data = yf.download(
                ticker,
                start=START_DATE,
                end=END_DATE,
                progress=False,
                auto_adjust=True,
            )

            if data.empty:
                print("⚠️ No data returned, skipping.")
                failed_tickers.append(ticker)
                continue

            # Flatten MultiIndex columns if present (yfinance sometimes returns them)
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            # Build ticker dataframe
            ticker_df = pd.DataFrame({
                "date": data.index,
                "ticker": ticker,
                "sector": SECTORS.get(ticker, "Unknown"),
                "open": data["Open"].round(2).values,
                "high": data["High"].round(2).values,
                "low": data["Low"].round(2).values,
                "close": data["Close"].round(2).values,
                "volume": data["Volume"].astype(int).values,
            })

            # Compute technical indicators
            ticker_df["daily_return"] = ticker_df["close"].pct_change()
            ticker_df["volatility_20d"] = ticker_df["daily_return"].rolling(20).std()
            ticker_df["ma_50"] = ticker_df["close"].rolling(50).mean().round(2)
            ticker_df["ma_200"] = ticker_df["close"].rolling(200).mean().round(2)

            all_records.append(ticker_df)
            print(f"✅ {len(ticker_df):,} records")

        except Exception as e:
            print(f"❌ Error: {e}")
            failed_tickers.append(ticker)

    if not all_records:
        raise RuntimeError("No data was fetched for any ticker. Check your internet connection.")

    df = pd.concat(all_records, ignore_index=True)

    # Drop rows with NaN from rolling calculations (first ~200 rows per ticker)
    df.dropna(subset=["volatility_20d", "ma_50", "ma_200"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"\n✅ Fetched {len(df):,} real market records for "
          f"{df['ticker'].nunique()} tickers")

    if failed_tickers:
        print(f"⚠️  Failed tickers ({len(failed_tickers)}): {failed_tickers}")

    return df


def save_raw_data(df: pd.DataFrame) -> str:
    """Save fetched data to CSV in the raw data directory."""
    filepath = os.path.join(RAW_DATA_DIR, "market_data_raw.csv")
    df.to_csv(filepath, index=False)
    print(f"💾 Saved raw data to {filepath}")
    return filepath


if __name__ == "__main__":
    df = fetch_data()
    save_raw_data(df)
    print(f"\nDataset shape: {df.shape}")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"Tickers: {df['ticker'].nunique()}")
    print(f"\nSample:\n{df.head()}")
