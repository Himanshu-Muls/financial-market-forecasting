"""
ETL Transformation Functions.

Reusable data cleaning and feature engineering functions
for financial market data.
"""

import numpy as np
import pandas as pd


def clean_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the dataset."""
    print("   🧹 Cleaning null values...")

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Forward-fill price columns (common in financial data)
    price_cols = ["open", "high", "low", "close"]
    for col in price_cols:
        if col in df.columns:
            df[col] = df.groupby("ticker")[col].ffill()
            df[col] = df.groupby("ticker")[col].bfill()

    # Fill volume with median per ticker
    if "volume" in df.columns:
        df["volume"] = df.groupby("ticker")["volume"].transform(
            lambda x: x.fillna(x.median())
        )

    # Fill remaining numeric with 0
    for col in numeric_cols:
        if col not in price_cols and col != "volume":
            df[col] = df[col].fillna(0)

    return df


def remove_outliers(df: pd.DataFrame, column: str = "daily_return",
                    n_std: float = 4.0) -> pd.DataFrame:
    """Remove statistical outliers using z-score method."""
    print(f"   📊 Removing outliers from '{column}' (>{n_std} std)...")
    before = len(df)

    stats = df.groupby("ticker")[column].transform(
        lambda x: (x - x.mean()) / x.std()
    )
    df = df[stats.abs() <= n_std].copy()

    removed = before - len(df)
    print(f"      Removed {removed:,} outlier records ({removed/before*100:.2f}%)")
    return df


def normalize_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Add normalized (0-1 scaled) price columns per ticker for comparison."""
    print("   📏 Normalizing prices per ticker...")

    for col in ["open", "high", "low", "close"]:
        norm_col = f"{col}_norm"
        df[norm_col] = df.groupby("ticker")[col].transform(
            lambda x: (x - x.min()) / (x.max() - x.min() + 1e-8)
        )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create derived features for analysis and modeling."""
    print("   🔧 Engineering features...")

    # Price spread as % of close
    df["price_spread_pct"] = ((df["high"] - df["low"]) / df["close"] * 100).round(4)

    # Price momentum (rate of change over 10 days)
    df["momentum_10d"] = df.groupby("ticker")["close"].transform(
        lambda x: x.pct_change(periods=10)
    )

    # Relative volume (vs 20-day average)
    df["relative_volume"] = df.groupby("ticker")["volume"].transform(
        lambda x: x / x.rolling(20).mean()
    )

    # RSI (Relative Strength Index) - 14-day
    def _calc_rsi(series, period=14):
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()
        rs = avg_gain / (avg_loss + 1e-8)
        return 100 - (100 / (1 + rs))

    df["rsi_14"] = df.groupby("ticker")["close"].transform(_calc_rsi)

    # Bollinger Band width
    df["bb_middle"] = df.groupby("ticker")["close"].transform(
        lambda x: x.rolling(20).mean()
    )
    bb_std = df.groupby("ticker")["close"].transform(
        lambda x: x.rolling(20).std()
    )
    df["bb_upper"] = df["bb_middle"] + 2 * bb_std
    df["bb_lower"] = df["bb_middle"] - 2 * bb_std
    df["bb_width"] = ((df["bb_upper"] - df["bb_lower"]) / df["bb_middle"] * 100).round(4)

    # Year, month, quarter columns for analysis
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter

    return df


def validate_data(df: pd.DataFrame) -> bool:
    """Run validation checks on processed data."""
    print("   ✅ Validating processed data...")
    checks_passed = True

    # No nulls in critical columns
    critical_cols = ["date", "ticker", "sector", "open", "high", "low", "close", "volume"]
    for col in critical_cols:
        if df[col].isna().any():
            print(f"      ❌ Found NaN in critical column: {col}")
            checks_passed = False

    # Price sanity: high >= low
    invalid_prices = (df["high"] < df["low"]).sum()
    if invalid_prices > 0:
        print(f"      ❌ Found {invalid_prices} records where high < low")
        checks_passed = False

    # Volume must be positive
    neg_volume = (df["volume"] <= 0).sum()
    if neg_volume > 0:
        print(f"      ⚠️  Found {neg_volume} records with non-positive volume")

    if checks_passed:
        print("      ✅ All validation checks passed!")

    return checks_passed
