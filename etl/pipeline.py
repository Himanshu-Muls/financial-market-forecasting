"""
ETL Pipeline for Financial Market Data.

Orchestrates the Extract → Transform → Load workflow:
  - Extract:   Read raw CSV data
  - Transform: Clean, validate, and engineer features
  - Load:      Store processed data into SQLite
"""

import os
import pandas as pd
from sqlalchemy import create_engine

from config import RAW_DATA_DIR, SQLALCHEMY_URI
from etl.transformers import (
    clean_nulls,
    remove_outliers,
    normalize_prices,
    engineer_features,
    validate_data,
)


def extract(filepath: str = None) -> pd.DataFrame:
    """
    Extract: Read raw financial data from CSV.

    Args:
        filepath: Path to CSV file. Defaults to raw/market_data_raw.csv.

    Returns:
        Raw DataFrame.
    """
    if filepath is None:
        filepath = os.path.join(RAW_DATA_DIR, "market_data_raw.csv")

    print(f"📥 EXTRACT: Reading data from {filepath}")
    df = pd.read_csv(filepath, parse_dates=["date"])
    print(f"   Loaded {len(df):,} records, {df['ticker'].nunique()} tickers")
    return df


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform: Clean, validate, and enrich data.

    Steps:
      1. Clean null values
      2. Remove statistical outliers
      3. Normalize prices per ticker
      4. Engineer derived features
      5. Validate output

    Args:
        df: Raw DataFrame.

    Returns:
        Cleaned and enriched DataFrame.
    """
    print(f"\n🔄 TRANSFORM: Processing {len(df):,} records...")

    df = clean_nulls(df)
    df = remove_outliers(df, column="daily_return", n_std=4.0)
    df = normalize_prices(df)
    df = engineer_features(df)

    # Drop residual NaNs from rolling calculations
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    validate_data(df)

    print(f"   ✅ Transform complete: {len(df):,} clean records")
    return df


def load(df: pd.DataFrame, table_name: str = "market_data") -> None:
    """
    Load: Write processed data to SQLite database.

    Args:
        df:         Processed DataFrame.
        table_name: Target table name in the database.
    """
    print(f"\n📤 LOAD: Writing {len(df):,} records to database...")

    engine = create_engine(SQLALCHEMY_URI)
    df.to_sql(table_name, engine, if_exists="replace", index=False)

    # Verify row count
    with engine.connect() as conn:
        result = conn.execute(pd.io.sql.text(f"SELECT COUNT(*) FROM {table_name}"))
        count = result.scalar()

    print(f"   ✅ Loaded {count:,} records into '{table_name}' table")
    engine.dispose()


def run_pipeline(raw_filepath: str = None) -> pd.DataFrame:
    """
    Execute the full ETL pipeline.

    Args:
        raw_filepath: Optional path to raw CSV. Defaults to standard location.

    Returns:
        Processed DataFrame.
    """
    print("=" * 60)
    print("  FINANCIAL MARKET DATA — ETL PIPELINE")
    print("=" * 60)

    df = extract(raw_filepath)
    df = transform(df)
    load(df)

    print("\n" + "=" * 60)
    print(f"  ✅ PIPELINE COMPLETE — {len(df):,} records processed")
    print("=" * 60)
    return df


if __name__ == "__main__":
    run_pipeline()
