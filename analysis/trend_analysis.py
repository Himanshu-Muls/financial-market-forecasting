"""
Trend Analysis Engine.

Performs sector-wise decomposition, moving average analysis,
and growth rate calculations on financial market data.
"""

import numpy as np
import pandas as pd
from scipy import stats


def sector_trend_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute sector-level trend summary statistics.

    Returns DataFrame with avg close, total volume, avg daily return,
    avg volatility, and YoY growth per sector.
    """
    summary = df.groupby("sector").agg(
        avg_close=("close", "mean"),
        total_volume=("volume", "sum"),
        avg_daily_return=("daily_return", "mean"),
        avg_volatility=("volatility_20d", "mean"),
        ticker_count=("ticker", "nunique"),
        record_count=("close", "count"),
    ).round(4)

    return summary.sort_values("avg_close", ascending=False)


def monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly aggregate trends across the market.

    Returns DataFrame with monthly avg close, volume, return, and volatility.
    """
    monthly = df.groupby([df["date"].dt.to_period("M")]).agg(
        avg_close=("close", "mean"),
        total_volume=("volume", "sum"),
        avg_return=("daily_return", "mean"),
        avg_volatility=("volatility_20d", "mean"),
    ).round(4)
    monthly.index = monthly.index.to_timestamp()
    return monthly


def sector_monthly_trends(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly trends broken down by sector."""
    sector_monthly = df.groupby(
        [df["date"].dt.to_period("M"), "sector"]
    ).agg(
        avg_close=("close", "mean"),
        total_volume=("volume", "sum"),
        avg_return=("daily_return", "mean"),
    ).round(4)
    sector_monthly.index = sector_monthly.index.set_levels(
        sector_monthly.index.levels[0].to_timestamp(), level=0
    )
    return sector_monthly.reset_index()


def compute_growth_rates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Year-over-Year (YoY) and Quarter-over-Quarter (QoQ)
    growth rates per ticker.
    """
    # Yearly average close per ticker
    yearly = df.groupby(["ticker", "year"])["close"].mean().reset_index()
    yearly = yearly.sort_values(["ticker", "year"])
    yearly["yoy_growth"] = yearly.groupby("ticker")["close"].pct_change() * 100

    # Quarterly average close per ticker
    quarterly = df.groupby(["ticker", "year", "quarter"])["close"].mean().reset_index()
    quarterly = quarterly.sort_values(["ticker", "year", "quarter"])
    quarterly["qoq_growth"] = quarterly.groupby("ticker")["close"].pct_change() * 100

    return {
        "yearly": yearly.round(2),
        "quarterly": quarterly.round(2),
    }


def trend_decomposition(series: pd.Series, period: int = 252) -> dict:
    """
    Decompose a time series into trend, seasonal, and residual components
    using a simple moving average approach.

    Args:
        series: Close price time series.
        period: Seasonal period (252 = ~1 trading year).

    Returns:
        Dict with trend, seasonal, and residual arrays.
    """
    # Trend: centered moving average
    trend = series.rolling(window=period, center=True).mean()

    # Detrended
    detrended = series - trend

    # Seasonal: average of detrended at each period position
    seasonal = detrended.groupby(detrended.index % period).transform("mean")

    # Residual
    residual = series - trend - seasonal

    return {
        "original": series,
        "trend": trend,
        "seasonal": seasonal,
        "residual": residual,
    }


def ticker_performance_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank tickers by overall performance metrics.

    Returns DataFrame sorted by cumulative return.
    """
    perf = df.groupby("ticker").agg(
        first_close=("close", "first"),
        last_close=("close", "last"),
        avg_return=("daily_return", "mean"),
        avg_volatility=("volatility_20d", "mean"),
        max_drawdown=("close", lambda x: ((x / x.cummax()) - 1).min()),
        total_volume=("volume", "sum"),
    )

    perf["cumulative_return_pct"] = (
        (perf["last_close"] - perf["first_close"]) / perf["first_close"] * 100
    ).round(2)

    perf["sharpe_ratio"] = (
        perf["avg_return"] / (perf["avg_volatility"] + 1e-8) * np.sqrt(252)
    ).round(4)

    return perf.sort_values("cumulative_return_pct", ascending=False).round(4)


def run_trend_analysis(df: pd.DataFrame) -> dict:
    """
    Execute full trend analysis pipeline.

    Returns dict with all analysis results.
    """
    print("\n" + "=" * 60)
    print("  TREND ANALYSIS")
    print("=" * 60)

    results = {}

    results["sector_summary"] = sector_trend_summary(df)
    print(f"   ✅ Sector summary: {len(results['sector_summary'])} sectors")

    results["monthly_trends"] = monthly_trends(df)
    print(f"   ✅ Monthly trends: {len(results['monthly_trends'])} months")

    results["sector_monthly"] = sector_monthly_trends(df)
    print(f"   ✅ Sector-monthly trends: {len(results['sector_monthly'])} rows")

    results["growth_rates"] = compute_growth_rates(df)
    print(f"   ✅ Growth rates computed (YoY + QoQ)")

    results["performance_ranking"] = ticker_performance_ranking(df)
    print(f"   ✅ Performance ranking: {len(results['performance_ranking'])} tickers")

    return results
