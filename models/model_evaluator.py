"""
Model Evaluation and Comparison Framework.

Compares ARIMA and Prophet forecasting results across
multiple tickers using MAPE, RMSE, and MAE metrics.
"""

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from config import SQLALCHEMY_URI, TARGET_MAPE
from models.arima_model import run_arima_forecast
from models.prophet_model import run_prophet_forecast


def evaluate_models(tickers: list = None, n_tickers: int = 5) -> dict:
    """
    Run both ARIMA and Prophet models, then compare results.

    Args:
        tickers:    Specific tickers to evaluate. If None, picks top n_tickers by volume.
        n_tickers:  Number of tickers to evaluate if tickers is None.

    Returns:
        Dictionary with per-ticker and aggregate comparison results.
    """
    print("=" * 60)
    print("  MODEL EVALUATION & COMPARISON")
    print("=" * 60)

    # Load processed data
    engine = create_engine(SQLALCHEMY_URI)
    df = pd.read_sql("SELECT * FROM market_data", engine, parse_dates=["date"])
    engine.dispose()

    # Select tickers
    if tickers is None:
        top_tickers = (
            df.groupby("ticker")["volume"]
            .sum()
            .nlargest(n_tickers)
            .index.tolist()
        )
        tickers = top_tickers

    print(f"\n   Evaluating tickers: {tickers}")

    results = {"arima": {}, "prophet": {}, "comparison": []}

    for ticker in tickers:
        # Run ARIMA
        try:
            arima_result = run_arima_forecast(df, ticker)
            results["arima"][ticker] = arima_result
        except Exception as e:
            print(f"   ❌ ARIMA failed for {ticker}: {e}")
            results["arima"][ticker] = None

        # Run Prophet
        try:
            prophet_result = run_prophet_forecast(df, ticker)
            results["prophet"][ticker] = prophet_result
        except Exception as e:
            print(f"   ❌ Prophet failed for {ticker}: {e}")
            results["prophet"][ticker] = None

        # Compare
        if results["arima"][ticker] and results["prophet"][ticker]:
            comparison = {
                "ticker": ticker,
                "arima_mape": results["arima"][ticker]["metrics"]["mape"],
                "prophet_mape": results["prophet"][ticker]["metrics"]["mape"],
                "arima_rmse": results["arima"][ticker]["metrics"]["rmse"],
                "prophet_rmse": results["prophet"][ticker]["metrics"]["rmse"],
                "arima_mae": results["arima"][ticker]["metrics"]["mae"],
                "prophet_mae": results["prophet"][ticker]["metrics"]["mae"],
                "best_model": (
                    "ARIMA"
                    if results["arima"][ticker]["metrics"]["mape"]
                    < results["prophet"][ticker]["metrics"]["mape"]
                    else "Prophet"
                ),
            }
            results["comparison"].append(comparison)

    # Aggregate metrics
    if results["comparison"]:
        comp_df = pd.DataFrame(results["comparison"])
        avg_arima_mape = comp_df["arima_mape"].mean()
        avg_prophet_mape = comp_df["prophet_mape"].mean()

        print(f"\n{'='*60}")
        print("  EVALUATION SUMMARY")
        print(f"{'='*60}")
        print(f"   Avg ARIMA  MAPE: {avg_arima_mape:.2f}%")
        print(f"   Avg Prophet MAPE: {avg_prophet_mape:.2f}%")
        print(f"   Target MAPE:     {TARGET_MAPE}%")
        print(f"   Best overall:    {'ARIMA' if avg_arima_mape < avg_prophet_mape else 'Prophet'}")
        print(f"\n{comp_df.to_string(index=False)}")

        results["summary"] = {
            "avg_arima_mape": round(avg_arima_mape, 2),
            "avg_prophet_mape": round(avg_prophet_mape, 2),
            "target_mape": TARGET_MAPE,
            "comparison_df": comp_df,
        }

    return results


if __name__ == "__main__":
    evaluate_models(n_tickers=3)
