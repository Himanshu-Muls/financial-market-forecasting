"""
Prophet Time-Series Forecasting Model.

Implements Facebook Prophet forecasting with seasonality
detection and market event handling for financial data.
"""

import warnings
import numpy as np
import pandas as pd
from prophet import Prophet
import pickle
import os

from config import FORECAST_HORIZON, TRAIN_TEST_SPLIT, MODELS_DIR

warnings.filterwarnings("ignore")


def prepare_prophet_data(series: pd.Series) -> pd.DataFrame:
    """Convert a time series to Prophet's expected format (ds, y)."""
    df = pd.DataFrame({
        "ds": series.index,
        "y": series.values,
    }).reset_index(drop=True)
    return df


def create_market_events() -> pd.DataFrame:
    """
    Create a DataFrame of major market events that affect financial time series.
    These act as 'holidays' in Prophet, capturing market shocks.
    """
    events = pd.DataFrame({
        "holiday": [
            "covid_crash", "covid_recovery", "fed_rate_hike_2022",
            "svb_crisis", "inflation_peak", "china_trade_war",
            "brexit", "us_election_2020", "us_election_2024",
            "dot_com_echo",
        ],
        "ds": pd.to_datetime([
            "2020-03-16", "2020-11-09", "2022-03-16",
            "2023-03-10", "2022-06-10", "2018-07-06",
            "2016-06-24", "2020-11-03", "2024-11-05",
            "2018-02-05",
        ]),
        "lower_window": [-3, -1, -2, -2, -5, -3, -2, -2, -2, -3],
        "upper_window": [10, 5, 5, 5, 5, 5, 3, 3, 3, 5],
    })
    return events


def train_prophet(series: pd.Series) -> dict:
    """
    Train a Prophet model on the given time series.

    Args:
        series: Time series of close prices (DatetimeIndex).

    Returns:
        Dictionary with model, predictions, and metrics.
    """
    # Train/test split
    split_idx = int(len(series) * TRAIN_TEST_SPLIT)
    train_series = series[:split_idx]
    test_series = series[split_idx:]

    print(f"   📈 Training Prophet — Train: {len(train_series)}, Test: {len(test_series)}")

    train_df = prepare_prophet_data(train_series)
    test_df = prepare_prophet_data(test_series)

    # Configure Prophet
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        holidays=create_market_events(),
        interval_width=0.95,
    )

    # Add monthly seasonality
    model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
    # Add quarterly seasonality (earnings cycles)
    model.add_seasonality(name="quarterly", period=91.25, fourier_order=3)

    # Fit model
    model.fit(train_df)

    # Predict on test period
    future_df = model.make_future_dataframe(periods=len(test_series), freq="B")
    forecast = model.predict(future_df)

    # Extract test predictions
    test_predictions = forecast.tail(len(test_series))["yhat"].values
    actuals = test_series.values

    # Calculate metrics
    mape = np.mean(np.abs((actuals - test_predictions) / actuals)) * 100
    rmse = np.sqrt(np.mean((actuals - test_predictions) ** 2))
    mae = np.mean(np.abs(actuals - test_predictions))

    print(f"      MAPE: {mape:.2f}%  |  RMSE: {rmse:.2f}  |  MAE: {mae:.2f}")

    return {
        "model": model,
        "train": train_series,
        "test": test_series,
        "predictions": test_predictions,
        "forecast_full": forecast,
        "metrics": {"mape": round(mape, 2), "rmse": round(rmse, 2), "mae": round(mae, 2)},
    }


def forecast_future(model: Prophet, periods: int = FORECAST_HORIZON) -> pd.DataFrame:
    """Generate future forecast with uncertainty intervals."""
    future_df = model.make_future_dataframe(periods=periods, freq="B")
    forecast = model.predict(future_df)

    future_forecast = forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]].copy()
    future_forecast.columns = ["date", "forecast", "lower_ci", "upper_ci"]
    return future_forecast


def save_model(result: dict, ticker: str) -> str:
    """Save trained Prophet model to disk."""
    filepath = os.path.join(MODELS_DIR, f"prophet_{ticker}.pkl")
    with open(filepath, "wb") as f:
        pickle.dump(result, f)
    return filepath


def run_prophet_forecast(df: pd.DataFrame, ticker: str) -> dict:
    """
    Full Prophet pipeline for a single ticker.

    Args:
        df:     Processed market DataFrame.
        ticker: Stock ticker to forecast.

    Returns:
        Result dict with model, predictions, and metrics.
    """
    print(f"\n{'='*50}")
    print(f"  PROPHET FORECAST: {ticker}")
    print(f"{'='*50}")

    ticker_data = df[df["ticker"] == ticker].sort_values("date").set_index("date")
    series = ticker_data["close"]

    result = train_prophet(series)
    result["ticker"] = ticker

    # Generate future forecast
    result["future_forecast"] = forecast_future(result["model"])

    # Save model
    save_model(result, ticker)
    print(f"   💾 Model saved for {ticker}")

    return result
