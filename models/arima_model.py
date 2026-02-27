"""
ARIMA Time-Series Forecasting Model.

Implements ARIMA forecasting with auto-parameter selection
for financial market close prices.
"""

import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import pickle
import os

from config import FORECAST_HORIZON, TRAIN_TEST_SPLIT, MODELS_DIR

warnings.filterwarnings("ignore")


def check_stationarity(series: pd.Series) -> dict:
    """Run Augmented Dickey-Fuller test for stationarity."""
    result = adfuller(series.dropna(), autolag="AIC")
    return {
        "test_statistic": result[0],
        "p_value": result[1],
        "is_stationary": result[1] < 0.05,
        "n_lags": result[2],
        "critical_values": result[4],
    }


def find_best_order(series: pd.Series, max_p=3, max_d=2, max_q=3) -> tuple:
    """
    Find optimal ARIMA(p,d,q) order via AIC minimization.

    Uses a constrained grid search to keep runtime manageable.
    """
    print("   🔍 Searching for optimal ARIMA order...")
    best_aic = np.inf
    best_order = (1, 1, 1)

    for p in range(0, max_p + 1):
        for d in range(0, max_d + 1):
            for q in range(0, max_q + 1):
                if p == 0 and q == 0:
                    continue
                try:
                    model = ARIMA(series, order=(p, d, q))
                    fitted = model.fit()
                    if fitted.aic < best_aic:
                        best_aic = fitted.aic
                        best_order = (p, d, q)
                except Exception:
                    continue

    print(f"      Best order: ARIMA{best_order}, AIC: {best_aic:.2f}")
    return best_order


def train_arima(series: pd.Series, order: tuple = None) -> dict:
    """
    Train an ARIMA model on the given time series.

    Args:
        series: Time series of close prices (DatetimeIndex).
        order:  (p, d, q) tuple. Auto-selected if None.

    Returns:
        Dictionary with model, fitted results, and diagnostics.
    """
    # Train/test split
    split_idx = int(len(series) * TRAIN_TEST_SPLIT)
    train = series[:split_idx]
    test = series[split_idx:]

    print(f"   📈 Training ARIMA — Train: {len(train)}, Test: {len(test)}")

    # Stationarity check
    stat_result = check_stationarity(train)
    print(f"      Stationarity (ADF p-value): {stat_result['p_value']:.4f} "
          f"({'stationary' if stat_result['is_stationary'] else 'non-stationary'})")

    # Find or use provided order
    if order is None:
        order = find_best_order(train)

    # Fit model
    model = ARIMA(train, order=order)
    fitted = model.fit()

    # Walk-forward forecast on test set
    predictions = []
    history = list(train.values)

    for i in range(len(test)):
        m = ARIMA(history, order=order)
        m_fit = m.fit()
        yhat = m_fit.forecast(steps=1)[0]
        predictions.append(yhat)
        history.append(test.values[i])

        if (i + 1) % 50 == 0:
            print(f"      Walk-forward: {i+1}/{len(test)}")

    predictions = np.array(predictions)
    actuals = test.values

    # Calculate metrics
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
    rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
    mae = np.mean(np.abs(actuals - predictions))

    print(f"      MAPE: {mape:.2f}%  |  RMSE: {rmse:.2f}  |  MAE: {mae:.2f}")

    return {
        "model": fitted,
        "order": order,
        "train": train,
        "test": test,
        "predictions": predictions,
        "metrics": {"mape": round(mape, 2), "rmse": round(rmse, 2), "mae": round(mae, 2)},
        "stationarity": stat_result,
    }


def forecast_future(fitted_model, steps: int = FORECAST_HORIZON) -> pd.DataFrame:
    """Generate future forecast with confidence intervals."""
    forecast_result = fitted_model.get_forecast(steps=steps)
    forecast_df = pd.DataFrame({
        "forecast": forecast_result.predicted_mean,
        "lower_ci": forecast_result.conf_int().iloc[:, 0],
        "upper_ci": forecast_result.conf_int().iloc[:, 1],
    })
    return forecast_df


def save_model(result: dict, ticker: str) -> str:
    """Save trained ARIMA model to disk."""
    filepath = os.path.join(MODELS_DIR, f"arima_{ticker}.pkl")
    with open(filepath, "wb") as f:
        pickle.dump(result, f)
    return filepath


def run_arima_forecast(df: pd.DataFrame, ticker: str) -> dict:
    """
    Full ARIMA pipeline for a single ticker.

    Args:
        df:     Processed market DataFrame.
        ticker: Stock ticker to forecast.

    Returns:
        Result dict with model, predictions, and metrics.
    """
    print(f"\n{'='*50}")
    print(f"  ARIMA FORECAST: {ticker}")
    print(f"{'='*50}")

    ticker_data = df[df["ticker"] == ticker].sort_values("date").set_index("date")
    series = ticker_data["close"]

    result = train_arima(series)
    result["ticker"] = ticker

    # Generate future forecast
    result["future_forecast"] = forecast_future(result["model"])

    # Save model
    save_model(result, ticker)
    print(f"   💾 Model saved for {ticker}")

    return result
