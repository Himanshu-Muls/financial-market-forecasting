"""
Scenario Analysis Engine.

Performs Bull/Base/Bear scenario modeling, sensitivity analysis,
and Monte Carlo simulations for market valuation ranges.
"""

import numpy as np
import pandas as pd


def define_scenarios(df: pd.DataFrame) -> dict:
    """
    Define Bull, Base, and Bear market scenarios based on
    historical data distributions.

    Returns:
        Dict with scenario parameters and projected values.
    """
    print("   📊 Defining market scenarios...")

    # Calculate historical statistics per sector
    sector_stats = df.groupby("sector").agg(
        avg_return=("daily_return", "mean"),
        std_return=("daily_return", "std"),
        avg_volatility=("volatility_20d", "mean"),
        avg_close=("close", "mean"),
    )

    scenarios = {}
    for sector in sector_stats.index:
        stats = sector_stats.loc[sector]
        annual_return = stats["avg_return"] * 252
        annual_vol = stats["std_return"] * np.sqrt(252)

        scenarios[sector] = {
            "bull": {
                "expected_return": round((annual_return + 1.5 * annual_vol) * 100, 2),
                "volatility": round(annual_vol * 0.8 * 100, 2),
                "price_multiplier": round(1 + annual_return + 1.5 * annual_vol, 4),
                "description": "Strong growth, low volatility",
            },
            "base": {
                "expected_return": round(annual_return * 100, 2),
                "volatility": round(annual_vol * 100, 2),
                "price_multiplier": round(1 + annual_return, 4),
                "description": "Historical average",
            },
            "bear": {
                "expected_return": round((annual_return - 1.5 * annual_vol) * 100, 2),
                "volatility": round(annual_vol * 1.3 * 100, 2),
                "price_multiplier": round(1 + annual_return - 1.5 * annual_vol, 4),
                "description": "Decline with high volatility",
            },
        }

    return scenarios


def sensitivity_analysis(df: pd.DataFrame, ticker: str,
                         factors: dict = None) -> pd.DataFrame:
    """
    Perform sensitivity analysis on a ticker's projected price.

    Args:
        df:      Market DataFrame.
        ticker:  Stock ticker.
        factors: Dict of factor adjustments. Defaults to standard set.

    Returns:
        DataFrame showing price sensitivity to each factor.
    """
    if factors is None:
        factors = {
            "interest_rate_change": [-0.02, -0.01, 0, 0.01, 0.02],
            "market_growth": [-0.10, -0.05, 0, 0.05, 0.10],
            "volatility_shock": [-0.50, -0.25, 0, 0.25, 0.50],
        }

    ticker_data = df[df["ticker"] == ticker]
    current_price = ticker_data["close"].iloc[-1]
    avg_return = ticker_data["daily_return"].mean() * 252  # annualized

    results = []
    for factor_name, adjustments in factors.items():
        for adj in adjustments:
            if factor_name == "interest_rate_change":
                # Inverse relationship: higher rates → lower prices
                adjusted_return = avg_return - adj * 3
            elif factor_name == "market_growth":
                adjusted_return = avg_return + adj
            elif factor_name == "volatility_shock":
                # Higher vol → slightly lower expected price
                adjusted_return = avg_return - abs(adj) * 0.1
            else:
                adjusted_return = avg_return + adj

            projected_price = current_price * (1 + adjusted_return)
            pct_change = ((projected_price - current_price) / current_price * 100)

            results.append({
                "ticker": ticker,
                "factor": factor_name,
                "adjustment": adj,
                "current_price": round(current_price, 2),
                "projected_price": round(projected_price, 2),
                "pct_change": round(pct_change, 2),
            })

    return pd.DataFrame(results)


def monte_carlo_simulation(df: pd.DataFrame, ticker: str,
                           n_simulations: int = 1000,
                           n_days: int = 252) -> dict:
    """
    Run Monte Carlo simulation for future price paths.

    Args:
        df:              Market DataFrame.
        ticker:          Stock ticker.
        n_simulations:   Number of simulation paths.
        n_days:          Days to simulate forward.

    Returns:
        Dict with simulation paths and statistics.
    """
    print(f"   🎲 Running Monte Carlo ({n_simulations} sims, {n_days} days) for {ticker}...")

    ticker_data = df[df["ticker"] == ticker].sort_values("date")
    returns = ticker_data["daily_return"].dropna()

    mu = returns.mean()
    sigma = returns.std()
    last_price = ticker_data["close"].iloc[-1]

    # Simulate paths using GBM
    dt = 1 / 252
    simulations = np.zeros((n_simulations, n_days))

    for i in range(n_simulations):
        prices = [last_price]
        for _ in range(n_days - 1):
            shock = np.random.normal(mu * dt, sigma * np.sqrt(dt))
            prices.append(prices[-1] * np.exp(shock))
        simulations[i] = prices

    # Calculate statistics
    final_prices = simulations[:, -1]
    percentiles = np.percentile(final_prices, [5, 25, 50, 75, 95])

    result = {
        "ticker": ticker,
        "current_price": round(last_price, 2),
        "simulations": simulations,
        "statistics": {
            "mean": round(np.mean(final_prices), 2),
            "median": round(np.median(final_prices), 2),
            "std": round(np.std(final_prices), 2),
            "p5": round(percentiles[0], 2),
            "p25": round(percentiles[1], 2),
            "p50": round(percentiles[2], 2),
            "p75": round(percentiles[3], 2),
            "p95": round(percentiles[4], 2),
            "prob_profit": round((final_prices > last_price).mean() * 100, 2),
        },
        "n_simulations": n_simulations,
        "n_days": n_days,
    }

    print(f"      Mean: ${result['statistics']['mean']:.2f}, "
          f"Median: ${result['statistics']['median']:.2f}, "
          f"P(profit): {result['statistics']['prob_profit']:.1f}%")

    return result


def scenario_comparison_table(scenarios: dict) -> pd.DataFrame:
    """Convert scenarios dict into a flat comparison DataFrame."""
    rows = []
    for sector, scenario_set in scenarios.items():
        for scenario_name, params in scenario_set.items():
            rows.append({
                "sector": sector,
                "scenario": scenario_name,
                "expected_return_pct": params["expected_return"],
                "volatility_pct": params["volatility"],
                "price_multiplier": params["price_multiplier"],
                "description": params["description"],
            })
    return pd.DataFrame(rows)


def run_scenario_analysis(df: pd.DataFrame, tickers: list = None) -> dict:
    """
    Execute full scenario analysis pipeline.

    Args:
        df:       Processed market DataFrame.
        tickers:  Tickers for sensitivity & Monte Carlo. Defaults to top 5 by volume.

    Returns:
        Dict with all scenario analysis results.
    """
    print("\n" + "=" * 60)
    print("  SCENARIO ANALYSIS")
    print("=" * 60)

    if tickers is None:
        tickers = df.groupby("ticker")["volume"].sum().nlargest(5).index.tolist()

    results = {}

    # Scenarios
    results["scenarios"] = define_scenarios(df)
    results["scenario_table"] = scenario_comparison_table(results["scenarios"])
    print(f"   ✅ Defined Bull/Base/Bear scenarios for {len(results['scenarios'])} sectors")

    # Sensitivity analysis
    sensitivity_results = []
    for ticker in tickers:
        sa = sensitivity_analysis(df, ticker)
        sensitivity_results.append(sa)
    results["sensitivity"] = pd.concat(sensitivity_results, ignore_index=True)
    print(f"   ✅ Sensitivity analysis: {len(tickers)} tickers")

    # Monte Carlo
    mc_results = {}
    for ticker in tickers:
        mc_results[ticker] = monte_carlo_simulation(df, ticker,
                                                     n_simulations=500,
                                                     n_days=252)
    results["monte_carlo"] = mc_results
    print(f"   ✅ Monte Carlo simulations: {len(tickers)} tickers")

    return results
