"""
Financial Market Trend & Forecasting Dashboard — Entry Point.

Usage:
    python run.py              Run the full pipeline + dashboard
    python run.py --fetch      Fetch real market data from Yahoo Finance
    python run.py --etl        Run ETL pipeline only
    python run.py --models     Run forecasting models only
    python run.py --dashboard  Launch dashboard only
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    args = set(sys.argv[1:])

    # If no specific flag, run everything
    run_all = len(args) == 0

    # 1. Fetch real market data
    if run_all or "--fetch" in args or "--generate" in args:
        from data.fetch_real_data import fetch_data, save_raw_data
        print("\n" + "=" * 60)
        print("  STEP 1: FETCH REAL MARKET DATA")
        print("=" * 60)
        df = fetch_data()
        save_raw_data(df)

    # 2. Run ETL pipeline
    if run_all or "--etl" in args:
        from etl.pipeline import run_pipeline
        print("\n" + "=" * 60)
        print("  STEP 2: ETL PIPELINE")
        print("=" * 60)
        run_pipeline()

    # 3. Run forecasting models
    if run_all or "--models" in args:
        from models.model_evaluator import evaluate_models
        print("\n" + "=" * 60)
        print("  STEP 3: FORECASTING MODELS")
        print("=" * 60)
        evaluate_models(n_tickers=3)

    # 4. Launch dashboard
    if run_all or "--dashboard" in args:
        from dashboard.app import run
        print("\n" + "=" * 60)
        print("  STEP 4: LAUNCHING DASHBOARD")
        print("=" * 60)
        run()

    if not run_all and "--dashboard" not in args:
        print("\n[OK] Done! Run `python run.py --dashboard` to launch the dashboard.")


if __name__ == "__main__":
    main()
