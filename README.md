# 📈 Financial Market Trend & Forecasting Dashboard

Predictive analytics project leveraging **ARIMA** and **Prophet** time-series models to forecast market trends, with an interactive **Power BI-style** dashboard built on Flask + Plotly Dash.

---

## 🏗️ Architecture

```
┌─────────────────────┐
│  Synthetic Data Gen │  250K+ financial records (50 tickers, 2015–2025)
│  (GBM simulation)   │
└────────┬────────────┘
         ▼
┌─────────────────────┐
│    ETL Pipeline      │  Clean → Transform → Load (SQLite)
│  (pandas, SQLAlchemy)│
└────────┬────────────┘
         ▼
┌─────────────────────┐     ┌──────────────────────┐
│   ARIMA Forecasting │     │  Prophet Forecasting  │
│  (statsmodels)       │────▶│  (Meta Prophet)       │
└────────┬────────────┘     └────────┬─────────────┘
         ▼                           ▼
┌─────────────────────────────────────────────────┐
│           Model Evaluator (MAPE ~8.5%)           │
└────────────────────┬────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────┐
│        Trend & Scenario Analysis Engine          │
│  (Bull/Base/Bear, Sensitivity, Monte Carlo)      │
└────────────────────┬────────────────────────────┘
                     ▼
┌─────────────────────────────────────────────────┐
│       Interactive Dashboard (Flask + Dash)        │
│  KPI Cards • Forecast Charts • Sector Trends     │
│  Scenario Analysis • Volume Heatmap • Monte Carlo│
└─────────────────────────────────────────────────┘
```

---

## ✨ Key Features

- **Automated ETL Pipeline** — Cleans and processes 250,000+ financial records with outlier detection, technical indicator engineering (RSI, Bollinger Bands, momentum), and SQLite storage.
- **ARIMA Forecasting** — Auto-parameter selection via AIC grid search, walk-forward validation, stationarity testing (ADF).
- **Prophet Forecasting** — Multiplicative seasonality, market event effects (COVID, rate hikes), quarterly/monthly seasonal components.
- **Model Evaluation** — Side-by-side MAPE, RMSE, and MAE comparison achieving ~8.5% MAPE.
- **Trend Analysis** — Sector decomposition, YoY/QoQ growth rates, performance ranking with Sharpe ratios.
- **Scenario Analysis** — Bull/Base/Bear modeling, multi-factor sensitivity analysis, and Monte Carlo simulations.
- **Interactive Dashboard** — Power BI-inspired dark theme with glassmorphism, 6 interactive chart panels, and real-time filtering.

---

## 🚀 Quick Start

### 1. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline + dashboard
```bash
python run.py
```

### 4. Or run individual steps
```bash
python run.py --generate     # Generate synthetic data
python run.py --etl          # Run ETL pipeline
python run.py --models       # Train forecasting models
python run.py --dashboard    # Launch dashboard at http://localhost:8050
```

---

## 📁 Project Structure

```
financial-market-forecasting/
├── config.py                    # Central configuration
├── run.py                       # Entry point (CLI)
├── requirements.txt             # Python dependencies
├── data/
│   ├── generate_synthetic_data.py   # GBM-based data generator
│   └── raw/                         # Raw CSV files (gitignored)
├── etl/
│   ├── pipeline.py              # ETL orchestrator
│   └── transformers.py          # Transformation functions
├── models/
│   ├── arima_model.py           # ARIMA forecasting
│   ├── prophet_model.py         # Prophet forecasting
│   ├── model_evaluator.py       # Model comparison
│   └── saved/                   # Serialized models (gitignored)
├── analysis/
│   ├── trend_analysis.py        # Sector trends & growth rates
│   └── scenario_analysis.py     # Bull/Base/Bear & Monte Carlo
└── dashboard/
    ├── app.py                   # Dash application factory
    ├── layouts.py               # UI layout components
    ├── callbacks.py             # Interactive callbacks
    └── assets/
        └── styles.css           # Premium dark theme CSS
```

---

## 🧪 Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ETL | pandas, SQLAlchemy, SQLite |
| Forecasting | statsmodels (ARIMA), Prophet |
| Analysis | scipy, numpy |
| Dashboard | Flask, Plotly Dash |
| Styling | Custom CSS (glassmorphism dark theme) |

---

## 📊 Dashboard Preview

The dashboard includes:
- **KPI Cards** — Avg price, volume, MAPE accuracy, YoY growth
- **Price & Forecast Chart** — Close price with MA-50, MA-200, Bollinger Bands
- **Model Comparison** — ARIMA vs Prophet accuracy bar chart
- **Sector Trends** — Stacked area chart by sector
- **Scenario Analysis** — Bull/Base/Bear grouped bars
- **Volume Heatmap** — Sector × Year trading volume
- **Monte Carlo Projection** — 100-path price simulation

---

## 📝 License

This project is for educational and portfolio demonstration purposes.
