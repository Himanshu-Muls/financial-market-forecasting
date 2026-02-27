"""
Flask + Dash Interactive Financial Market Dashboard.

Power BI-inspired dark theme with glassmorphism and
vibrant data visualizations.
"""

import dash
from dash import Dash, html, dcc
import dash_bootstrap_components as dbc
from dashboard.layouts import create_layout
from dashboard.callbacks import register_callbacks
from config import DASHBOARD_HOST, DASHBOARD_PORT, DASHBOARD_DEBUG


def create_app() -> Dash:
    """Create and configure the Dash application."""
    app = Dash(
        __name__,
        external_stylesheets=[
            dbc.themes.DARKLY,
            "https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap",
        ],
        suppress_callback_exceptions=True,
        meta_tags=[
            {"name": "viewport", "content": "width=device-width, initial-scale=1.0"},
            {"name": "description", "content": "Financial Market Trend & Forecasting Dashboard — ARIMA & Prophet time-series forecasting with interactive visualizations"},
        ],
        title="Financial Market Forecasting Dashboard",
    )

    app.layout = create_layout()
    register_callbacks(app)

    return app


def run():
    """Launch the dashboard server."""
    app = create_app()
    print(f"\n[DASH] Dashboard running at http://localhost:{DASHBOARD_PORT}")
    app.run(
        host=DASHBOARD_HOST,
        port=DASHBOARD_PORT,
        debug=DASHBOARD_DEBUG,
        threaded=True,
    )


if __name__ == "__main__":
    run()
