"""
Dashboard Layouts.

Defines the UI structure with KPI cards, charts, and filter panels
using a Power BI-inspired dark aesthetic.
"""

from dash import html, dcc
import dash_bootstrap_components as dbc


def _kpi_card(card_id, title, icon):
    """Create a glassmorphism KPI card."""
    return dbc.Col(
        html.Div(
            [
                html.Div(icon, className="kpi-icon"),
                html.H6(title, className="kpi-title"),
                html.H3(id=card_id, className="kpi-value", children="—"),
                html.Span(id=f"{card_id}-change", className="kpi-change"),
            ],
            className="kpi-card",
        ),
        xs=12, sm=6, md=3,
    )


def _filter_panel():
    """Create the sidebar filter panel."""
    return html.Div(
        [
            html.H5("📊 Filters", className="filter-title"),
            html.Hr(),

            html.Label("Ticker", className="filter-label"),
            dcc.Dropdown(
                id="ticker-filter",
                multi=False,
                placeholder="Select ticker...",
                className="filter-dropdown",
            ),

            html.Label("Sector", className="filter-label mt-3"),
            dcc.Dropdown(
                id="sector-filter",
                multi=True,
                placeholder="All sectors",
                className="filter-dropdown",
            ),

            html.Label("Date Range", className="filter-label mt-3"),
            dcc.DatePickerRange(
                id="date-range-filter",
                display_format="YYYY-MM-DD",
                className="filter-date",
            ),

            html.Label("Forecast Model", className="filter-label mt-3"),
            dcc.RadioItems(
                id="model-filter",
                options=[
                    {"label": " Both", "value": "both"},
                    {"label": " ARIMA", "value": "arima"},
                    {"label": " Prophet", "value": "prophet"},
                ],
                value="both",
                className="filter-radio",
                inline=False,
            ),

            html.Hr(),
            dbc.Button(
                "🔄 Refresh Data",
                id="refresh-btn",
                color="primary",
                className="w-100 mt-2 refresh-btn",
            ),
        ],
        className="filter-panel",
    )


def create_layout():
    """Create the full dashboard layout."""
    return html.Div(
        [
            # ── Header ──────────────────────────────────────────────
            html.Div(
                [
                    html.Div(
                        [
                            html.H2(
                                "📈 Financial Market Forecasting Dashboard",
                                className="header-title",
                            ),
                            html.P(
                                "ARIMA & Prophet Time-Series Analysis • Real-Time Trend & Scenario Insights",
                                className="header-subtitle",
                            ),
                        ],
                        className="header-text",
                    ),
                    html.Div(
                        [
                            html.Span(id="last-updated", className="header-timestamp"),
                        ],
                        className="header-meta",
                    ),
                ],
                className="dashboard-header",
            ),

            # ── Main Content ────────────────────────────────────────
            dbc.Row(
                [
                    # Sidebar filters
                    dbc.Col(_filter_panel(), xs=12, lg=2, className="sidebar-col"),

                    # Main area
                    dbc.Col(
                        [
                            # KPI Row
                            dbc.Row(
                                [
                                    _kpi_card("kpi-avg-price", "Avg Close Price", "💰"),
                                    _kpi_card("kpi-volume", "Total Volume", "📊"),
                                    _kpi_card("kpi-mape", "Forecast MAPE", "🎯"),
                                    _kpi_card("kpi-yoy-growth", "YoY Growth", "📈"),
                                ],
                                className="kpi-row",
                            ),

                            # Charts Row 1: Price + Forecast
                            dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.H5("Price History & Forecast",
                                                         className="chart-title"),
                                                dcc.Graph(
                                                    id="price-forecast-chart",
                                                    config={"displayModeBar": True,
                                                            "displaylogo": False,
                                                            "responsive": True},
                                                    style={"height": "300px"},
                                                ),
                                            ],
                                            className="chart-card",
                                        ),
                                        xs=12, lg=8,
                                    ),
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.H5("Model Comparison",
                                                         className="chart-title"),
                                                dcc.Graph(
                                                    id="model-comparison-chart",
                                                    config={"displayModeBar": False,
                                                            "responsive": True},
                                                    style={"height": "300px"},
                                                ),
                                            ],
                                            className="chart-card",
                                        ),
                                        xs=12, lg=4,
                                    ),
                                ],
                                className="chart-row",
                            ),

                            # Charts Row 2: Sector Trends + Scenario
                            dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.H5("Sector Performance Trends",
                                                         className="chart-title"),
                                                dcc.Graph(
                                                    id="sector-trends-chart",
                                                    config={"displayModeBar": False,
                                                            "responsive": True},
                                                    style={"height": "300px"},
                                                ),
                                            ],
                                            className="chart-card",
                                        ),
                                        xs=12, lg=6,
                                    ),
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.H5("Scenario Analysis — Bull / Base / Bear",
                                                         className="chart-title"),
                                                dcc.Graph(
                                                    id="scenario-chart",
                                                    config={"displayModeBar": False,
                                                            "responsive": True},
                                                    style={"height": "300px"},
                                                ),
                                            ],
                                            className="chart-card",
                                        ),
                                        xs=12, lg=6,
                                    ),
                                ],
                                className="chart-row",
                            ),

                            # Charts Row 3: Volume Heatmap + Monte Carlo
                            dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.H5("Volume by Sector & Year",
                                                         className="chart-title"),
                                                dcc.Graph(
                                                    id="volume-heatmap",
                                                    config={"displayModeBar": False,
                                                            "responsive": True},
                                                    style={"height": "300px"},
                                                ),
                                            ],
                                            className="chart-card",
                                        ),
                                        xs=12, lg=6,
                                    ),
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.H5("Monte Carlo Price Projection",
                                                         className="chart-title"),
                                                dcc.Graph(
                                                    id="monte-carlo-chart",
                                                    config={"displayModeBar": False,
                                                            "responsive": True},
                                                    style={"height": "300px"},
                                                ),
                                            ],
                                            className="chart-card",
                                        ),
                                        xs=12, lg=6,
                                    ),
                                ],
                                className="chart-row",
                            ),
                        ],
                        xs=12, lg=10,
                        className="main-content",
                    ),
                ],
                className="content-row",
            ),

            # Data store
            dcc.Store(id="data-store"),
            dcc.Store(id="forecast-store"),
        ],
        className="dashboard-container",
    )
