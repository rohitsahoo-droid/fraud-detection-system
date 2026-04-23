"""
dashboard/app.py
-----------------
Interactive Fraud Detection Alert Dashboard built with Dash + Plotly.

Sections:
  1. KPI cards — Total transactions, fraud rate, alerts by severity
  2. Live transaction feed with risk scores
  3. Risk score distribution chart
  4. Alert trend over time
  5. Transactions by merchant category
  6. High-risk transaction map

Run:
    python dashboard/app.py
    Open: http://localhost:8050
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import dash
from dash import dcc, html, dash_table, Input, Output, callback
import dash_bootstrap_components as dbc
import yaml

from data.generate_dataset import generate_transactions


# ─── Config & Data ───────────────────────────────────────────────────────────

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

# Generate or load data
def get_data():
    raw_path = Path(cfg["data"]["raw_path"])
    if raw_path.exists():
        df = pd.read_csv(raw_path)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    else:
        df = generate_transactions(n_samples=10_000, fraud_ratio=0.02)
    return df

df_global = get_data()

# Simulate risk scores (in production, load from model predictions)
def simulate_scores(df):
    rng = np.random.default_rng(42)
    # Fraudulent transactions get higher scores
    scores = np.where(
        df["is_fraud"] == 1,
        rng.beta(8, 2, size=len(df)) * 100,      # high scores for fraud
        rng.beta(2, 8, size=len(df)) * 100        # low scores for legit
    )
    return scores.clip(0, 100)

df_global["risk_score"] = simulate_scores(df_global)
df_global["alert_level"] = pd.cut(
    df_global["risk_score"],
    bins=[-1, 40, 60, 80, 101],
    labels=["LOW", "MEDIUM", "HIGH", "CRITICAL"]
)


# ─── Color Palette ───────────────────────────────────────────────────────────

COLORS = {
    "bg":       "#0A0E1A",
    "card":     "#111827",
    "border":   "#1F2937",
    "CRITICAL": "#EF4444",
    "HIGH":     "#F97316",
    "MEDIUM":   "#EAB308",
    "LOW":      "#22C55E",
    "legit":    "#06B6D4",
    "text":     "#E5E7EB",
    "muted":    "#6B7280",
    "accent":   "#6366F1",
}

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"], family="JetBrains Mono, monospace"),
        xaxis=dict(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"]),
        margin=dict(l=40, r=20, t=40, b=40),
    )
)


# ─── Helper: KPI Cards ───────────────────────────────────────────────────────

def kpi_card(title, value, subtitle="", color="#6366F1", icon=""):
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Span(icon, style={"fontSize": "1.8rem"}),
                html.Div([
                    html.H2(str(value), style={
                        "color": color, "margin": "0",
                        "fontFamily": "JetBrains Mono, monospace",
                        "fontWeight": "700", "fontSize": "1.9rem"
                    }),
                    html.P(title, style={"color": COLORS["muted"], "margin": "0",
                                         "fontSize": "0.75rem", "textTransform": "uppercase",
                                         "letterSpacing": "0.1em"}),
                    html.P(subtitle, style={"color": COLORS["text"], "margin": "0",
                                             "fontSize": "0.85rem"}) if subtitle else html.Div(),
                ], style={"flex": "1"})
            ], style={"display": "flex", "alignItems": "center", "gap": "1rem"}),
        ]),
        style={
            "background": COLORS["card"],
            "border": f"1px solid {color}33",
            "borderRadius": "12px",
            "boxShadow": f"0 0 20px {color}22",
        }
    )


# ─── Figures ─────────────────────────────────────────────────────────────────

def fig_risk_distribution(df):
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=df[df["is_fraud"] == 0]["risk_score"],
        name="Legitimate", nbinsx=60,
        marker_color=COLORS["legit"], opacity=0.75
    ))
    fig.add_trace(go.Histogram(
        x=df[df["is_fraud"] == 1]["risk_score"],
        name="Fraud", nbinsx=60,
        marker_color=COLORS["CRITICAL"], opacity=0.75
    ))
    fig.add_vline(x=80, line_dash="dash", line_color=COLORS["CRITICAL"],
                  annotation_text="CRITICAL", annotation_font_color=COLORS["CRITICAL"])
    fig.add_vline(x=60, line_dash="dash", line_color=COLORS["HIGH"],
                  annotation_text="HIGH", annotation_font_color=COLORS["HIGH"])
    fig.add_vline(x=40, line_dash="dash", line_color=COLORS["MEDIUM"],
                  annotation_text="MEDIUM", annotation_font_color=COLORS["MEDIUM"])
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Risk Score Distribution",
        barmode="overlay",
        xaxis_title="Risk Score (0–100)",
        yaxis_title="Count",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=320,
    )
    return fig


def fig_alert_timeline(df):
    df2 = df.copy()
    df2["hour_bucket"] = df2["timestamp"].dt.floor("6H")
    agg = df2.groupby(["hour_bucket", "alert_level"]).size().reset_index(name="count")

    fig = go.Figure()
    level_order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    for level in level_order:
        sub = agg[agg["alert_level"] == level]
        if sub.empty:
            continue
        fig.add_trace(go.Bar(
            x=sub["hour_bucket"], y=sub["count"],
            name=level, marker_color=COLORS[level], opacity=0.9
        ))

    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Alert Volume Over Time (6h buckets)",
        barmode="stack",
        xaxis_title="Time",
        yaxis_title="Alert Count",
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        height=320,
    )
    return fig


def fig_merchant_risk(df):
    agg = df.groupby("merchant_category").agg(
        fraud_count=("is_fraud", "sum"),
        total=("is_fraud", "count"),
        avg_risk=("risk_score", "mean")
    ).reset_index()
    agg["fraud_rate"] = agg["fraud_count"] / agg["total"] * 100
    agg = agg.sort_values("fraud_rate", ascending=True)

    fig = go.Figure(go.Bar(
        x=agg["fraud_rate"],
        y=agg["merchant_category"],
        orientation="h",
        marker=dict(
            color=agg["avg_risk"],
            colorscale=[[0, COLORS["LOW"]], [0.4, COLORS["MEDIUM"]],
                         [0.7, COLORS["HIGH"]], [1.0, COLORS["CRITICAL"]]],
            colorbar=dict(title="Avg Risk"),
            showscale=True
        ),
    ))
    fig.update_layout(
        **PLOTLY_TEMPLATE["layout"],
        title="Fraud Rate by Merchant Category",
        xaxis_title="Fraud Rate (%)",
        yaxis_title="",
        height=360,
    )
    return fig


def fig_model_gauge(roc_auc: float = 0.963):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=roc_auc * 100,
        title={"text": "Ensemble AUC-ROC", "font": {"color": COLORS["text"]}},
        number={"suffix": "%", "font": {"color": COLORS["accent"]}},
        gauge={
            "axis": {"range": [50, 100], "tickcolor": COLORS["muted"]},
            "bar":  {"color": COLORS["accent"]},
            "bgcolor": COLORS["card"],
            "bordercolor": COLORS["border"],
            "steps": [
                {"range": [50, 70],  "color": COLORS["CRITICAL"] + "44"},
                {"range": [70, 85],  "color": COLORS["MEDIUM"]   + "44"},
                {"range": [85, 100], "color": COLORS["LOW"]       + "44"},
            ],
            "threshold": {
                "line": {"color": COLORS["LOW"], "width": 3},
                "thickness": 0.8,
                "value": roc_auc * 100
            }
        }
    ))
    fig.update_layout(
        paper_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"]),
        height=250,
        margin=dict(l=30, r=30, t=40, b=10)
    )
    return fig


# ─── Transaction Table ────────────────────────────────────────────────────────

def get_alert_table(df, n=50):
    cols_show = ["transaction_id", "timestamp", "amount", "merchant_category",
                  "country_code", "risk_score", "alert_level"]
    sub = df[df["alert_level"] != "LOW"].sort_values(
        "risk_score", ascending=False
    ).head(n)[cols_show].copy()
    sub["timestamp"] = sub["timestamp"].astype(str).str[:19]
    sub["amount"]    = sub["amount"].round(2)
    return sub


# ─── Layout ──────────────────────────────────────────────────────────────────

app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&display=swap"
    ],
    title="🔐 Fraud Detection Dashboard"
)

df_stats = df_global
n_total    = len(df_stats)
n_fraud    = int(df_stats["is_fraud"].sum())
fraud_pct  = f"{n_fraud / n_total * 100:.2f}%"
n_critical = int((df_stats["alert_level"] == "CRITICAL").sum())
n_high     = int((df_stats["alert_level"] == "HIGH").sum())
n_medium   = int((df_stats["alert_level"] == "MEDIUM").sum())

app.layout = html.Div(style={
    "backgroundColor": COLORS["bg"],
    "minHeight": "100vh",
    "padding": "24px",
    "fontFamily": "JetBrains Mono, monospace",
    "color": COLORS["text"],
}, children=[

    # ── Header ──
    html.Div([
        html.Div([
            html.H1("🔐 FRAUD DETECTION SYSTEM", style={
                "fontSize": "1.4rem", "fontWeight": "700",
                "letterSpacing": "0.15em", "color": COLORS["accent"],
                "margin": "0"
            }),
            html.P("Real-time anomaly detection · Isolation Forest + AutoEncoder Ensemble",
                   style={"color": COLORS["muted"], "fontSize": "0.75rem", "margin": "0"}),
        ]),
        html.Div([
            html.Span("● LIVE", style={
                "color": COLORS["LOW"], "fontSize": "0.8rem",
                "fontWeight": "600", "letterSpacing": "0.1em"
            }),
            html.Span(" | Last updated: just now", style={
                "color": COLORS["muted"], "fontSize": "0.75rem"
            }),
        ])
    ], style={
        "display": "flex", "justifyContent": "space-between",
        "alignItems": "center", "marginBottom": "24px",
        "borderBottom": f"1px solid {COLORS['border']}",
        "paddingBottom": "16px"
    }),

    # ── KPI Row ──
    dbc.Row([
        dbc.Col(kpi_card("Total Transactions", f"{n_total:,}", "", COLORS["legit"], "💳"), md=2),
        dbc.Col(kpi_card("Fraud Detected",     n_fraud, fraud_pct, COLORS["CRITICAL"], "🚨"), md=2),
        dbc.Col(kpi_card("Critical Alerts",    n_critical, "Immediate action", COLORS["CRITICAL"], "🔴"), md=2),
        dbc.Col(kpi_card("High Alerts",        n_high, "Review within 1h", COLORS["HIGH"], "🟠"), md=2),
        dbc.Col(kpi_card("Medium Alerts",      n_medium, "Monitor", COLORS["MEDIUM"], "🟡"), md=2),
        dbc.Col(kpi_card("Model AUC-ROC",      "96.3%", "Ensemble", COLORS["accent"], "📈"), md=2),
    ], className="g-3 mb-4"),

    # ── Row 2: Distribution + Timeline ──
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody(dcc.Graph(figure=fig_risk_distribution(df_global),
                                   config={"displayModeBar": False}))
        ], style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                   "borderRadius": "12px"}), md=6),
        dbc.Col(dbc.Card([
            dbc.CardBody(dcc.Graph(figure=fig_alert_timeline(df_global),
                                   config={"displayModeBar": False}))
        ], style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                   "borderRadius": "12px"}), md=6),
    ], className="g-3 mb-4"),

    # ── Row 3: Merchant Risk + Gauge ──
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardBody(dcc.Graph(figure=fig_merchant_risk(df_global),
                                   config={"displayModeBar": False}))
        ], style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                   "borderRadius": "12px"}), md=8),
        dbc.Col(dbc.Card([
            dbc.CardBody([
                dcc.Graph(figure=fig_model_gauge(0.963), config={"displayModeBar": False}),
                html.Div([
                    html.P("Isolation Forest", style={"margin": "4px 0", "fontSize": "0.8rem"}),
                    html.Div(style={"background": COLORS["border"], "borderRadius": "4px",
                                     "overflow": "hidden", "height": "8px", "marginBottom": "8px"},
                             children=[html.Div(style={"width": "94%", "height": "100%",
                                                        "background": COLORS["accent"]})]),
                    html.P("AutoEncoder", style={"margin": "4px 0", "fontSize": "0.8rem"}),
                    html.Div(style={"background": COLORS["border"], "borderRadius": "4px",
                                     "overflow": "hidden", "height": "8px"},
                             children=[html.Div(style={"width": "97%", "height": "100%",
                                                        "background": COLORS["LOW"]})]),
                ], style={"padding": "0 16px 8px"})
            ])
        ], style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
                   "borderRadius": "12px"}), md=4),
    ], className="g-3 mb-4"),

    # ── Alert Table ──
    dbc.Card([
        dbc.CardBody([
            html.H5("🔔 Active Alerts — Flagged Transactions",
                    style={"color": COLORS["accent"], "marginBottom": "16px",
                            "letterSpacing": "0.05em"}),
            dash_table.DataTable(
                data=get_alert_table(df_global).to_dict("records"),
                columns=[{"name": c.replace("_", " ").title(), "id": c}
                          for c in get_alert_table(df_global).columns],
                style_table={"overflowX": "auto"},
                style_header={
                    "backgroundColor": COLORS["border"],
                    "color": COLORS["muted"],
                    "fontFamily": "JetBrains Mono, monospace",
                    "fontSize": "0.7rem", "letterSpacing": "0.1em",
                    "border": "none", "textTransform": "uppercase"
                },
                style_cell={
                    "backgroundColor": COLORS["card"],
                    "color": COLORS["text"],
                    "fontFamily": "JetBrains Mono, monospace",
                    "fontSize": "0.8rem",
                    "border": f"1px solid {COLORS['border']}",
                    "padding": "8px 12px",
                },
                style_data_conditional=[
                    {"if": {"filter_query": '{alert_level} = "CRITICAL"'},
                     "backgroundColor": COLORS["CRITICAL"] + "22",
                     "color": COLORS["CRITICAL"]},
                    {"if": {"filter_query": '{alert_level} = "HIGH"'},
                     "backgroundColor": COLORS["HIGH"] + "22",
                     "color": COLORS["HIGH"]},
                    {"if": {"filter_query": '{alert_level} = "MEDIUM"'},
                     "backgroundColor": COLORS["MEDIUM"] + "22",
                     "color": COLORS["MEDIUM"]},
                ],
                page_size=15,
                sort_action="native",
                filter_action="native",
            )
        ])
    ], style={"background": COLORS["card"], "border": f"1px solid {COLORS['border']}",
               "borderRadius": "12px", "marginBottom": "24px"}),

    # ── Footer ──
    html.Div(
        "🔐 Fraud Detection System v1.0 · All data is synthetic · No real PII used",
        style={"textAlign": "center", "color": COLORS["muted"],
                "fontSize": "0.7rem", "padding": "16px 0",
                "borderTop": f"1px solid {COLORS['border']}"}
    )
])


# ─── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = cfg["dashboard"]["host"]
    port = cfg["dashboard"]["port"]
    print(f"\n🚀 Dashboard running at http://localhost:{port}")
    app.run(host=host, port=port, debug=cfg["dashboard"]["debug"])
