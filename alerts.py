"""
alerts.py
---------
Alert generation, thresholding, logging, and notification utilities
for the fraud detection system.
"""

import numpy as np
import pandas as pd
import yaml
from pathlib import Path
from datetime import datetime
from typing import Optional


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─── Alert Levels ─────────────────────────────────────────────────────────────

ALERT_COLORS = {
    "CRITICAL": "🔴",
    "HIGH":     "🟠",
    "MEDIUM":   "🟡",
    "LOW":      "🟢",
}

ALERT_ACTIONS = {
    "CRITICAL": "BLOCK transaction immediately + escalate to fraud team",
    "HIGH":     "Hold for manual review within 1 hour",
    "MEDIUM":   "Monitor closely, flag for next review cycle",
    "LOW":      "Allow, log for statistical tracking",
}


def score_to_level(score_0_100: float, cfg: dict) -> str:
    """Map a 0–100 risk score to an alert level string."""
    critical = cfg["alerts"]["critical_threshold"] * 100
    high     = cfg["alerts"]["high_threshold"]     * 100
    medium   = cfg["alerts"]["medium_threshold"]   * 100

    if score_0_100 >= critical:
        return "CRITICAL"
    elif score_0_100 >= high:
        return "HIGH"
    elif score_0_100 >= medium:
        return "MEDIUM"
    return "LOW"


# ─── Alert Generation ─────────────────────────────────────────────────────────

def generate_alerts(
    df_transactions: pd.DataFrame,
    risk_scores: np.ndarray,
    cfg: dict,
    include_low: bool = False
) -> pd.DataFrame:
    """
    Generate alert records for transactions above the minimum threshold.

    Args:
        df_transactions : Original transaction DataFrame (must have transaction_id)
        risk_scores     : Array of 0–100 risk scores, same length as df
        cfg             : Config dict
        include_low     : Whether to include LOW-risk alerts

    Returns:
        DataFrame of alerts with severity and recommended action
    """
    assert len(df_transactions) == len(risk_scores), "Length mismatch"

    df = df_transactions.copy()
    df["risk_score"]  = risk_scores.round(2)
    df["alert_level"] = [score_to_level(s, cfg) for s in risk_scores]
    df["alert_emoji"] = df["alert_level"].map(ALERT_COLORS)
    df["action"]      = df["alert_level"].map(ALERT_ACTIONS)
    df["alert_time"]  = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    if not include_low:
        df = df[df["alert_level"] != "LOW"]

    # Sort by risk score descending
    df = df.sort_values("risk_score", ascending=False).reset_index(drop=True)

    return df


# ─── Alert Statistics ─────────────────────────────────────────────────────────

def alert_summary(alerts_df: pd.DataFrame) -> dict:
    """Summarize alert counts by level."""
    counts = alerts_df["alert_level"].value_counts().to_dict()
    total  = len(alerts_df)

    summary = {
        "total_alerts": total,
        "CRITICAL":     counts.get("CRITICAL", 0),
        "HIGH":         counts.get("HIGH",     0),
        "MEDIUM":       counts.get("MEDIUM",   0),
        "LOW":          counts.get("LOW",      0),
        "avg_risk_score": round(alerts_df["risk_score"].mean(), 2) if total else 0,
        "max_risk_score": round(alerts_df["risk_score"].max(),  2) if total else 0,
    }
    return summary


def print_alert_summary(alerts_df: pd.DataFrame):
    s = alert_summary(alerts_df)
    print("\n🔔 Alert Summary:")
    print(f"   Total alerts  : {s['total_alerts']:,}")
    print(f"   🔴 CRITICAL   : {s['CRITICAL']:,}")
    print(f"   🟠 HIGH       : {s['HIGH']:,}")
    print(f"   🟡 MEDIUM     : {s['MEDIUM']:,}")
    print(f"   🟢 LOW        : {s['LOW']:,}")
    print(f"   Avg risk score: {s['avg_risk_score']}")
    print(f"   Max risk score: {s['max_risk_score']}")


# ─── Alert Logging ────────────────────────────────────────────────────────────

def save_alerts(alerts_df: pd.DataFrame, path: str = "results/alerts.csv",
                append: bool = False):
    """Persist alerts to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    header = not (append and Path(path).exists())
    alerts_df.to_csv(path, mode=mode, header=header, index=False)
    print(f"💾 Alerts saved → {path}  ({len(alerts_df):,} records)")


def load_alerts(path: str = "results/alerts.csv") -> pd.DataFrame:
    return pd.read_csv(path)


# ─── Real-time Alert Simulator ────────────────────────────────────────────────

def simulate_realtime_feed(
    df_transactions: pd.DataFrame,
    risk_scores: np.ndarray,
    cfg: dict,
    n_transactions: int = 20
) -> pd.DataFrame:
    """
    Simulate a real-time transaction feed for dashboard testing.
    Returns last n_transactions with risk scores and alert levels.
    """
    df = generate_alerts(df_transactions.tail(n_transactions),
                          risk_scores[-n_transactions:],
                          cfg, include_low=True)
    return df
