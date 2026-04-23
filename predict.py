"""
predict.py
----------
Run fraud detection inference on new transaction data.

Usage:
    python predict.py --input data/new_transactions.csv
    python predict.py --input data/new_transactions.csv --output results/scored.csv
    python predict.py --input data/new_transactions.csv --model ensemble
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from src.preprocess import preprocess, load_artifacts
from src.alerts     import generate_alerts, print_alert_summary, save_alerts


def parse_args():
    p = argparse.ArgumentParser(description="Fraud detection inference")
    p.add_argument("--input",    required=True,  help="Input CSV of transactions")
    p.add_argument("--output",   default="results/predictions.csv")
    p.add_argument("--config",   default="config.yaml")
    p.add_argument("--model",    default="ensemble",
                   choices=["isolation_forest", "autoencoder", "ensemble"])
    p.add_argument("--alerts",   default="results/alerts_new.csv")
    return p.parse_args()


def load_model(model_name: str, cfg: dict):
    """Load a saved model by name."""
    models_dir = cfg["output"]["models_dir"]

    if model_name == "isolation_forest":
        from models.isolation_forest import IsolationForestDetector
        return IsolationForestDetector.load(f"{models_dir}/isolation_forest.joblib", cfg)

    elif model_name == "autoencoder":
        from models.autoencoder import AutoEncoderDetector
        return AutoEncoderDetector.load(f"{models_dir}/autoencoder", cfg)

    elif model_name == "ensemble":
        from models.isolation_forest import IsolationForestDetector
        from models.autoencoder      import AutoEncoderDetector
        from models.ensemble         import EnsembleDetector

        if_m = IsolationForestDetector.load(f"{models_dir}/isolation_forest.joblib", cfg)
        ae_m = AutoEncoderDetector.load(f"{models_dir}/autoencoder", cfg)
        ens  = EnsembleDetector(if_m, ae_m, cfg)
        ens.load_meta(f"{models_dir}/ensemble_meta.joblib")
        return ens

    raise ValueError(f"Unknown model: {model_name}")


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # ── Load Data ──
    print(f"📂 Loading transactions from {args.input}...")
    df = pd.read_csv(args.input)
    print(f"   {len(df):,} transactions loaded")

    # ── Preprocess ──
    print("🔧 Preprocessing...")
    artifacts = load_artifacts(f"{cfg['output']['models_dir']}/preprocessor.joblib")
    X, _, _ = preprocess(df, cfg, fit=False, artifacts=artifacts)

    # ── Load Model ──
    print(f"📂 Loading model: {args.model}...")
    model = load_model(args.model, cfg)

    # ── Score ──
    print("🔍 Scoring transactions...")
    raw_scores = model.anomaly_scores(X)
    risk_100   = (raw_scores * 100).clip(0, 100)
    predictions = model.predict(X)

    # ── Build Output ──
    output_df = df.copy()
    output_df["risk_score"]   = risk_100.round(2)
    output_df["is_fraud_pred"] = predictions

    from src.alerts import score_to_level
    output_df["alert_level"] = [score_to_level(s, cfg) for s in risk_100]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(args.output, index=False)
    print(f"💾 Predictions saved → {args.output}")

    # ── Generate Alerts ──
    alerts_df = generate_alerts(df, risk_100, cfg, include_low=False)
    print_alert_summary(alerts_df)
    save_alerts(alerts_df, args.alerts)

    # ── Quick Summary ──
    n_flagged = (predictions == 1).sum()
    print(f"\n📋 Summary:")
    print(f"   Total scored   : {len(df):,}")
    print(f"   Flagged fraud  : {n_flagged:,} ({n_flagged/len(df)*100:.2f}%)")
    print(f"   Avg risk score : {risk_100.mean():.1f}/100")
    print(f"   Max risk score : {risk_100.max():.1f}/100")


if __name__ == "__main__":
    main()
