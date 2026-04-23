"""
train.py
--------
Main training pipeline for the Fraud Detection System.

Usage:
    python train.py
    python train.py --config config.yaml
    python train.py --skip-ae          # Skip AutoEncoder (faster)
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── Project imports ──
sys.path.insert(0, str(Path(__file__).parent))
from src.preprocess import preprocess, split_data, save_artifacts
from src.imbalance  import apply_resampling, imbalance_report
from src.evaluate   import compute_metrics, compare_models, plot_roc_curves, \
                           plot_pr_curves, plot_confusion_matrix, \
                           plot_score_distribution
from models.isolation_forest import IsolationForestDetector
from models.autoencoder      import AutoEncoderDetector
from models.ensemble         import EnsembleDetector


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train fraud detection models")
    p.add_argument("--config",   default="config.yaml", help="Path to config YAML")
    p.add_argument("--skip-ae",  action="store_true",   help="Skip AutoEncoder training")
    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    t0 = time.time()
    print("=" * 60)
    print("  🔐 FRAUD DETECTION SYSTEM — TRAINING PIPELINE")
    print("=" * 60)

    # ── 1. Load Data ──────────────────────────────────────────────────────────
    data_path = cfg["data"]["raw_path"]
    if not Path(data_path).exists():
        print(f"\n⚠️  Dataset not found at '{data_path}'.")
        print("   Run: python data/generate_dataset.py")
        sys.exit(1)

    print(f"\n📂 Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"   Rows: {len(df):,}  |  Columns: {len(df.columns)}")
    report = imbalance_report(df["is_fraud"].values)
    print(f"   Fraud: {report['n_fraud']:,} ({report['fraud_pct']}%)  "
          f"Legit: {report['n_legit']:,}")

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    print("\n🔧 Preprocessing features...")
    X, y, artifacts = preprocess(df, cfg, fit=True)
    print(f"   Feature matrix: {X.shape}")

    # ── 3. Train/Val/Test Split ───────────────────────────────────────────────
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size    = cfg["evaluation"]["test_size"],
        random_state = cfg["data"]["random_seed"]
    )
    # Further split train → train + val
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1,
        random_state=cfg["data"]["random_seed"], stratify=y_train
    )
    print(f"   Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    # ── 4. Resampling ─────────────────────────────────────────────────────────
    strategy = cfg["imbalance"]["strategy"]
    print(f"\n⚖️  Applying '{strategy}' resampling...")
    X_train_res, y_train_res = apply_resampling(
        X_train, y_train,
        strategy      = strategy,
        sampling_ratio = cfg["imbalance"]["sampling_ratio"],
        random_state   = cfg["data"]["random_seed"]
    )

    # ── 5. Isolation Forest ───────────────────────────────────────────────────
    print("\n🌲 Training Isolation Forest...")
    if_detector = IsolationForestDetector(cfg)
    if_detector.fit(X_train_res, y_train_res)
    if_detector.calibrate_threshold(X_val, y_val)
    if_metrics = if_detector.evaluate(X_test, y_test)
    if_scores_test = if_detector.anomaly_scores(X_test)

    # ── 6. AutoEncoder ────────────────────────────────────────────────────────
    ae_detector = None
    ae_scores_test = None
    ae_metrics = None

    if not args.skip_ae:
        print("\n🤖 Training AutoEncoder...")
        ae_detector = AutoEncoderDetector(cfg)
        ae_detector.fit(X_train_res, y_train_res, X_val, y_val)
        ae_detector.calibrate_threshold(X_val, y_val)
        ae_metrics = ae_detector.evaluate(X_test, y_test)
        ae_scores_test = ae_detector.anomaly_scores(X_test)
    else:
        print("\n⏩ Skipping AutoEncoder (--skip-ae flag)")

    # ── 7. Ensemble ───────────────────────────────────────────────────────────
    ensemble_metrics = None
    ensemble_scores_test = None

    if ae_detector is not None:
        print("\n🔗 Building Ensemble...")
        ensemble = EnsembleDetector(if_detector, ae_detector, cfg)
        ensemble.calibrate_threshold(X_val, y_val)
        ensemble_metrics = ensemble.evaluate(X_test, y_test)
        ensemble_scores_test = ensemble.anomaly_scores(X_test)

    # ── 8. Save Artifacts ─────────────────────────────────────────────────────
    print("\n💾 Saving models and artifacts...")
    Path(cfg["output"]["models_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["output"]["results_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["output"]["plots_dir"]).mkdir(parents=True, exist_ok=True)

    save_artifacts(artifacts, f"{cfg['output']['models_dir']}/preprocessor.joblib")
    if_detector.save(f"{cfg['output']['models_dir']}/isolation_forest.joblib")

    if ae_detector is not None:
        ae_detector.save(f"{cfg['output']['models_dir']}/autoencoder")
        ensemble.save(f"{cfg['output']['models_dir']}/ensemble_meta.joblib")

    # ── 9. Save Predictions ───────────────────────────────────────────────────
    predictions = pd.DataFrame({
        "y_true":     y_test,
        "if_score":   if_scores_test,
        "if_pred":    if_detector.predict(X_test),
    })
    if ae_scores_test is not None:
        predictions["ae_score"]       = ae_scores_test
        predictions["ae_pred"]        = ae_detector.predict(X_test)
        predictions["ensemble_score"] = ensemble_scores_test
        predictions["ensemble_pred"]  = ensemble.predict(X_test)

    predictions.to_csv(cfg["output"]["predictions_path"], index=False)
    print(f"   Predictions saved → {cfg['output']['predictions_path']}")

    # ── 10. Plots ─────────────────────────────────────────────────────────────
    print("\n📊 Generating evaluation plots...")
    plots_dir = cfg["output"]["plots_dir"]

    models_data = [{"name": "IsolationForest", "y_true": y_test, "y_scores": if_scores_test}]
    if ae_scores_test is not None:
        models_data.append({"name": "AutoEncoder",  "y_true": y_test, "y_scores": ae_scores_test})
        models_data.append({"name": "Ensemble",     "y_true": y_test, "y_scores": ensemble_scores_test})

    plot_roc_curves(models_data,   save_path=f"{plots_dir}/roc_curves.png")
    plot_pr_curves(models_data,    save_path=f"{plots_dir}/pr_curves.png")

    best_scores = ensemble_scores_test if ensemble_scores_test is not None else if_scores_test
    best_name   = "Ensemble" if ensemble_scores_test is not None else "IsolationForest"
    best_preds  = (best_scores >= (ensemble.threshold if ensemble_scores_test is not None
                                    else if_detector.threshold)).astype(int)

    plot_confusion_matrix(y_test, best_preds,  model_name=best_name,
                          save_path=f"{plots_dir}/confusion_matrix.png")
    plot_score_distribution(y_test, best_scores, model_name=best_name,
                             save_path=f"{plots_dir}/score_distribution.png")

    # ── 11. Final Summary ─────────────────────────────────────────────────────
    metrics_list = [if_metrics]
    if ae_metrics:       metrics_list.append(ae_metrics)
    if ensemble_metrics: metrics_list.append(ensemble_metrics)
    compare_models(metrics_list)

    elapsed = time.time() - t0
    print(f"\n✅ Training complete in {elapsed:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
