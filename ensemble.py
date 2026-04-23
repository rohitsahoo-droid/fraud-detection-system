"""
ensemble.py
-----------
Weighted ensemble of Isolation Forest + AutoEncoder detectors.
Combines anomaly scores from both models for better fraud detection.
"""

import numpy as np
import yaml
import joblib
from pathlib import Path


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class EnsembleDetector:
    """
    Weighted ensemble combining Isolation Forest and AutoEncoder.
    
    Final score = w_if * IF_score + w_ae * AE_score
    Both scores are in [0, 1] where 1 = definitely fraud.
    """

    def __init__(self, if_detector, ae_detector, cfg: dict):
        self.if_detector = if_detector
        self.ae_detector = ae_detector
        self.if_weight   = cfg["ensemble"]["if_weight"]
        self.ae_weight   = cfg["ensemble"]["ae_weight"]
        self.threshold   = cfg["ensemble"]["final_threshold"]
        self.cfg         = cfg

    # ── Scoring ───────────────────────────────────────────────────────────────

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Weighted combination of both model scores."""
        if_scores = self.if_detector.anomaly_scores(X)
        ae_scores = self.ae_detector.anomaly_scores(X)
        return self.if_weight * if_scores + self.ae_weight * ae_scores

    def risk_score_100(self, X: np.ndarray) -> np.ndarray:
        """Return fraud risk on 0–100 scale for alerting."""
        return (self.anomaly_scores(X) * 100).clip(0, 100)

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        """Binary fraud predictions."""
        scores = self.anomaly_scores(X)
        thr = threshold if threshold is not None else self.threshold
        return (scores >= thr).astype(int)

    # ── Alert Level ───────────────────────────────────────────────────────────

    def alert_levels(self, X: np.ndarray) -> list:
        """Map risk scores to alert severity strings."""
        scores = self.risk_score_100(X)
        alert_cfg = self.cfg["alerts"]

        def _level(s):
            if s >= alert_cfg["critical_threshold"] * 100:
                return "CRITICAL"
            elif s >= alert_cfg["high_threshold"] * 100:
                return "HIGH"
            elif s >= alert_cfg["medium_threshold"] * 100:
                return "MEDIUM"
            return "LOW"

        return [_level(s) for s in scores]

    # ── Threshold Calibration ──────────────────────────────────────────────────

    def calibrate_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        from sklearn.metrics import f1_score

        scores  = self.anomaly_scores(X_val)
        best_f1 = 0.0
        best_t  = self.threshold

        for thr in np.linspace(0.1, 0.9, 81):
            preds = (scores >= thr).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_t  = thr

        self.threshold = best_t
        print(f"🎯 Ensemble threshold: {best_t:.3f}  (F1={best_f1:.4f})")
        return float(best_t)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        from sklearn.metrics import (
            f1_score, precision_score, recall_score,
            roc_auc_score, average_precision_score, confusion_matrix
        )

        scores = self.anomaly_scores(X_test)
        preds  = self.predict(X_test)

        metrics = {
            "model":        "Ensemble",
            "roc_auc":      round(roc_auc_score(y_test, scores), 4),
            "pr_auc":       round(average_precision_score(y_test, scores), 4),
            "f1_weighted":  round(f1_score(y_test, preds, average="weighted"), 4),
            "f1_macro":     round(f1_score(y_test, preds, average="macro"), 4),
            "precision":    round(precision_score(y_test, preds, zero_division=0), 4),
            "recall":       round(recall_score(y_test, preds, zero_division=0), 4),
            "threshold":    round(self.threshold, 4),
        }
        cm = confusion_matrix(y_test, preds)
        metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"] = cm.ravel().tolist()

        print("\n📊 Ensemble Evaluation:")
        for k, v in metrics.items():
            print(f"   {k:<15}: {v}")
        return metrics

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = "models/saved/ensemble_meta.joblib"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "if_weight": self.if_weight,
            "ae_weight": self.ae_weight,
            "threshold": self.threshold,
        }
        joblib.dump(meta, path)
        print(f"💾 Ensemble metadata saved → {path}")

    def load_meta(self, path: str = "models/saved/ensemble_meta.joblib"):
        meta = joblib.load(path)
        self.if_weight = meta["if_weight"]
        self.ae_weight = meta["ae_weight"]
        self.threshold = meta["threshold"]
        return self
