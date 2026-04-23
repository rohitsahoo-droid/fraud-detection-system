"""
isolation_forest.py
-------------------
Isolation Forest anomaly detector for fraud detection.
Wraps sklearn's IsolationForest with training, scoring, evaluation,
threshold tuning, and persistence utilities.
"""

import numpy as np
import yaml
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─── Model Wrapper ───────────────────────────────────────────────────────────

class IsolationForestDetector:
    """
    Isolation Forest-based fraud detector.

    The model is unsupervised at training time but uses known labels
    for threshold calibration and evaluation.
    """

    def __init__(self, cfg: dict):
        params = cfg["isolation_forest"]
        self.model = IsolationForest(
            n_estimators   = params["n_estimators"],
            contamination  = params["contamination"],
            max_samples    = params["max_samples"],
            random_state   = params["random_state"],
            n_jobs         = params["n_jobs"],
        )
        self.threshold = -0.0          # calibrated decision threshold
        self.cfg = cfg
        self._fitted = False

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None) -> "IsolationForestDetector":
        """
        Fit on training data.
        Labels are used only for threshold calibration (not model training).
        """
        print("🌲 Training Isolation Forest...")
        # Prefer training only on legitimate transactions (semi-supervised)
        if y_train is not None:
            X_fit = X_train[y_train == 0]
            print(f"   Training on {len(X_fit):,} legitimate transactions")
        else:
            X_fit = X_train

        self.model.fit(X_fit)
        self._fitted = True
        print("✅ Isolation Forest trained.")
        return self

    # ── Scoring ───────────────────────────────────────────────────────────────

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Raw anomaly scores.
        Lower (more negative) = more anomalous.
        """
        return self.model.decision_function(X)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Normalized fraud probability scores in [0, 1].
        Higher = more likely fraud.
        """
        raw = self.decision_scores(X)
        # Invert and normalize to [0, 1]
        inverted = -raw
        min_v, max_v = inverted.min(), inverted.max()
        if max_v == min_v:
            return np.zeros_like(inverted)
        return (inverted - min_v) / (max_v - min_v)

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        """Binary predictions (1=fraud, 0=legit)."""
        scores = self.anomaly_scores(X)
        thr = threshold if threshold is not None else self.threshold
        return (scores >= thr).astype(int)

    # ── Threshold Calibration ──────────────────────────────────────────────────

    def calibrate_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Find the threshold that maximises F1 on validation set."""
        from sklearn.metrics import f1_score

        scores = self.anomaly_scores(X_val)
        best_f1  = 0.0
        best_thr = 0.5

        for thr in np.linspace(0.1, 0.9, 81):
            preds = (scores >= thr).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            if f1 > best_f1:
                best_f1  = f1
                best_thr = thr

        self.threshold = best_thr
        print(f"🎯 IF threshold calibrated: {best_thr:.3f}  (F1={best_f1:.4f})")
        return best_thr

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """Compute evaluation metrics on test data."""
        from sklearn.metrics import (
            f1_score, precision_score, recall_score,
            confusion_matrix, average_precision_score
        )

        scores = self.anomaly_scores(X_test)
        preds  = self.predict(X_test)

        metrics = {
            "model":        "IsolationForest",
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

        print("\n📊 Isolation Forest Evaluation:")
        for k, v in metrics.items():
            print(f"   {k:<15}: {v}")
        return metrics

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = "models/saved/isolation_forest.joblib"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "threshold": self.threshold}, path)
        print(f"💾 Isolation Forest saved → {path}")

    @classmethod
    def load(cls, path: str, cfg: dict) -> "IsolationForestDetector":
        data = joblib.load(path)
        obj = cls(cfg)
        obj.model     = data["model"]
        obj.threshold = data["threshold"]
        obj._fitted   = True
        print(f"📂 Isolation Forest loaded ← {path}")
        return obj
