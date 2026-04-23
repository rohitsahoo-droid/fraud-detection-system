"""
autoencoder.py
--------------
Deep AutoEncoder anomaly detector for fraud detection.
Trained only on legitimate transactions; high reconstruction error = fraud.
"""

import numpy as np
import yaml
import joblib
import os
from pathlib import Path


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─── AutoEncoder Architecture ────────────────────────────────────────────────

def build_autoencoder(input_dim: int, cfg: dict):
    """
    Build a symmetric encoder-decoder network.
    
    Architecture (example for input_dim=30, encoding_dims=[64,32,16,8]):
        Input(30) → Dense(64) → Dense(32) → Dense(16) → Bottleneck(8)
                  → Dense(16) → Dense(32) → Dense(64) → Output(30)
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model

    ae_cfg       = cfg["autoencoder"]
    enc_dims     = ae_cfg["encoding_dims"]
    activation   = ae_cfg["activation"]
    dropout_rate = ae_cfg["dropout_rate"]
    lr           = ae_cfg["learning_rate"]

    # ── Encoder ──
    inp = layers.Input(shape=(input_dim,), name="input")
    x   = inp
    for i, dim in enumerate(enc_dims):
        x = layers.Dense(dim, activation=activation, name=f"enc_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_enc_{i}")(x)
        if dropout_rate > 0 and i < len(enc_dims) - 1:
            x = layers.Dropout(dropout_rate, name=f"drop_enc_{i}")(x)

    bottleneck = x   # latent representation

    # ── Decoder ──
    for i, dim in enumerate(reversed(enc_dims[:-1])):
        x = layers.Dense(dim, activation=activation, name=f"dec_{i}")(x)
        x = layers.BatchNormalization(name=f"bn_dec_{i}")(x)
        if dropout_rate > 0:
            x = layers.Dropout(dropout_rate, name=f"drop_dec_{i}")(x)

    output = layers.Dense(input_dim, activation="linear", name="output")(x)

    autoencoder = Model(inp, output, name="AutoEncoder")
    autoencoder.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="mse"
    )
    return autoencoder


# ─── Model Class ─────────────────────────────────────────────────────────────

class AutoEncoderDetector:
    """
    AutoEncoder-based fraud detector.
    
    The model is trained solely on normal transactions.
    Anomalies produce high reconstruction error = high fraud score.
    """

    def __init__(self, cfg: dict):
        self.cfg       = cfg
        self.model     = None
        self.threshold = None     # reconstruction error threshold
        self._fitted   = False

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray = None,
        X_val:   np.ndarray = None,
        y_val:   np.ndarray = None
    ) -> "AutoEncoderDetector":
        """
        Train on legitimate transactions only.
        If labels provided, filters out fraud samples for training.
        """
        ae_cfg = self.cfg["autoencoder"]
        input_dim = X_train.shape[1]

        self.model = build_autoencoder(input_dim, self.cfg)
        self.model.summary()

        # Use only legitimate transactions for training
        if y_train is not None:
            X_fit = X_train[y_train == 0]
        else:
            X_fit = X_train

        print(f"\n🤖 Training AutoEncoder on {len(X_fit):,} legitimate transactions...")

        callbacks = self._get_callbacks()

        # Validation data (use legitimate samples from val too)
        val_data = None
        if X_val is not None:
            X_val_legit = X_val[y_val == 0] if y_val is not None else X_val
            val_data = (X_val_legit, X_val_legit)

        history = self.model.fit(
            X_fit, X_fit,
            epochs          = ae_cfg["epochs"],
            batch_size      = ae_cfg["batch_size"],
            validation_data = val_data,
            callbacks       = callbacks,
            verbose         = 1,
        )

        # Calibrate threshold from training reconstruction errors
        recon_errors = self._reconstruction_errors(X_fit)
        self.threshold = float(np.percentile(
            recon_errors,
            self.cfg["autoencoder"]["threshold_percentile"]
        ))
        print(f"🎯 AE threshold set at {self.cfg['autoencoder']['threshold_percentile']}th "
              f"percentile: {self.threshold:.6f}")

        self._fitted = True
        return self

    def _get_callbacks(self):
        import tensorflow as tf
        return [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if True else "loss",
                patience=5,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="loss", factor=0.5, patience=3, min_lr=1e-6
            )
        ]

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _reconstruction_errors(self, X: np.ndarray) -> np.ndarray:
        """Mean squared reconstruction error per sample."""
        X_hat = self.model.predict(X, verbose=0)
        return np.mean(np.square(X - X_hat), axis=1)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Normalized fraud probability in [0, 1]."""
        errors = self._reconstruction_errors(X)
        # Clip at threshold * 3 to avoid extreme outlier dominance
        clipped = np.clip(errors, 0, self.threshold * 3)
        return clipped / (self.threshold * 3)

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        """Binary fraud predictions."""
        errors = self._reconstruction_errors(X)
        thr = threshold if threshold is not None else self.threshold
        return (errors >= thr).astype(int)

    # ── Threshold Calibration ──────────────────────────────────────────────────

    def calibrate_threshold(self, X_val: np.ndarray, y_val: np.ndarray) -> float:
        """Tune threshold to maximise F1 on validation data."""
        from sklearn.metrics import f1_score

        errors = self._reconstruction_errors(X_val)
        best_f1  = 0.0
        best_thr = self.threshold

        for thr in np.percentile(errors, np.linspace(80, 99.9, 50)):
            preds = (errors >= thr).astype(int)
            f1 = f1_score(y_val, preds, zero_division=0)
            if f1 > best_f1:
                best_f1  = f1
                best_thr = thr

        self.threshold = best_thr
        print(f"🎯 AE threshold calibrated: {best_thr:.6f}  (F1={best_f1:.4f})")
        return float(best_thr)

    # ── Evaluation ────────────────────────────────────────────────────────────

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        from sklearn.metrics import (
            f1_score, precision_score, recall_score,
            roc_auc_score, average_precision_score, confusion_matrix
        )

        scores = self.anomaly_scores(X_test)
        preds  = self.predict(X_test)

        metrics = {
            "model":        "AutoEncoder",
            "roc_auc":      round(roc_auc_score(y_test, scores), 4),
            "pr_auc":       round(average_precision_score(y_test, scores), 4),
            "f1_weighted":  round(f1_score(y_test, preds, average="weighted"), 4),
            "f1_macro":     round(f1_score(y_test, preds, average="macro"), 4),
            "precision":    round(precision_score(y_test, preds, zero_division=0), 4),
            "recall":       round(recall_score(y_test, preds, zero_division=0), 4),
            "threshold":    round(self.threshold, 6),
        }
        cm = confusion_matrix(y_test, preds)
        metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"] = cm.ravel().tolist()

        print("\n📊 AutoEncoder Evaluation:")
        for k, v in metrics.items():
            print(f"   {k:<15}: {v}")
        return metrics

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = "models/saved/autoencoder"):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save(os.path.join(path, "model.keras"))
        joblib.dump({"threshold": self.threshold}, os.path.join(path, "meta.joblib"))
        print(f"💾 AutoEncoder saved → {path}")

    @classmethod
    def load(cls, path: str, cfg: dict) -> "AutoEncoderDetector":
        import tensorflow as tf
        obj = cls(cfg)
        obj.model     = tf.keras.models.load_model(os.path.join(path, "model.keras"))
        meta          = joblib.load(os.path.join(path, "meta.joblib"))
        obj.threshold = meta["threshold"]
        obj._fitted   = True
        print(f"📂 AutoEncoder loaded ← {path}")
        return obj
