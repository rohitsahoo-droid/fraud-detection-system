"""
tests/test_models.py
--------------------
Unit tests for fraud detection pipeline components.

Run:
    pytest tests/ -v
    pytest tests/ -v --tb=short
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
import yaml


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def cfg():
    with open("config.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def sample_data():
    """Generate a small synthetic dataset for testing."""
    from data.generate_dataset import generate_transactions
    df = generate_transactions(n_samples=2000, fraud_ratio=0.05, random_seed=0)
    return df


@pytest.fixture(scope="session")
def preprocessed(sample_data, cfg):
    from src.preprocess import preprocess
    X, y, artifacts = preprocess(sample_data, cfg, fit=True)
    return X, y, artifacts


# ─── Dataset Tests ───────────────────────────────────────────────────────────

class TestDataGeneration:
    def test_shape(self, sample_data):
        assert len(sample_data) == 2000

    def test_columns_present(self, sample_data):
        required = ["transaction_id", "amount", "is_fraud", "merchant_category"]
        for col in required:
            assert col in sample_data.columns, f"Missing column: {col}"

    def test_fraud_ratio(self, sample_data):
        ratio = sample_data["is_fraud"].mean()
        assert 0.02 <= ratio <= 0.10, f"Unexpected fraud ratio: {ratio}"

    def test_no_real_pii(self, sample_data):
        # Transaction IDs should be hashed (hex, 16 chars)
        sample_id = sample_data["transaction_id"].iloc[0]
        assert len(sample_id) == 16
        assert all(c in "0123456789ABCDEF" for c in sample_id)

    def test_amounts_positive(self, sample_data):
        assert (sample_data["amount"] > 0).all()

    def test_anonymized_ids(self, sample_data):
        # No two transaction IDs should map to same raw index identically
        assert sample_data["transaction_id"].nunique() == len(sample_data)


# ─── Preprocessing Tests ─────────────────────────────────────────────────────

class TestPreprocessing:
    def test_output_shape(self, preprocessed, sample_data):
        X, y, artifacts = preprocessed
        assert X.shape[0] == len(sample_data)
        assert X.shape[1] > 5, "Too few features"

    def test_no_nan_in_X(self, preprocessed):
        X, y, _ = preprocessed
        assert not np.isnan(X).any(), "NaN values found in feature matrix"

    def test_no_inf_in_X(self, preprocessed):
        X, y, _ = preprocessed
        assert not np.isinf(X).any(), "Inf values found in feature matrix"

    def test_labels_binary(self, preprocessed):
        _, y, _ = preprocessed
        assert set(np.unique(y)).issubset({0, 1})

    def test_artifacts_keys(self, preprocessed):
        _, _, artifacts = preprocessed
        assert "scaler"   in artifacts
        assert "encoders" in artifacts
        assert "features" in artifacts


# ─── Imbalance Tests ─────────────────────────────────────────────────────────

class TestImbalance:
    def test_smote_increases_minority(self, preprocessed):
        from src.imbalance import apply_resampling
        X, y, _ = preprocessed
        X_res, y_res = apply_resampling(X, y, strategy="smote",
                                         sampling_ratio=0.2, random_state=42)
        orig_count = (y == 1).sum()
        new_count  = (y_res == 1).sum()
        assert new_count >= orig_count, "SMOTE should increase minority class"

    def test_undersample_decreases_majority(self, preprocessed):
        from src.imbalance import apply_resampling
        X, y, _ = preprocessed
        X_res, y_res = apply_resampling(X, y, strategy="undersample",
                                         sampling_ratio=0.3, random_state=42)
        orig_majority = (y == 0).sum()
        new_majority  = (y_res == 0).sum()
        assert new_majority <= orig_majority

    def test_none_strategy(self, preprocessed):
        from src.imbalance import apply_resampling
        X, y, _ = preprocessed
        X_res, y_res = apply_resampling(X, y, strategy="none")
        assert len(X_res) == len(X)

    def test_class_weights_computed(self, preprocessed):
        from src.imbalance import compute_class_weights
        _, y, _ = preprocessed
        weights = compute_class_weights(y)
        assert 0 in weights and 1 in weights
        assert weights[1] > weights[0], "Minority class should have higher weight"

    def test_threshold_tuning(self, preprocessed):
        from src.imbalance import find_optimal_threshold
        _, y, _ = preprocessed
        scores = np.random.default_rng(0).uniform(0, 1, len(y))
        thr = find_optimal_threshold(y, scores)
        assert 0.0 <= thr <= 1.0


# ─── Isolation Forest Tests ───────────────────────────────────────────────────

class TestIsolationForest:
    @pytest.fixture(scope="class")
    def trained_if(self, preprocessed, cfg):
        from models.isolation_forest import IsolationForestDetector
        X, y, _ = preprocessed
        det = IsolationForestDetector(cfg)
        det.fit(X, y)
        return det, X, y

    def test_fit_sets_flag(self, trained_if):
        det, _, _ = trained_if
        assert det._fitted

    def test_scores_shape(self, trained_if):
        det, X, _ = trained_if
        scores = det.anomaly_scores(X)
        assert scores.shape == (len(X),)

    def test_scores_in_range(self, trained_if):
        det, X, _ = trained_if
        scores = det.anomaly_scores(X)
        assert scores.min() >= 0.0
        assert scores.max() <= 1.0

    def test_predictions_binary(self, trained_if):
        det, X, _ = trained_if
        preds = det.predict(X)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_fraud_higher_scores(self, trained_if):
        """Fraud samples should have higher mean anomaly score."""
        det, X, y = trained_if
        scores = det.anomaly_scores(X)
        mean_fraud = scores[y == 1].mean()
        mean_legit = scores[y == 0].mean()
        assert mean_fraud > mean_legit, "Fraud scores should be higher on average"

    def test_calibration(self, trained_if):
        det, X, y = trained_if
        thr = det.calibrate_threshold(X, y)
        assert 0.0 < thr < 1.0


# ─── Alerts Tests ─────────────────────────────────────────────────────────────

class TestAlerts:
    def test_alert_generation(self, sample_data, cfg):
        from src.alerts import generate_alerts
        rng = np.random.default_rng(0)
        scores = rng.uniform(0, 100, len(sample_data))
        alerts = generate_alerts(sample_data, scores, cfg, include_low=True)
        assert len(alerts) == len(sample_data)
        assert "alert_level" in alerts.columns
        assert "risk_score"  in alerts.columns

    def test_alert_levels_valid(self, sample_data, cfg):
        from src.alerts import generate_alerts
        scores = np.full(len(sample_data), 90)  # all critical
        alerts = generate_alerts(sample_data, scores, cfg)
        assert (alerts["alert_level"] == "CRITICAL").all()

    def test_low_risk_filtered(self, sample_data, cfg):
        from src.alerts import generate_alerts
        scores = np.full(len(sample_data), 10)  # all low
        alerts = generate_alerts(sample_data, scores, cfg, include_low=False)
        assert len(alerts) == 0

    def test_alert_summary_keys(self, sample_data, cfg):
        from src.alerts import generate_alerts, alert_summary
        scores = np.random.default_rng(1).uniform(0, 100, len(sample_data))
        alerts = generate_alerts(sample_data, scores, cfg, include_low=True)
        summary = alert_summary(alerts)
        for key in ["total_alerts", "CRITICAL", "HIGH", "MEDIUM", "LOW"]:
            assert key in summary


# ─── Evaluate Tests ───────────────────────────────────────────────────────────

class TestEvaluation:
    def test_compute_metrics_keys(self):
        from src.evaluate import compute_metrics
        y_true   = np.array([0, 0, 1, 1, 0, 1])
        y_scores = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7])
        m = compute_metrics(y_true, y_scores, threshold=0.5)
        for key in ["roc_auc", "pr_auc", "f1_weighted", "precision", "recall"]:
            assert key in m

    def test_metrics_range(self):
        from src.evaluate import compute_metrics
        rng = np.random.default_rng(7)
        y_true   = rng.integers(0, 2, 200)
        y_scores = rng.uniform(0, 1, 200)
        m = compute_metrics(y_true, y_scores)
        assert 0 <= m["roc_auc"] <= 1
        assert 0 <= m["precision"] <= 1
        assert 0 <= m["recall"] <= 1
