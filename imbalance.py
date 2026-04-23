"""
imbalance.py
------------
Handles severe class imbalance in fraud detection datasets.
Implements: SMOTE, ADASYN, Random Undersampling, Combined strategies.
"""

import numpy as np
import yaml
from typing import Tuple

from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler, TomekLinks, EditedNearestNeighbours
from imblearn.combine import SMOTETomek, SMOTEENN
from sklearn.utils.class_weight import compute_class_weight


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─── Strategy Dispatcher ─────────────────────────────────────────────────────

def apply_resampling(
    X: np.ndarray,
    y: np.ndarray,
    strategy: str = "smote",
    sampling_ratio: float = 0.3,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a resampling strategy to handle class imbalance.

    Args:
        X              : Feature matrix
        y              : Binary labels (0=legit, 1=fraud)
        strategy       : One of smote | adasyn | oversample | undersample |
                         tomek | enn | smote_tomek | smote_enn | combined | none
        sampling_ratio : Desired minority:majority ratio after resampling
        random_state   : Reproducibility seed

    Returns:
        X_res, y_res   : Resampled arrays
    """
    print(f"\n⚖️  Class distribution BEFORE resampling:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"   Class {cls}: {cnt:,}  ({cnt/len(y)*100:.2f}%)")

    sampler = _get_sampler(strategy, sampling_ratio, random_state)

    if sampler is None:
        print("   Strategy = 'none' – skipping resampling.")
        return X, y

    X_res, y_res = sampler.fit_resample(X, y)

    print(f"\n⚖️  Class distribution AFTER resampling:")
    unique, counts = np.unique(y_res, return_counts=True)
    for cls, cnt in zip(unique, counts):
        print(f"   Class {cls}: {cnt:,}  ({cnt/len(y_res)*100:.2f}%)")

    return X_res, y_res


def _get_sampler(strategy: str, sampling_ratio: float, random_state: int):
    """Return the appropriate imbalanced-learn sampler."""
    sampling_strategy = {1: int(sampling_ratio * 10_000)}   # rough target

    strategy_map = {
        "smote": lambda: SMOTE(
            sampling_strategy=sampling_ratio,
            k_neighbors=5,
            random_state=random_state
        ),
        "adasyn": lambda: ADASYN(
            sampling_strategy=sampling_ratio,
            n_neighbors=5,
            random_state=random_state
        ),
        "oversample": lambda: RandomOverSampler(
            sampling_strategy=sampling_ratio,
            random_state=random_state
        ),
        "undersample": lambda: RandomUnderSampler(
            sampling_strategy=sampling_ratio,
            random_state=random_state
        ),
        "tomek": lambda: TomekLinks(sampling_strategy="majority"),
        "enn": lambda: EditedNearestNeighbours(sampling_strategy="majority"),
        "smote_tomek": lambda: SMOTETomek(
            sampling_strategy=sampling_ratio,
            random_state=random_state
        ),
        "smote_enn": lambda: SMOTEENN(
            sampling_strategy=sampling_ratio,
            random_state=random_state
        ),
        "combined": lambda: SMOTETomek(
            sampling_strategy=sampling_ratio,
            random_state=random_state
        ),
        "none": lambda: None,
    }

    factory = strategy_map.get(strategy.lower())
    if factory is None:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Choose from: {list(strategy_map.keys())}"
        )
    return factory()


# ─── Class Weights ────────────────────────────────────────────────────────────

def compute_class_weights(y: np.ndarray) -> dict:
    """
    Compute balanced class weights for use in model training.
    Useful as an alternative / supplement to resampling.
    """
    classes = np.unique(y)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    class_weight_dict = dict(zip(classes, weights))
    print(f"\n⚖️  Class weights: {class_weight_dict}")
    return class_weight_dict


# ─── Threshold Tuning ─────────────────────────────────────────────────────────

def find_optimal_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """
    Find the decision threshold that maximizes F1-score on the
    Precision-Recall curve.
    """
    from sklearn.metrics import precision_recall_curve, f1_score

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_scores)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores[:-1])   # last threshold is dummy
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    print(f"\n🎯 Optimal threshold: {best_threshold:.4f}  (F1={best_f1:.4f})")
    return float(best_threshold)


# ─── Summary Reporter ────────────────────────────────────────────────────────

def imbalance_report(y: np.ndarray) -> dict:
    """Return a summary dict of class imbalance statistics."""
    n_total = len(y)
    n_fraud = int(y.sum())
    n_legit = n_total - n_fraud
    ratio   = n_fraud / n_legit

    return {
        "total":       n_total,
        "n_fraud":     n_fraud,
        "n_legit":     n_legit,
        "fraud_pct":   round(n_fraud / n_total * 100, 3),
        "imbalance_ratio": round(ratio, 5),
    }
