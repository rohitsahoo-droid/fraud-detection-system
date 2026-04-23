"""
preprocess.py
-------------
Feature engineering and preprocessing pipeline for fraud detection.
"""

import numpy as np
import pandas as pd
import yaml
import joblib
from pathlib import Path
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, List


# ─── Config ──────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# ─── Feature Engineering ─────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features relevant to fraud detection."""
    df = df.copy()

    # Amount relative to user's recent average
    df["amount_to_avg_ratio"] = df["amount"] / (df["avg_amount_7d"] + 1e-6)

    # Time-based features
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["hour_sin"]   = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["hour_cos"]   = np.cos(2 * np.pi * df["hour_of_day"] / 24)
        df["dow_sin"]    = np.sin(2 * np.pi * df["day_of_week"] / 7)
        df["dow_cos"]    = np.cos(2 * np.pi * df["day_of_week"] / 7)
        df["month"]      = df["timestamp"].dt.month
        df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Velocity score (normalized transaction count)
    df["velocity_score"] = np.log1p(df["txn_count_24h"])

    # Distance anomaly flag
    df["far_from_home"] = (df["distance_from_home"] > 200).astype(int)

    # Amount bucketing
    df["amount_log"] = np.log1p(df["amount"])

    # Interaction features
    df["high_amount_night"] = ((df["amount"] > 500) & (df["is_night_txn"] == 1)).astype(int)
    df["velocity_amount"]   = df["txn_count_24h"] * df["amount_log"]

    return df


# ─── Encoding ────────────────────────────────────────────────────────────────

def encode_categoricals(
    df: pd.DataFrame,
    categorical_cols: List[str],
    encoders: dict = None,
    fit: bool = True
) -> Tuple[pd.DataFrame, dict]:
    """Label encode categorical columns."""
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in categorical_cols:
        if col not in df.columns:
            continue
        if fit:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col] = le.transform(df[col].astype(str))

    return df, encoders


# ─── Scaling ─────────────────────────────────────────────────────────────────

SCALERS = {
    "robust":   RobustScaler,
    "standard": StandardScaler,
    "minmax":   MinMaxScaler,
}

def scale_features(
    df: pd.DataFrame,
    numerical_cols: List[str],
    scaler_type: str = "robust",
    scaler=None,
    fit: bool = True
) -> Tuple[pd.DataFrame, object]:
    """Scale numerical features."""
    df = df.copy()
    cols_present = [c for c in numerical_cols if c in df.columns]

    if fit:
        scaler = SCALERS.get(scaler_type, RobustScaler)()
        df[cols_present] = scaler.fit_transform(df[cols_present])
    else:
        df[cols_present] = scaler.transform(df[cols_present])

    return df, scaler


# ─── Missing Value Handler ────────────────────────────────────────────────────

def handle_missing(df: pd.DataFrame, strategy: str = "median") -> pd.DataFrame:
    """Fill missing values in numerical columns."""
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns

    if strategy == "median":
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    elif strategy == "mean":
        df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    elif strategy == "zero":
        df[num_cols] = df[num_cols].fillna(0)

    # Categorical columns – fill with mode
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


# ─── Full Pipeline ────────────────────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    cfg: dict,
    fit: bool = True,
    artifacts: dict = None
) -> Tuple[pd.DataFrame, np.ndarray, dict]:
    """
    Full preprocessing pipeline.

    Returns:
        X           - feature matrix (numpy)
        y           - labels (numpy)
        artifacts   - dict of fitted transformers for inference
    """
    if artifacts is None:
        artifacts = {}

    # 1. Feature engineering
    df = engineer_features(df)

    # 2. Handle missing values
    df = handle_missing(df, cfg["preprocessing"]["handle_missing"])

    # 3. Encode categoricals
    cat_cols = cfg["features"]["categorical"]
    df, encoders = encode_categoricals(
        df, cat_cols,
        encoders=artifacts.get("encoders"),
        fit=fit
    )
    artifacts["encoders"] = encoders

    # 4. Build feature list (numerical + encoded categoricals + engineered)
    engineered_cols = [
        "amount_to_avg_ratio", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "month", "is_weekend", "velocity_score", "far_from_home",
        "amount_log", "high_amount_night", "velocity_amount"
    ]
    num_cols = cfg["features"]["numerical"]
    all_features = list(set(num_cols + cat_cols + engineered_cols))
    all_features = [c for c in all_features if c in df.columns]

    # 5. Scale
    df, scaler = scale_features(
        df, all_features,
        scaler_type=cfg["preprocessing"]["scaler"],
        scaler=artifacts.get("scaler"),
        fit=fit
    )
    artifacts["scaler"]   = scaler
    artifacts["features"] = all_features

    X = df[all_features].values
    y = df["is_fraud"].values if "is_fraud" in df.columns else None

    return X, y, artifacts


# ─── Train/Test Split ─────────────────────────────────────────────────────────

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(X, y, test_size=test_size,
                             random_state=random_state, stratify=y)


# ─── Artifact I/O ─────────────────────────────────────────────────────────────

def save_artifacts(artifacts: dict, path: str = "models/saved/preprocessor.joblib"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts, path)
    print(f"✅ Preprocessing artifacts saved → {path}")


def load_artifacts(path: str = "models/saved/preprocessor.joblib") -> dict:
    return joblib.load(path)
