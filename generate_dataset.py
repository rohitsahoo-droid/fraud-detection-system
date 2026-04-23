"""
generate_dataset.py
-------------------
Generates a realistic, fully synthetic, anonymized transaction dataset
for fraud detection modeling. No real PII is used.
"""

import numpy as np
import pandas as pd
import hashlib
import yaml
from pathlib import Path

# ─── Load Config ────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

# ─── Anonymization Helpers ───────────────────────────────────────────────────

def anonymize_id(raw_id: str) -> str:
    """SHA-256 hash for anonymizing identifiers."""
    return hashlib.sha256(str(raw_id).encode()).hexdigest()[:16].upper()


# ─── Generator ───────────────────────────────────────────────────────────────

def generate_transactions(n_samples: int = 100_000,
                           fraud_ratio: float = 0.015,
                           random_seed: int = 42) -> pd.DataFrame:
    """
    Generates synthetic financial transaction data with realistic fraud patterns.

    Fraud signals embedded:
    - Unusually high amounts
    - Odd hours (late night / early morning)
    - High velocity (many transactions in 24h)
    - Foreign transactions
    - Unfamiliar merchant categories
    """
    rng = np.random.default_rng(random_seed)
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    merchant_categories = [
        "grocery", "restaurant", "gas_station", "online_retail",
        "travel", "electronics", "pharmacy", "clothing", "entertainment",
        "cryptocurrency", "wire_transfer", "casino", "jewelry"
    ]
    card_types = ["visa", "mastercard", "amex", "discover"]
    txn_types  = ["purchase", "withdrawal", "transfer", "refund"]
    countries  = ["US", "US", "US", "US", "US", "GB", "CN", "NG", "RU", "BR", "IN", "DE", "FR"]

    # ── Legitimate Transactions ──
    legit = {
        "amount":               rng.lognormal(mean=3.5, sigma=1.2, size=n_legit).clip(1, 2000),
        "hour_of_day":          rng.choice(range(24), size=n_legit,
                                            p=[0.01]*6 + [0.03]*2 + [0.06]*4 +
                                              [0.07]*4 + [0.05]*4 + [0.03]*4),
        "day_of_week":          rng.integers(0, 7, size=n_legit),
        "time_since_last_txn":  rng.exponential(scale=12, size=n_legit).clip(0.1, 168),
        "txn_count_24h":        rng.integers(1, 10, size=n_legit),
        "avg_amount_7d":        rng.lognormal(mean=3.2, sigma=0.9, size=n_legit).clip(5, 1500),
        "distance_from_home":   rng.exponential(scale=15, size=n_legit).clip(0, 200),
        "merchant_category":    rng.choice(merchant_categories[:9], size=n_legit),
        "card_type":            rng.choice(card_types, size=n_legit),
        "transaction_type":     rng.choice(txn_types, size=n_legit,
                                            p=[0.70, 0.10, 0.15, 0.05]),
        "country_code":         rng.choice(countries[:6], size=n_legit),
        "is_fraud":             np.zeros(n_legit, dtype=int),
    }

    # ── Fraudulent Transactions ──
    fraud = {
        "amount":               rng.lognormal(mean=5.5, sigma=1.5, size=n_fraud).clip(50, 15000),
        "hour_of_day":          rng.choice(list(range(0, 5)) + list(range(22, 24)),
                                            size=n_fraud),
        "day_of_week":          rng.integers(0, 7, size=n_fraud),
        "time_since_last_txn":  rng.exponential(scale=0.5, size=n_fraud).clip(0.01, 5),
        "txn_count_24h":        rng.integers(8, 40, size=n_fraud),
        "avg_amount_7d":        rng.lognormal(mean=3.0, sigma=0.8, size=n_fraud).clip(5, 1000),
        "distance_from_home":   rng.exponential(scale=500, size=n_fraud).clip(100, 5000),
        "merchant_category":    rng.choice(
                                    ["cryptocurrency", "wire_transfer", "casino", "jewelry",
                                     "online_retail", "electronics"],
                                    size=n_fraud),
        "card_type":            rng.choice(card_types, size=n_fraud),
        "transaction_type":     rng.choice(txn_types, size=n_fraud,
                                            p=[0.30, 0.20, 0.45, 0.05]),
        "country_code":         rng.choice(countries, size=n_fraud),
        "is_fraud":             np.ones(n_fraud, dtype=int),
    }

    legit_df = pd.DataFrame(legit)
    fraud_df = pd.DataFrame(fraud)
    df = pd.concat([legit_df, fraud_df], ignore_index=True)

    # ── Derived Features ──
    df["amount_zscore"] = (
        (df["amount"] - df["amount"].mean()) / df["amount"].std()
    ).round(4)

    df["high_risk_country"] = df["country_code"].isin(["NG", "RU", "CN"]).astype(int)
    df["is_night_txn"]      = df["hour_of_day"].between(22, 5).astype(int)
    df["high_velocity"]     = (df["txn_count_24h"] > 15).astype(int)

    # ── Timestamps ──
    base_time = pd.Timestamp("2024-01-01")
    df["timestamp"] = base_time + pd.to_timedelta(
        rng.integers(0, 365 * 24 * 3600, size=len(df)), unit="s"
    )
    df = df.sort_values("timestamp").reset_index(drop=True)

    # ── Anonymized IDs ──
    df["transaction_id"] = [anonymize_id(f"TXN{i}") for i in range(len(df))]
    df["card_id"]        = [anonymize_id(f"CARD{rng.integers(0, 10000)}") for _ in range(len(df))]
    df["merchant_id"]    = [anonymize_id(f"MERCH{rng.integers(0, 5000)}") for _ in range(len(df))]

    # ── Column Order ──
    cols = [
        "transaction_id", "timestamp", "card_id", "merchant_id",
        "amount", "hour_of_day", "day_of_week", "time_since_last_txn",
        "txn_count_24h", "avg_amount_7d", "amount_zscore",
        "distance_from_home", "merchant_category", "card_type",
        "transaction_type", "country_code", "high_risk_country",
        "is_night_txn", "high_velocity", "is_fraud"
    ]
    return df[cols]


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cfg = load_config()

    out_path = Path(cfg["data"]["raw_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("⚙️  Generating synthetic transaction dataset...")
    df = generate_transactions(
        n_samples=cfg["data"]["n_samples"],
        fraud_ratio=cfg["data"]["fraud_ratio"],
        random_seed=cfg["data"]["random_seed"],
    )

    df.to_csv(out_path, index=False)

    print(f"✅ Dataset saved to {out_path}")
    print(f"   Total transactions : {len(df):,}")
    print(f"   Fraudulent         : {df['is_fraud'].sum():,}  ({df['is_fraud'].mean()*100:.2f}%)")
    print(f"   Legitimate         : {(df['is_fraud'] == 0).sum():,}")
    print(f"\n   Sample:\n{df.head(3).to_string()}")
