# 🏗️ System Architecture

## Overview

The Fraud Detection System follows a modular, pipeline-oriented architecture designed for both batch processing and near-real-time scoring.

```
┌─────────────────────────────────────────────────────────────┐
│                  FRAUD DETECTION PIPELINE                   │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Raw Transaction Data                                       │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────┐                                            │
│  │  Data Layer │  generate_dataset.py                       │
│  │  (Synthetic)│  • Realistic distributions                 │
│  │             │  • Embedded fraud patterns                 │
│  │             │  • SHA-256 anonymization                   │
│  └──────┬──────┘                                            │
│         │                                                   │
│         ▼                                                   │
│  ┌─────────────────────────────────┐                        │
│  │    Preprocessing Pipeline       │  src/preprocess.py     │
│  │  • Feature Engineering          │                        │
│  │  • Missing value imputation     │                        │
│  │  • Categorical encoding         │                        │
│  │  • Robust scaling               │                        │
│  └──────────────┬──────────────────┘                        │
│                 │                                           │
│         ┌───────┴───────┐                                   │
│         │               │                                   │
│         ▼               ▼                                   │
│  ┌─────────────┐  ┌─────────────────┐  src/imbalance.py    │
│  │  Train Set  │  │    Val / Test   │                       │
│  │  (SMOTE /   │  │    (original    │                       │
│  │  Resampled) │  │   distribution) │                       │
│  └──────┬──────┘  └────────┬────────┘                       │
│         │                  │                                │
│    ┌────┴────┐         ┌───┴───┐                            │
│    │         │         │       │                            │
│    ▼         ▼         │       │                            │
│ ┌──────┐ ┌───────┐     │       │  models/                   │
│ │  IF  │ │  AE   │     │       │                            │
│ │Model │ │Model  │     │       │                            │
│ └──┬───┘ └───┬───┘     │       │                            │
│    │         │         │       │                            │
│    └────┬────┘         │       │                            │
│         │              │       │                            │
│         ▼              │       │                            │
│   ┌──────────┐         │       │                            │
│   │ Ensemble │◄────────┘       │                            │
│   │ (w_if +  │         │       │                            │
│   │  w_ae)   │         │       │                            │
│   └────┬─────┘         │       │                            │
│        │               ▼       ▼                            │
│        │        ┌──────────────────┐                        │
│        └───────►│   Threshold      │  src/imbalance.py      │
│                 │   Calibration    │  (PR-curve tuning)     │
│                 └──────┬───────────┘                        │
│                        │                                    │
│                        ▼                                    │
│                 ┌──────────────┐                            │
│                 │ Risk Scoring │  0–100 scale               │
│                 └──────┬───────┘                            │
│                        │                                    │
│              ┌─────────┼──────────┐                         │
│              │         │          │                         │
│              ▼         ▼          ▼                         │
│         ┌────────┐ ┌───────┐ ┌─────────┐                   │
│         │Alerts  │ │ Logs  │ │Dashboard│  src/alerts.py     │
│         │Engine  │ │  CSV  │ │  Dash   │  dashboard/app.py  │
│         └────────┘ └───────┘ └─────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. Data Layer (`data/generate_dataset.py`)
Generates 100K synthetic transactions with realistic fraud patterns:
- Log-normal amount distributions (different for fraud vs legit)
- Temporal fraud signals (late-night transactions)
- Velocity-based signals (many txns in 24h)
- Geographic risk signals (distance from home)
- SHA-256 anonymization of all IDs

### 2. Preprocessing (`src/preprocess.py`)
Feature engineering pipeline:
- **Cyclic encoding** of hour/day-of-week (sin/cos) to preserve periodicity
- **Log transforms** for skewed amounts
- **Interaction features** (high_amount × night, velocity × amount)
- **Robust scaling** to handle extreme outliers common in fraud data
- Artifact serialization for consistent inference

### 3. Imbalance Handling (`src/imbalance.py`)
Multiple strategies available:
| Strategy | When to Use |
|----------|-------------|
| SMOTE | Most scenarios; good baseline |
| ADASYN | When fraud patterns are complex |
| SMOTETomek | Remove noise + oversample |
| Class Weights | When you cannot resample |
| Threshold Tuning | Always apply as final step |

### 4. Isolation Forest (`models/isolation_forest.py`)
- Trained **only on legitimate transactions** (semi-supervised)
- Contamination parameter tuned to expected fraud rate
- Decision scores inverted and normalized to [0,1]
- F1-optimal threshold calibration

### 5. AutoEncoder (`models/autoencoder.py`)
Architecture: Input → [64, 32, 16, **8**] → [16, 32, 64] → Output
- Trained on legitimate transactions only
- **Reconstruction error** as anomaly signal
- Threshold = 95th percentile of training reconstruction error
- BatchNorm + Dropout for regularization

### 6. Ensemble (`models/ensemble.py`)
```
final_score = 0.4 × IF_score + 0.6 × AE_score
```
The AutoEncoder receives higher weight as it captures more complex patterns.

### 7. Alert Engine (`src/alerts.py`)
```
Score ≥ 80  → 🔴 CRITICAL — Block + escalate
Score ≥ 60  → 🟠 HIGH     — Hold for review
Score ≥ 40  → 🟡 MEDIUM   — Flag + monitor
Score < 40  → 🟢 LOW      — Allow + log
```

### 8. Dashboard (`dashboard/app.py`)
Plotly Dash interactive dashboard featuring:
- KPI cards with live metrics
- Score distribution histogram (fraud vs legit overlap)
- Alert timeline (6h buckets)
- Fraud rate by merchant category
- AUC-ROC model performance gauge
- Sortable/filterable alert table with severity colors

---

## Data Flow: Training

```
CSV → preprocess() → split → resample → fit(IF) → calibrate → fit(AE) → calibrate → ensemble → save
```

## Data Flow: Inference

```
CSV → preprocess(fit=False) → IF.score() + AE.score() → ensemble → alert_levels → save CSV + alerts
```

---

## Performance Targets

| Metric | Target |
|--------|--------|
| AUC-ROC | ≥ 0.95 |
| Precision@High | ≥ 0.70 |
| Recall (Fraud) | ≥ 0.80 |
| False Positive Rate | ≤ 5% |
