# 🔐 Fraud Detection in Financial Transactions

A production-ready fraud detection system using anomaly detection techniques (Isolation Forest + AutoEncoder), class imbalance handling, and an interactive alert dashboard.

---

## 📁 Project Structure

```
fraud-detection/
├── data/
│   └── generate_dataset.py       # Synthetic anonymized transaction generator
├── models/
│   ├── isolation_forest.py       # Isolation Forest anomaly detector
│   ├── autoencoder.py            # Deep AutoEncoder anomaly detector
│   └── ensemble.py               # Ensemble of both models
├── src/
│   ├── preprocess.py             # Feature engineering & preprocessing
│   ├── imbalance.py              # SMOTE, undersampling, class weights
│   ├── evaluate.py               # Metrics: F1, AUC-ROC, Precision-Recall
│   └── alerts.py                 # Alert generation & thresholding
├── notebooks/
│   └── fraud_detection_eda.ipynb # Exploratory Data Analysis notebook
├── dashboard/
│   ├── app.py                    # Dash/Plotly interactive dashboard
│   └── assets/
│       └── style.css             # Dashboard styles
├── tests/
│   └── test_models.py            # Unit tests
├── docs/
│   └── architecture.md           # System architecture
├── requirements.txt
├── config.yaml
├── train.py                      # Main training script
├── predict.py                    # Inference script
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Dataset
```bash
python data/generate_dataset.py
```

### 3. Train Models
```bash
python train.py --config config.yaml
```

### 4. Run Predictions
```bash
python predict.py --input data/transactions.csv --output results/predictions.csv
```

### 5. Launch Dashboard
```bash
python dashboard/app.py
# Open http://localhost:8050
```

---

## 🧠 Models

| Model | Type | Strength |
|-------|------|----------|
| Isolation Forest | Unsupervised | Fast, interpretable, no labels needed |
| AutoEncoder (Deep) | Unsupervised Neural Net | Captures complex patterns |
| Ensemble | Combined | Best overall performance |

---

## ⚖️ Class Imbalance Techniques

- **SMOTE** – Synthetic Minority Over-sampling Technique
- **ADASYN** – Adaptive Synthetic Sampling
- **Random Undersampling** – Reduce majority class
- **Class Weights** – Penalize misclassification of minority class
- **Threshold Tuning** – Optimize decision boundary on PR curve

---

## 📊 Evaluation Metrics

- Area Under ROC Curve (AUC-ROC)
- Precision-Recall AUC
- F1-Score (macro & weighted)
- Confusion Matrix
- False Positive Rate / False Negative Rate

---

## 🔔 Alert System

Transactions are scored 0–100. Alerts are triggered at:

| Score | Level | Action |
|-------|-------|--------|
| 80–100 | 🔴 CRITICAL | Immediate block + review |
| 60–79 | 🟠 HIGH | Flag for manual review |
| 40–59 | 🟡 MEDIUM | Monitor closely |
| 0–39 | 🟢 LOW | Allow, log |

---

## 📈 Dashboard Features

- Real-time transaction feed with risk scores
- Alert queue with severity levels
- Time-series anomaly trend chart
- Feature importance visualization
- Geographic transaction heatmap
- Model performance metrics panel

---

## 🛡️ Privacy & Ethics

- All data is **fully synthetic** – no real PII used
- Transaction IDs are anonymized hashes
- Compliant with GDPR principles for production use

---

## 📚 References

- [Isolation Forest Paper](https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf)
- [SMOTE Paper](https://arxiv.org/abs/1106.1813)
- [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/mlg-ulb/creditcardfraud)
