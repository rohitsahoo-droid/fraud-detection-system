"""
evaluate.py
-----------
Comprehensive evaluation, visualization, and reporting utilities
for the fraud detection system.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, roc_auc_score,
    f1_score, precision_score, recall_score
)


# ─── Style Config ─────────────────────────────────────────────────────────────

PALETTE = {
    "fraud":   "#FF4B4B",
    "legit":   "#00C49A",
    "neutral": "#6C7B8B",
    "warning": "#FFB347",
    "bg":      "#0D1117",
    "grid":    "#1F2937",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["bg"],
    "axes.facecolor":    PALETTE["bg"],
    "axes.edgecolor":    PALETTE["grid"],
    "axes.labelcolor":   "white",
    "xtick.color":       "white",
    "ytick.color":       "white",
    "text.color":        "white",
    "grid.color":        PALETTE["grid"],
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
})


# ─── Core Metrics ─────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_scores: np.ndarray,
                    threshold: float = 0.5, model_name: str = "Model") -> dict:
    """Compute full set of evaluation metrics."""
    y_pred = (y_scores >= threshold).astype(int)

    return {
        "model":       model_name,
        "roc_auc":     round(roc_auc_score(y_true, y_scores), 4),
        "pr_auc":      round(average_precision_score(y_true, y_scores), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "f1_macro":    round(f1_score(y_true, y_pred, average="macro"), 4),
        "precision":   round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":      round(recall_score(y_true, y_pred, zero_division=0), 4),
        "threshold":   threshold,
        **dict(zip(["tn", "fp", "fn", "tp"],
                   confusion_matrix(y_true, y_pred).ravel().tolist())),
    }


def print_report(y_true, y_pred, model_name: str = "Model"):
    print(f"\n{'='*50}")
    print(f"  {model_name} — Classification Report")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred,
                                  target_names=["Legitimate", "Fraud"]))


# ─── Plot: ROC Curve ──────────────────────────────────────────────────────────

def plot_roc_curves(models_data: list, save_path: str = None):
    """
    models_data: list of dicts with keys: name, y_true, y_scores
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])

    colors = [PALETTE["fraud"], PALETTE["legit"], PALETTE["warning"], "#8B5CF6"]

    for i, m in enumerate(models_data):
        fpr, tpr, _ = roc_curve(m["y_true"], m["y_scores"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i % len(colors)],
                lw=2, label=f"{m['name']} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "w--", lw=1, alpha=0.4, label="Random")
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color="white")

    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curves — Model Comparison",
           xlim=[-0.02, 1.02], ylim=[-0.02, 1.02])
    ax.legend(loc="lower right", framealpha=0.3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"💾 ROC curves saved → {save_path}")
    return fig


# ─── Plot: Precision-Recall Curve ─────────────────────────────────────────────

def plot_pr_curves(models_data: list, save_path: str = None):
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [PALETTE["fraud"], PALETTE["legit"], PALETTE["warning"]]

    for i, m in enumerate(models_data):
        prec, rec, _ = precision_recall_curve(m["y_true"], m["y_scores"])
        pr_auc = average_precision_score(m["y_true"], m["y_scores"])
        ax.plot(rec, prec, color=colors[i % len(colors)],
                lw=2, label=f"{m['name']} (AP = {pr_auc:.3f})")

    # Baseline
    baseline = m["y_true"].mean()
    ax.axhline(y=baseline, color="white", linestyle="--",
               alpha=0.4, label=f"Baseline ({baseline:.3f})")

    ax.set(xlabel="Recall", ylabel="Precision",
           title="Precision-Recall Curves",
           xlim=[-0.02, 1.02], ylim=[-0.02, 1.02])
    ax.legend(loc="upper right", framealpha=0.3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ─── Plot: Confusion Matrix ───────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, model_name: str = "Model",
                           save_path: str = None):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = ["Legitimate", "Fraud"]
    cmaps  = ["Blues", "Reds"]

    for ax, data, title, cmap in zip(
        axes,
        [cm, cm_norm],
        [f"{model_name}: Counts", f"{model_name}: Normalized"],
        cmaps
    ):
        sns.heatmap(data, annot=True, fmt=".2f" if "Norm" in title else "d",
                    xticklabels=labels, yticklabels=labels,
                    cmap=cmap, ax=ax, cbar=True,
                    linewidths=0.5, linecolor=PALETTE["grid"])
        ax.set(xlabel="Predicted", ylabel="Actual", title=title)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ─── Plot: Score Distribution ─────────────────────────────────────────────────

def plot_score_distribution(y_true, y_scores, model_name: str,
                              save_path: str = None):
    """Show separation between fraud and legit score distributions."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.hist(y_scores[y_true == 0], bins=80, alpha=0.7, color=PALETTE["legit"],
            label="Legitimate", density=True)
    ax.hist(y_scores[y_true == 1], bins=80, alpha=0.7, color=PALETTE["fraud"],
            label="Fraud", density=True)

    ax.set(xlabel="Anomaly Score", ylabel="Density",
           title=f"{model_name} — Score Distribution")
    ax.legend(framealpha=0.3)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ─── Plot: Feature Importance (via SHAP) ──────────────────────────────────────

def plot_feature_importance_bar(feature_names: list, importances: np.ndarray,
                                  top_n: int = 15, save_path: str = None):
    """Bar chart of feature importances."""
    idx = np.argsort(importances)[::-1][:top_n]
    names  = [feature_names[i] for i in idx]
    values = importances[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(names[::-1], values[::-1], color=PALETTE["fraud"], alpha=0.85)

    ax.set(xlabel="Importance Score", title=f"Top {top_n} Feature Importances")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ─── Summary Table ────────────────────────────────────────────────────────────

def compare_models(metrics_list: list) -> pd.DataFrame:
    """Create a comparison DataFrame from list of metric dicts."""
    df = pd.DataFrame(metrics_list)
    cols = ["model", "roc_auc", "pr_auc", "f1_weighted", "f1_macro",
            "precision", "recall", "tp", "fp", "fn", "tn"]
    df = df[[c for c in cols if c in df.columns]]
    print("\n📊 Model Comparison:")
    print(df.to_string(index=False))
    return df
