"""Evaluation metrics and plots for churn models.

Kept separate from training so the notebooks and the dashboard can reuse
exactly the same metric definitions.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils import save_figure


def compute_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Classification metrics for the churn class (label 1) at a given threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "average_precision": round(float(average_precision_score(y_true, y_proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "predicted_churners": int(y_pred.sum()),
    }


def get_classification_report(y_true, y_proba, threshold: float = 0.5) -> str:
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    return classification_report(y_true, y_pred, target_names=["No churn", "Churn"], digits=3)


def plot_confusion_matrix(y_true, y_proba, model_name: str, threshold: float = 0.5, ax=None):
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["No churn", "Churn"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(f"{model_name}\nConfusion matrix (test set, threshold {threshold:.2f})")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")
    ax.grid(False)
    return ax


def plot_roc_curves(y_true, probas: dict, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    for name, proba in probas.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_true, proba):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Random guess (AUC = 0.5)")
    ax.set_title("ROC curves (test set)")
    ax.set_xlabel("False positive rate (retained customers wrongly flagged)")
    ax.set_ylabel("True positive rate (recall: churners caught)")
    ax.legend(loc="lower right", fontsize=9)
    return ax


def plot_precision_recall_curves(y_true, probas: dict, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    base_rate = float(np.mean(y_true))
    for name, proba in probas.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        ax.plot(recall, precision, lw=2, label=f"{name} (AP = {ap:.3f})")
    ax.axhline(base_rate, ls="--", color="grey", lw=1, label=f"Random guess (= churn rate {base_rate:.2f})")
    ax.set_title("Precision-recall curves (test set)")
    ax.set_xlabel("Recall (share of churners caught)")
    ax.set_ylabel("Precision (share of flagged customers who churn)")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=9)
    return ax


def save_evaluation_plots(y_true, probas: dict, selected_model: str, threshold: float = 0.5) -> None:
    """Save confusion matrices, ROC and precision-recall curves to reports/figures."""
    fig, axes = plt.subplots(1, len(probas), figsize=(5.2 * len(probas), 4.6))
    for ax, (name, proba) in zip(np.atleast_1d(axes), probas.items()):
        plot_confusion_matrix(y_true, proba, name + (" (selected)" if name == selected_model else ""),
                              threshold, ax=ax)
    fig.tight_layout()
    save_figure(fig, "15_confusion_matrices.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    plot_roc_curves(y_true, probas, ax=axes[0])
    plot_precision_recall_curves(y_true, probas, ax=axes[1])
    fig.tight_layout()
    save_figure(fig, "16_roc_pr_curves.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Threshold analysis (Phase 7)
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)


def threshold_analysis(y_true, y_proba, thresholds=DEFAULT_THRESHOLDS) -> pd.DataFrame:
    """Precision, recall, F1 and outreach volume for each probability threshold."""
    rows = []
    for t in thresholds:
        m = compute_metrics(y_true, y_proba, t)
        rows.append({
            "threshold": t,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "predicted_churners": m["predicted_churners"],
            "churners_caught": m["confusion_matrix"]["tp"],
            "churners_missed": m["confusion_matrix"]["fn"],
            "false_alarms": m["confusion_matrix"]["fp"],
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature importance (Phase 8)
# ---------------------------------------------------------------------------
def logistic_coefficients(pipeline) -> pd.DataFrame:
    """Coefficients of a fitted Logistic Regression pipeline, largest |coef| first.

    Numerical features are standardised, so a coefficient is the change in log-odds
    of churn for a one-standard-deviation increase. A one-hot coefficient compares
    that category against the model's overall baseline. Positive = associated with
    higher predicted churn risk.
    """
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        raise TypeError("logistic_coefficients needs a linear model with coef_.")
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    table = pd.DataFrame({"feature": names, "coefficient": model.coef_[0]})
    table["feature"] = table["feature"].str.replace(r"^(num|cat)__", "", regex=True)
    table["odds_ratio"] = np.exp(table["coefficient"])
    table["abs_coefficient"] = table["coefficient"].abs()
    return table.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def permutation_importance_table(pipeline, X_test, y_test, scoring: str = "roc_auc",
                                 n_repeats: int = 10, random_state: int = 42) -> pd.DataFrame:
    """Permutation importance on the held-out test set, per original input column.

    Each column is shuffled in turn and the drop in ROC-AUC is measured: a bigger drop
    means the model relies more on that column. Works for any model type.
    """
    result = permutation_importance(
        pipeline, X_test, y_test, scoring=scoring, n_repeats=n_repeats,
        random_state=random_state, n_jobs=1,
    )
    table = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return table.sort_values("importance_mean", ascending=False).reset_index(drop=True)
