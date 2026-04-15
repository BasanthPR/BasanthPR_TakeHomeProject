"""
Evaluation utilities for binary classifiers on imbalanced data.
Primary metric is PR-AUC; also covers calibration, precision@k, threshold selection,
SHAP attribution, and per-group fairness metrics.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    classification_report,
)

logger = logging.getLogger(__name__)

plt.rcParams.update({"figure.dpi": 120, "font.size": 11})


def score_model(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    model_name: str = "Model",
) -> Dict[str, float]:
    """
    Computing key binary classifier metrics. PR-AUC is the primary metric for
    imbalanced data — ROC-AUC can look inflated when the negative class dominates.
    """
    metrics = {}

    try:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred_proba, sample_weight=sample_weight)
    except ValueError:
        metrics["roc_auc"] = np.nan
        logger.warning("ROC-AUC computation failed (likely single class in y_true)")

    try:
        metrics["pr_auc"] = average_precision_score(
            y_true, y_pred_proba, sample_weight=sample_weight
        )
    except ValueError:
        metrics["pr_auc"] = np.nan

    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight)
    metrics["recall"]    = recall_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight)
    metrics["f1"]        = f1_score(y_true, y_pred, zero_division=0, sample_weight=sample_weight)

    metrics["precision_at_5pct"]  = precision_at_top_k(y_true, y_pred_proba, k_percent=5)
    metrics["precision_at_10pct"] = precision_at_top_k(y_true, y_pred_proba, k_percent=10)

    print(f"\n{model_name}")
    print(f"  ROC-AUC:       {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:        {metrics['pr_auc']:.4f}  (primary)")
    print(f"  F1:            {metrics['f1']:.4f}")
    print(f"  Precision:     {metrics['precision']:.4f}")
    print(f"  Recall:        {metrics['recall']:.4f}")
    print(f"  Precision@5%:  {metrics['precision_at_5pct']:.4f}")
    print(f"  Precision@10%: {metrics['precision_at_10pct']:.4f}")

    return metrics


def precision_at_top_k(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    k_percent: float = 5,
) -> float:
    """Precision among the top-k% of predictions by score."""
    if len(y_true) == 0:
        return 0.0
    n_top = max(1, int(len(y_true) * k_percent / 100))
    top_indices = np.argsort(y_pred_proba)[::-1][:n_top]
    return np.mean(np.array(y_true)[top_indices])


def pick_threshold(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    metric: str = "f1",
    fp_cost: float = 1.0,
    fn_cost: float = 1.0,
) -> Tuple[float, float]:
    """
    Sweep thresholds and return the one that maximises the chosen metric.
    Options: 'f1', 'precision', 'recall', 'cost_sensitive'.
    Cost-sensitive mode minimises fp_cost * FP + fn_cost * FN.
    """
    thresholds  = np.linspace(0.05, 0.95, 181)
    best_threshold = 0.5
    best_value  = -np.inf

    for thresh in thresholds:
        y_pred = (y_pred_proba >= thresh).astype(int)

        if metric == "f1":
            value = f1_score(y_true, y_pred, zero_division=0)
        elif metric == "precision":
            value = precision_score(y_true, y_pred, zero_division=0)
        elif metric == "recall":
            value = recall_score(y_true, y_pred, zero_division=0)
        elif metric == "cost_sensitive":
            cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
            if cm.shape == (2, 2):
                fp = cm[0, 1]
                fn = cm[1, 0]
                value = -(fp_cost * fp + fn_cost * fn)
            else:
                value = -np.inf
        else:
            raise ValueError(f"Unknown metric: {metric}. Use 'f1', 'precision', 'recall', 'cost_sensitive'")

        if value > best_value:
            best_value     = value
            best_threshold = thresh

    return best_threshold, best_value


def plot_pr_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    sample_weight: Optional[np.ndarray],
    model_name: str,
    save_path: Path,
) -> None:
    precision_vals, recall_vals, _ = precision_recall_curve(
        y_true, y_pred_proba, sample_weight=sample_weight
    )
    pr_auc   = average_precision_score(y_true, y_pred_proba, sample_weight=sample_weight)
    baseline = np.mean(y_true)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall_vals, precision_vals, lw=2, label=f"{model_name} (PR-AUC = {pr_auc:.3f})")
    ax.axhline(y=baseline, color="gray", linestyle="--", label=f"No-skill baseline ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Precision-Recall Curve - {model_name}")
    ax.legend(loc="upper right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved PR curve to {save_path}")


def plot_roc_curve(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    sample_weight: Optional[np.ndarray],
    model_name: str,
    save_path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba, sample_weight=sample_weight)
    auc = roc_auc_score(y_true, y_pred_proba, sample_weight=sample_weight)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve - {model_name}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved ROC curve to {save_path}")


def plot_calibration(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    model_name: str,
    save_path: Path,
    n_bins: int = 10,
) -> None:
    """Calibration plot — checks that predicted probabilities match observed rates."""
    fraction_of_positives, mean_predicted = calibration_curve(
        y_true, y_pred_proba, n_bins=n_bins, strategy="quantile"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(mean_predicted, fraction_of_positives, "s-", label=f"{model_name}")
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title(f"Calibration Curve - {model_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    logger.info(f"Saved calibration curve to {save_path}")


def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["<=50K (pred)", ">50K (pred)"],
        yticklabels=["<=50K (true)", ">50K (true)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_shap(
    model,
    X: pd.DataFrame,
    feature_names: List[str],
    save_dir: Path,
    model_name: str = "model",
    max_display: int = 20,
) -> None:
    """SHAP summary, bar, and waterfall plots for the given model and sample."""
    import shap

    logger.info(f"Computing SHAP values for {model_name}...")

    try:
        explainer  = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)

        if isinstance(shap_values, list):
            shap_values_pos = shap_values[1]
        else:
            shap_values_pos = shap_values

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values_pos, X, feature_names=feature_names,
            max_display=max_display, show=False
        )
        plt.title(f"SHAP Summary - {model_name}")
        plt.tight_layout()
        plt.savefig(save_dir / f"shap_summary_{model_name}.png", bbox_inches="tight")
        plt.close()

        fig, ax = plt.subplots(figsize=(10, 8))
        shap.summary_plot(
            shap_values_pos, X, feature_names=feature_names,
            max_display=max_display, plot_type="bar", show=False
        )
        plt.title(f"SHAP Feature Importance (Mean |SHAP|) - {model_name}")
        plt.tight_layout()
        plt.savefig(save_dir / f"shap_bar_{model_name}.png", bbox_inches="tight")
        plt.close()

        tp_idx     = _sample_index(model, X, "high_tp")
        fn_idx     = _sample_index(model, X, "false_negative")
        border_idx = _sample_index(model, X, "borderline")

        for case_name, idx in [("high_confidence_tp", tp_idx), ("false_negative", fn_idx), ("borderline", border_idx)]:
            if idx is not None:
                try:
                    shap_exp = shap.Explanation(
                        values=shap_values_pos[idx],
                        base_values=explainer.expected_value if not isinstance(explainer.expected_value, list) else explainer.expected_value[1],
                        data=X.iloc[idx].values,
                        feature_names=feature_names,
                    )
                    fig, ax = plt.subplots(figsize=(12, 6))
                    shap.plots.waterfall(shap_exp, show=False, max_display=15)
                    plt.title(f"SHAP Waterfall - {model_name} ({case_name})")
                    plt.tight_layout()
                    plt.savefig(save_dir / f"shap_waterfall_{model_name}_{case_name}.png", bbox_inches="tight")
                    plt.close()
                except Exception as e:
                    logger.warning(f"Waterfall plot failed for {case_name}: {e}")

        logger.info(f"SHAP analysis saved to {save_dir}")

    except Exception as e:
        logger.error(f"SHAP analysis failed: {e}")


def _sample_index(model, X: pd.DataFrame, case_type: str) -> Optional[int]:
    """Pick a representative row index for waterfall plots."""
    try:
        probas = model.predict_proba(X)[:, 1]
        if case_type == "high_tp":
            return int(np.argmax(probas))
        elif case_type == "false_negative":
            return int(np.argsort(probas)[len(probas) // 4])
        elif case_type == "borderline":
            return int(np.argmin(np.abs(probas - 0.5)))
    except Exception:
        return None
    return None


def metrics_table(all_metrics: Dict[str, Dict]) -> pd.DataFrame:
    """Side-by-side comparison table for multiple models."""
    rows = []
    for model_name, m in all_metrics.items():
        row = {"model": model_name}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").round(4)


def fairness_by_group(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    y_pred: np.ndarray,
    sensitive_col: pd.Series,
    attribute_name: str,
    model_name: str,
) -> pd.DataFrame:
    """Per-group ROC-AUC, FPR, and TPR for a given sensitive attribute."""
    results = []

    for group in sorted(sensitive_col.unique()):
        mask = sensitive_col == group
        if mask.sum() < 10:
            continue
        y_t = np.array(y_true)[mask]
        y_p = np.array(y_pred_proba)[mask]
        y_b = np.array(y_pred)[mask]

        if len(np.unique(y_t)) < 2:
            continue

        auc = roc_auc_score(y_t, y_p)
        cm  = confusion_matrix(y_t, y_b, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        fpr_at_thresh = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tpr_at_thresh = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        results.append({
            "attribute": attribute_name,
            "group":     group,
            "n":         int(mask.sum()),
            "pos_rate":  round(y_t.mean(), 4),
            "roc_auc":   round(auc, 4),
            "fpr":       round(fpr_at_thresh, 4),
            "tpr":       round(tpr_at_thresh, 4),
            "model":     model_name,
        })

    return pd.DataFrame(results)
