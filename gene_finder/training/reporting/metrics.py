"""Classification metrics for binary model evaluation."""

__all__ = ["compute_comprehensive_metrics", "score_histogram_data"]

import logging
from typing import Any, Dict

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from gene_finder.utils.plotly_utils import downsample_curve

logger = logging.getLogger(__name__)

_SCORE_HISTOGRAM_BINS = 50


def compute_comprehensive_metrics(
    probabilities: torch.Tensor,
    labels: torch.Tensor,
    return_optimal_threshold: bool = False,
    return_curve_data: bool = False,
) -> Dict[str, Any]:
    """
    Binary-classification metrics: ROC AUC, PR AUC (average precision), the F1-optimal threshold and, at that
    threshold, F1 / F0.5 / F2, precision, recall, specificity, balanced accuracy and the confusion matrix.

    Args:
        probabilities: Raw probabilities or logits for the positive class [N]
        labels: Ground truth labels [N]
        return_optimal_threshold: If True, includes optimal threshold in results
        return_curve_data: If True, includes raw curve data for plotting

    Returns:
        Dictionary with roc_auc, pr_auc, f1_optimal, f05_optimal, f2_optimal, precision_optimal, recall_optimal,
        specificity_optimal, balanced_accuracy_optimal and confusion_matrix; optimal_threshold with
        return_optimal_threshold (always when only one class is present); curve_data with return_curve_data.
    """
    probs_np = probabilities.view(-1).float().cpu().numpy()
    labels_np = labels.view(-1).cpu().numpy()

    curve_data: Dict[str, Any] = {}

    if len(np.unique(labels_np)) < 2:
        logger.warning("Only one class present in labels. Cannot compute ROC AUC or PR AUC.")
        results = {
            "roc_auc": 0.0,
            "pr_auc": 0.0,
            "f1_optimal": 0.0,
            "f05_optimal": 0.0,
            "f2_optimal": 0.0,
            "optimal_threshold": 0.5,
            "precision_optimal": 0.0,
            "recall_optimal": 0.0,
            "specificity_optimal": 0.0,
            "balanced_accuracy_optimal": 0.0,
            "confusion_matrix": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        }
        if return_curve_data:
            results["curve_data"] = curve_data
        return results

    roc_auc = 0.0
    try:
        roc_auc = roc_auc_score(labels_np, probs_np)
        if return_curve_data:
            fpr, tpr, _ = roc_curve(labels_np, probs_np)
            fpr, tpr = downsample_curve(fpr, tpr)
            curve_data["fpr"] = fpr
            curve_data["tpr"] = tpr
            curve_data["roc_auc"] = roc_auc
    except Exception as e:
        logger.warning(f"Failed to compute ROC AUC: {e}")

    pr_auc = 0.0
    try:
        pr_auc = average_precision_score(labels_np, probs_np)
    except Exception as e:
        logger.warning(f"Failed to compute PR AUC: {e}")

    optimal_threshold = 0.5
    f1_optimal = 0.0
    f05_optimal = 0.0
    f2_optimal = 0.0
    precision_optimal = 0.0
    recall_optimal = 0.0
    specificity_optimal = 0.0
    balanced_accuracy_optimal = 0.0
    cm_tp = cm_fp = cm_fn = cm_tn = 0

    try:
        precisions, recalls, thresholds = precision_recall_curve(labels_np, probs_np)

        # precision_recall_curve returns n+1 precision/recall values but only n thresholds
        f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)

        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = float(thresholds[optimal_idx])
        f1_optimal = float(f1_scores[optimal_idx])

        preds_optimal = (probs_np >= optimal_threshold).astype(int)

        tp = np.sum((preds_optimal == 1) & (labels_np == 1))
        fp = np.sum((preds_optimal == 1) & (labels_np == 0))
        fn = np.sum((preds_optimal == 0) & (labels_np == 1))
        tn = np.sum((preds_optimal == 0) & (labels_np == 0))

        precision_optimal = float(tp / (tp + fp + 1e-10))
        recall_optimal = float(tp / (tp + fn + 1e-10))
        specificity_optimal = float(tn / (tn + fp + 1e-10))
        balanced_accuracy_optimal = (recall_optimal + specificity_optimal) / 2.0

        # F-beta scores at optimal threshold for different precision/recall tradeoffs
        def _fbeta(p: float, r: float, beta: float) -> float:
            b2 = beta * beta
            return float((1 + b2) * p * r / (b2 * p + r + 1e-10))

        f05_optimal = _fbeta(precision_optimal, recall_optimal, 0.5)
        f2_optimal = _fbeta(precision_optimal, recall_optimal, 2.0)

        cm_tp, cm_fp, cm_fn, cm_tn = int(tp), int(fp), int(fn), int(tn)

        # Store curve data for plotting (downsampled to keep report size small)
        if return_curve_data:
            # precisions/recalls have n+1 elements, thresholds/f1_scores have n
            precisions_ds, recalls_ds = downsample_curve(precisions, recalls)
            thresholds_ds, f1_scores_ds = downsample_curve(thresholds, f1_scores)
            curve_data["precision"] = precisions_ds
            curve_data["recall"] = recalls_ds
            curve_data["thresholds"] = thresholds_ds
            curve_data["f1_scores"] = f1_scores_ds
            curve_data["pr_auc"] = pr_auc
            curve_data["optimal_threshold"] = optimal_threshold
            curve_data["precision_optimal"] = precision_optimal
            curve_data["recall_optimal"] = recall_optimal
            curve_data["f1_optimal"] = f1_optimal

    except Exception as e:
        logger.warning(f"Failed to compute optimal F1 threshold: {e}")

    results: Dict[str, Any] = {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "f1_optimal": float(f1_optimal),
        "f05_optimal": float(f05_optimal),
        "f2_optimal": float(f2_optimal),
        "precision_optimal": float(precision_optimal),
        "recall_optimal": float(recall_optimal),
        "specificity_optimal": float(specificity_optimal),
        "balanced_accuracy_optimal": float(balanced_accuracy_optimal),
        "confusion_matrix": {"tp": cm_tp, "fp": cm_fp, "fn": cm_fn, "tn": cm_tn},
    }

    if return_optimal_threshold:
        results["optimal_threshold"] = float(optimal_threshold)

    if return_curve_data:
        results["curve_data"] = curve_data

    return results


def score_histogram_data(
    probabilities: torch.Tensor, labels: torch.Tensor, n_bins: int = _SCORE_HISTOGRAM_BINS
) -> Dict[str, Any]:
    """Binned positive / negative score counts on [0, 1] (``n_bins`` equal bins): the training report's
    score-distribution chart payload."""
    probs_np = probabilities.view(-1).float().cpu().numpy()
    labels_np = labels.view(-1).cpu().numpy()

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float32)
    bin_centers = ((bin_edges[:-1] + bin_edges[1:]) / 2.0).astype(np.float32)
    pos_counts, _ = np.histogram(probs_np[labels_np == 1], bins=bin_edges)
    neg_counts, _ = np.histogram(probs_np[labels_np == 0], bins=bin_edges)

    return {
        "score_histogram_bins": bin_centers.tolist(),
        "score_histogram_bin_edges": bin_edges.tolist(),
        "score_histogram_positive_counts": pos_counts.astype(int).tolist(),
        "score_histogram_negative_counts": neg_counts.astype(int).tolist(),
    }
