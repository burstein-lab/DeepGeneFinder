"""Plotly chart builders for the training HTML report, kept separate from the
HTML templating in html_report.py. Each builder is a pure function returning
either a Plotly Figure or HTML.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go

from gene_finder.utils.plotly_utils import (
    CLR_BEST_EPOCH,
    CLR_EVAL_LOSS,
    CLR_F1_TREND,
    CLR_GRAD_AVG,
    CLR_GRAD_MAX,
    CLR_LR,
    CLR_OPTIMAL,
    CLR_PR,
    CLR_ROC,
    CLR_SCORE_NEG,
    CLR_SCORE_POS,
    CLR_TRAIN_LOSS,
    LEGEND_HORIZONTAL,
    LINE_WIDTH_DATA,
    LINE_WIDTH_REFERENCE,
    PLOTLY_LAYOUT,
    TITLE_FONT,
)

__all__ = [
    "render_loss_chart",
    "render_metric_trends",
    "render_roc_chart",
    "render_pr_chart",
    "render_f1_chart",
    "render_lr_chart",
    "render_gradient_chart",
    "render_score_histogram",
    "render_confusion_matrix_html",
]

logger = logging.getLogger(__name__)


def render_loss_chart(
    epoch_metrics: List[Dict],
    best_epoch: Optional[int],
) -> Optional[go.Figure]:
    try:
        epochs = [m["epoch"] for m in epoch_metrics]
        train = [m.get("train_loss", 0) for m in epoch_metrics]
        if not epochs:
            return None
        # Eval loss is optional: no trace (rather than a flat zero) when no epoch records one.
        has_eval = any(m.get("eval_loss") for m in epoch_metrics)
        evl = [m.get("eval_loss", 0) for m in epoch_metrics]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=train,
                mode="lines",
                name="Train Loss",
                line=dict(color=CLR_TRAIN_LOSS, width=LINE_WIDTH_DATA),
            )
        )
        # Optional per-component losses (e.g. focal + listwise in the two-phase recipe); the total
        # "Train Loss" above is their sum. Drawn dotted so the sum stays the primary line.
        for key, label, color in (("focal_loss", "Focal", CLR_ROC), ("listwise_loss", "Listwise", CLR_OPTIMAL)):
            series = [m.get(key) for m in epoch_metrics]
            if any(v for v in series):
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=series,
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=LINE_WIDTH_DATA, dash="dot"),
                    )
                )
        if has_eval:
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=evl,
                    mode="lines",
                    name="Eval Loss",
                    line=dict(color=CLR_EVAL_LOSS, width=LINE_WIDTH_DATA),
                )
            )

        if best_epoch is not None and best_epoch in epochs:
            idx = epochs.index(best_epoch)
            fig.add_vline(x=best_epoch, line_dash="dash", line_color=CLR_BEST_EPOCH, opacity=0.7)
            fig.add_trace(
                go.Scatter(
                    x=[best_epoch],
                    y=[evl[idx] if has_eval else train[idx]],
                    mode="markers",
                    name=f"Best (epoch {best_epoch})",
                    marker=dict(color=CLR_BEST_EPOCH, size=10),
                )
            )

        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="Training and Evaluation Loss" if has_eval else "Training Loss"),
            xaxis=dict(title="Epoch"),
            yaxis=dict(title="Loss"),
            height=400,
            legend=LEGEND_HORIZONTAL,
        )
        return fig
    except Exception as e:
        logger.debug("Loss chart failed: %s", e)
        return None


def render_metric_trends(
    epoch_metrics: List[Dict],
    best_epoch: Optional[int],
) -> Optional[go.Figure]:
    try:
        epochs = [m["epoch"] for m in epoch_metrics]
        # None where a metric is absent for an epoch, so Plotly draws a gap rather than a spurious zero.
        roc = [m.get("roc_auc") for m in epoch_metrics]
        pr = [m.get("pr_auc") for m in epoch_metrics]
        f1 = [m.get("f1_optimal") for m in epoch_metrics]
        # Optional deployment metric (e.g. genome exact-match F1 in the two-phase recipe), shown
        # alongside the per-candidate classifier curves.
        genome_f1 = [m.get("genome_f1") for m in epoch_metrics]

        def _has_signal(series):
            return any(v is not None and v != 0 for v in series)

        if not epochs or not (_has_signal(roc) or _has_signal(pr) or _has_signal(f1) or _has_signal(genome_f1)):
            return None

        fig = go.Figure()
        if _has_signal(roc):
            fig.add_trace(
                go.Scatter(
                    x=epochs, y=roc, mode="lines", name="ROC AUC", line=dict(color=CLR_ROC, width=LINE_WIDTH_DATA)
                )
            )
        if _has_signal(pr):
            fig.add_trace(
                go.Scatter(x=epochs, y=pr, mode="lines", name="PR AUC", line=dict(color=CLR_PR, width=LINE_WIDTH_DATA))
            )
        if _has_signal(f1):
            fig.add_trace(
                go.Scatter(
                    x=epochs, y=f1, mode="lines", name="F1", line=dict(color=CLR_F1_TREND, width=LINE_WIDTH_DATA)
                )
            )
        if _has_signal(genome_f1):
            fig.add_trace(
                go.Scatter(
                    x=epochs,
                    y=genome_f1,
                    mode="lines+markers",
                    name="Genome F1",
                    line=dict(color=CLR_OPTIMAL, width=LINE_WIDTH_DATA),
                )
            )

        if best_epoch is not None and best_epoch in epochs:
            fig.add_vline(x=best_epoch, line_dash="dash", line_color=CLR_BEST_EPOCH, opacity=0.5)

        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="Metric Trends"),
            xaxis=dict(title="Epoch"),
            yaxis=dict(title="Score", range=[0, 1.05]),
            height=400,
            legend=LEGEND_HORIZONTAL,
        )
        return fig
    except Exception as e:
        logger.debug("Metric trends chart failed: %s", e)
        return None


def render_roc_chart(cd: Dict[str, Any]) -> Optional[go.Figure]:
    try:
        fpr, tpr = cd.get("fpr"), cd.get("tpr")
        if fpr is None or tpr is None:
            return None
        roc_auc = cd.get("roc_auc", 0)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"ROC (AUC = {roc_auc:.4f})",
                line=dict(color=CLR_ROC, width=LINE_WIDTH_DATA),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random",
                line=dict(color="#555", dash="dash", width=LINE_WIDTH_REFERENCE),
            )
        )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="ROC Curve (Best Model)"),
            xaxis=dict(title="False Positive Rate", range=[0, 1]),
            yaxis=dict(title="True Positive Rate", range=[0, 1]),
            height=450,
        )
        return fig
    except Exception as e:
        logger.debug("ROC chart failed: %s", e)
        return None


def render_pr_chart(cd: Dict[str, Any]) -> Optional[go.Figure]:
    try:
        prec, rec = cd.get("precision"), cd.get("recall")
        if prec is None or rec is None:
            return None

        pr_auc = cd.get("pr_auc", 0)
        opt_thr = cd.get("optimal_threshold", 0.5)
        opt_p = cd.get("precision_optimal", 0)
        opt_r = cd.get("recall_optimal", 0)
        opt_f1 = cd.get("f1_optimal", 0)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=rec,
                y=prec,
                mode="lines",
                name=f"PR (AUC = {pr_auc:.4f})",
                line=dict(color=CLR_PR, width=LINE_WIDTH_DATA),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[opt_r],
                y=[opt_p],
                mode="markers",
                name=f"Optimal (thr={opt_thr:.3f}, F1={opt_f1:.4f})",
                marker=dict(color=CLR_OPTIMAL, size=10),
            )
        )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="Precision-Recall Curve (Best Model)"),
            xaxis=dict(title="Recall", range=[0, 1]),
            yaxis=dict(title="Precision", range=[0, 1]),
            height=450,
        )
        return fig
    except Exception as e:
        logger.debug("PR chart failed: %s", e)
        return None


def render_f1_chart(cd: Dict[str, Any]) -> Optional[go.Figure]:
    try:
        thresholds = cd.get("thresholds")
        f1_scores = cd.get("f1_scores")
        if thresholds is None or f1_scores is None:
            return None

        opt_thr = cd.get("optimal_threshold", 0.5)
        opt_f1 = cd.get("f1_optimal", 0)

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=f1_scores,
                mode="lines",
                name="F1 Score",
                line=dict(color=CLR_F1_TREND, width=LINE_WIDTH_DATA),
            )
        )
        fig.add_vline(x=opt_thr, line_dash="dash", line_color=CLR_OPTIMAL, opacity=0.7)
        fig.add_trace(
            go.Scatter(
                x=[opt_thr],
                y=[opt_f1],
                mode="markers",
                name=f"Optimal (thr={opt_thr:.3f}, F1={opt_f1:.4f})",
                marker=dict(color=CLR_OPTIMAL, size=10),
            )
        )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="F1 Score vs Threshold (Best Model)"),
            xaxis=dict(title="Threshold", range=[0, 1]),
            yaxis=dict(title="F1 Score"),
            height=400,
            legend=LEGEND_HORIZONTAL,
        )
        return fig
    except Exception as e:
        logger.debug("F1 chart failed: %s", e)
        return None


def render_lr_chart(
    epoch_metrics: List[Dict],
) -> Optional[go.Figure]:
    """Line chart of learning rate per epoch."""
    try:
        epochs = [m["epoch"] for m in epoch_metrics]
        lrs = [m.get("learning_rate") for m in epoch_metrics]
        if not any(lr is not None for lr in lrs):
            return None
        lrs = [lr if lr is not None else 0 for lr in lrs]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=lrs,
                mode="lines",
                name="Learning Rate",
                line=dict(color=CLR_LR, width=LINE_WIDTH_DATA),
            )
        )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="Learning Rate Schedule"),
            xaxis=dict(title="Epoch"),
            yaxis=dict(title="Learning Rate", exponentformat="e"),
            height=350,
            legend=LEGEND_HORIZONTAL,
        )
        return fig
    except Exception as e:
        logger.debug("LR chart failed: %s", e)
        return None


def render_gradient_chart(
    epoch_metrics: List[Dict],
    grad_clip: Optional[float] = None,
) -> Optional[go.Figure]:
    """Line chart of average and max gradient norms per epoch."""
    try:
        epochs = [m["epoch"] for m in epoch_metrics]
        avg_norms = [m.get("avg_grad_norm") for m in epoch_metrics]
        max_norms = [m.get("max_grad_norm") for m in epoch_metrics]
        if not any(v is not None for v in avg_norms):
            return None

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v if v is not None else 0 for v in avg_norms],
                mode="lines",
                name="Avg Grad Norm",
                line=dict(color=CLR_GRAD_AVG, width=LINE_WIDTH_DATA),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=epochs,
                y=[v if v is not None else 0 for v in max_norms],
                mode="lines",
                name="Max Grad Norm",
                line=dict(color=CLR_GRAD_MAX, width=LINE_WIDTH_DATA),
            )
        )
        if grad_clip is not None:
            fig.add_hline(
                y=grad_clip,
                line_dash="dash",
                line_color="#888",
                line_width=LINE_WIDTH_REFERENCE,
                annotation_text=f"Clip = {grad_clip}",
                annotation_position="top left",
                annotation_font_color="#888",
            )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="Gradient Norms"),
            xaxis=dict(title="Epoch"),
            yaxis=dict(title="L2 Norm"),
            height=350,
            legend=LEGEND_HORIZONTAL,
        )
        return fig
    except Exception as e:
        logger.debug("Gradient chart failed: %s", e)
        return None


def render_score_histogram(cd: Dict[str, Any]) -> Optional[go.Figure]:
    """Overlapping score-distribution bars for positive vs negative class."""
    try:
        bins = cd.get("score_histogram_bins")
        pos_counts = cd.get("score_histogram_positive_counts")
        neg_counts = cd.get("score_histogram_negative_counts")
        if bins is None or pos_counts is None or neg_counts is None:
            return None

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=bins,
                y=neg_counts,
                name="Non-Gene",
                marker_color=CLR_SCORE_NEG,
                opacity=0.6,
            )
        )
        fig.add_trace(
            go.Bar(
                x=bins,
                y=pos_counts,
                name="Gene",
                marker_color=CLR_SCORE_POS,
                opacity=0.6,
            )
        )
        opt_thr = cd.get("optimal_threshold", 0.5)
        fig.add_vline(
            x=opt_thr,
            line_dash="dash",
            line_color=CLR_OPTIMAL,
            opacity=0.8,
            annotation_text=f"Threshold={opt_thr:.3f}",
        )
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title=dict(font=TITLE_FONT, text="Score Distribution (Best Model)"),
            xaxis=dict(title="Predicted Probability", range=[0, 1]),
            yaxis=dict(title="Count", type="log"),
            barmode="overlay",
            height=400,
            legend=LEGEND_HORIZONTAL,
        )
        return fig
    except Exception as e:
        logger.debug("Score histogram failed: %s", e)
        return None


def render_confusion_matrix_html(cm: Dict[str, int]) -> Optional[str]:
    """HTML confusion-matrix table with semantic coloring."""
    try:
        tp, fp, fn, tn = cm.get("tp", 0), cm.get("fp", 0), cm.get("fn", 0), cm.get("tn", 0)
        total = tp + fp + fn + tn
        if total == 0:
            return None

        recall = (tp / (tp + fn) * 100) if (tp + fn) > 0 else 0
        precision = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
        specificity = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0

        cell = "padding:8px 16px; text-align:right; border:1px solid #ddd;"
        header_cell = f"{cell} background:#f8f9fa; font-weight:600;"

        return f"""
            <table style="border-collapse:collapse; font-size:13px; margin-top:8px;">
                <tr>
                    <td style="{header_cell}"></td>
                    <td style="{header_cell}">Actual = Gene</td>
                    <td style="{header_cell}">Actual = Non-Gene</td>
                </tr>
                <tr>
                    <td style="{header_cell}">Predicted = Gene</td>
                    <td style="{cell} background:#d4edda;">{tp:,}</td>
                    <td style="{cell} background:#f8d7da;">{fp:,}</td>
                </tr>
                <tr>
                    <td style="{header_cell}">Predicted = Non-Gene</td>
                    <td style="{cell} background:#fff3cd;">{fn:,}</td>
                    <td style="{cell} background:#d4edda;">{tn:,}</td>
                </tr>
            </table>
            <div style="display:flex; gap:20px; flex-wrap:wrap; margin-top:12px;">
                <div class="summary-stat">
                    <div class="label">Recall</div>
                    <div class="value">{recall:.1f}%</div>
                    <div class="label metric-detail">{tp:,} / {tp + fn:,} actual genes</div>
                </div>
                <div class="summary-stat">
                    <div class="label">Precision</div>
                    <div class="value">{precision:.1f}%</div>
                    <div class="label metric-detail">{tp:,} / {tp + fp:,} predicted genes</div>
                </div>
                <div class="summary-stat">
                    <div class="label">Specificity</div>
                    <div class="value">{specificity:.1f}%</div>
                    <div class="label metric-detail">{tn:,} / {tn + fp:,} actual non-genes</div>
                </div>
            </div>"""
    except Exception as e:
        logger.debug("Confusion matrix failed: %s", e)
        return None
