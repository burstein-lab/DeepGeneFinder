"""Self-contained HTML training report with embedded Plotly charts."""

__all__ = ["generate_training_report"]

import html
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

import yaml

from gene_finder.training.reporting._chart_builders import (
    render_confusion_matrix_html,
    render_f1_chart,
    render_gradient_chart,
    render_loss_chart,
    render_lr_chart,
    render_metric_trends,
    render_pr_chart,
    render_roc_chart,
    render_score_histogram,
)
from gene_finder.utils.plotly_utils import (
    PLOTLY_CDN_URL,
    SHARED_CSS,
    TRAINING_CSS_EXT,
    fig_to_html,
)

logger = logging.getLogger(__name__)


def format_param_count(n: int) -> str:
    """Format parameter count with K/M suffix."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def _fmt(val: float, decimals: int = 4) -> str:
    return f"{val:.{decimals}f}"


# ---------------------------------------------------------------------------
# HTML builders
# ---------------------------------------------------------------------------

_CSS = SHARED_CSS + TRAINING_CSS_EXT


def _metrics_summary_html(best_metrics: Dict[str, Any], best_epoch: Optional[int]) -> str:
    items = [
        ("Genome F1", best_metrics.get("genome_f1")),
        ("Genome Precision", best_metrics.get("genome_precision")),
        ("Genome Recall", best_metrics.get("genome_recall")),
        ("ROC AUC", best_metrics.get("roc_auc")),
        ("PR AUC", best_metrics.get("pr_auc")),
        ("F1", best_metrics.get("f1_optimal")),
        ("Precision", best_metrics.get("precision_optimal")),
        ("Recall", best_metrics.get("recall_optimal")),
        ("Specificity", best_metrics.get("specificity_optimal")),
        ("Threshold", best_metrics.get("optimal_threshold")),
        ("Eval Loss", best_metrics.get("eval_loss")),
    ]
    boxes = ""
    for label, val in items:
        if val is not None:
            boxes += (
                f'<div class="metric-box">'
                f'<div class="value">{_fmt(val)}</div>'
                f'<div class="label">{label}</div></div>'
            )
    ep_str = f" (Epoch {best_epoch})" if best_epoch is not None else ""
    return f'<div class="card"><h2>Best Model Metrics{ep_str}</h2>' f'<div class="metrics-grid">{boxes}</div></div>'


def _epoch_table_html(epoch_metrics: List[Dict], best_epoch: Optional[int]) -> str:
    if not epoch_metrics:
        return ""

    cols = [
        ("Epoch", "epoch", "d"),
        ("Train Loss", "train_loss", ".4f"),
        ("Eval Loss", "eval_loss", ".4f"),
        ("LR", "learning_rate", ".2e"),
        ("Avg Grad", "avg_grad_norm", ".4f"),
        ("ROC AUC", "roc_auc", ".4f"),
        ("PR AUC", "pr_auc", ".4f"),
        ("F1", "f1_optimal", ".4f"),
        ("F0.5", "f05_optimal", ".4f"),
        ("F2", "f2_optimal", ".4f"),
        ("Precision", "precision_optimal", ".4f"),
        ("Recall", "recall_optimal", ".4f"),
        ("Specificity", "specificity_optimal", ".4f"),
        ("Bal Acc", "balanced_accuracy_optimal", ".4f"),
        ("Threshold", "optimal_threshold", ".3f"),
    ]
    header = "".join(f"<th>{c[0]}</th>" for c in cols)
    rows = []
    for m in epoch_metrics:
        ep = m.get("epoch")
        cls = ' class="best-row"' if ep is not None and ep == best_epoch else ""
        cells = []
        for _, key, fmt in cols:
            val = m.get(key)
            if val is not None:
                cells.append(f"<td>{val:{fmt}}</td>")
            else:
                cells.append("<td></td>")
        rows.append(f"<tr{cls}>{''.join(cells)}</tr>")

    return (
        '<div class="card"><h2>Per-Epoch Metrics</h2>'
        '<div class="table-wrap">'
        f'<table class="results"><thead><tr>{header}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
        "</div></div>"
    )


def _model_info_html(model_info: Dict[str, Any]) -> str:
    """Render model architecture summary card."""
    if not model_info:
        return ""

    total = model_info.get("total_params", 0)
    trainable = model_info.get("trainable_params", 0)

    items = [
        ("Model", model_info.get("name", "Unknown")),
        ("Parameters", f"{format_param_count(total)} ({total:,})"),
        ("Trainable", f"{format_param_count(trainable)} ({trainable:,})"),
    ]

    td = model_info.get("tower_dim")
    if td:
        items.append(("Tower Dim", str(td)))
    ed = model_info.get("embedding_dim")
    if ed:
        items.append(("Embedding Dim", str(ed)))
    ncd = model_info.get("non_coding_dilations")
    if ncd:
        items.append(("Non-Coding Dilations", str(list(ncd))))
    cl = model_info.get("coding_layers")
    if cl:
        items.append(("Coding Layers", str(cl)))
    chd = model_info.get("classifier_hidden_dim")
    if chd:
        items.append(("Classifier Hidden", str(chd)))

    up = model_info.get("upstream_bp")
    head = model_info.get("orf_head_bp")
    if up:
        items.append(("Context", f"up={up} start={head}"))

    rows = "".join(
        f"<tr><td style='font-weight:600; padding:6px 12px;'>{label}</td>"
        f"<td style='padding:6px 12px;'>{value}</td></tr>"
        for label, value in items
    )
    return (
        '<div class="card"><h2>Model Architecture</h2>'
        f'<table style="border-collapse:collapse; font-size:14px;">{rows}</table></div>'
    )


def _training_params_html(parsed_config: Dict[str, Any]) -> str:
    """Render training parameters card (right side of model architecture)."""
    if not parsed_config:
        return ""

    loss_cfg = parsed_config.get("loss", {})
    opt_cfg = parsed_config.get("optimizer", {})
    sched_cfg = parsed_config.get("scheduler", {})
    train_cfg = parsed_config.get("training", {})

    items: List[tuple] = []

    # Loss
    loss_name = loss_cfg.get("name", "")
    if loss_name:
        items.append(("Loss", loss_name))
    loss_params = loss_cfg.get("params", {})
    if loss_params:
        parts = []
        if "weight" in loss_params:
            parts.append(f"weight={loss_params['weight']}")
        if "label_smoothing" in loss_params:
            parts.append(f"smoothing={loss_params['label_smoothing']}")
        if "gamma" in loss_params:
            parts.append(f"gamma={loss_params['gamma']}")
        if "alpha" in loss_params:
            parts.append(f"alpha={loss_params['alpha']}")
        if parts:
            items.append(("Loss Params", ", ".join(parts)))

    # Optimizer
    opt_name = opt_cfg.get("name", "")
    opt_params = opt_cfg.get("params", {})
    if opt_name:
        opt_parts = [opt_name]
        for key in ("lr", "det_lr", "lw_lr"):  # train-two-phase records one LR per phase
            if key in opt_params:
                opt_parts.append(f"{key}={opt_params[key]:.1e}")
        if "weight_decay" in opt_params:
            opt_parts.append(f"wd={opt_params['weight_decay']}")
        items.append(("Optimizer", ", ".join(opt_parts)))

    # Scheduler
    sched_name = sched_cfg.get("name", "")
    if sched_name:
        items.append(("Scheduler", sched_name))

    # Training params
    bs = train_cfg.get("batch_size")
    if bs is not None:
        items.append(("Batch Size", str(bs)))
    gc = train_cfg.get("grad_clip")
    if gc is not None:
        items.append(("Grad Clip", str(gc)))
    prec = train_cfg.get("precision")
    if prec:
        items.append(("Precision", str(prec)))
    cm = train_cfg.get("checkpoint_metric")
    if cm:
        items.append(("Checkpoint Metric", cm))
    es = train_cfg.get("early_stopping_patience")
    if es is not None:
        items.append(("Early Stopping", f"patience={es}"))

    if not items:
        return ""

    rows = "".join(
        f"<tr><td style='font-weight:600; padding:6px 12px;'>{label}</td>"
        f"<td style='padding:6px 12px;'>{value}</td></tr>"
        for label, value in items
    )
    return (
        '<div class="card"><h2>Training Parameters</h2>'
        f'<table style="border-collapse:collapse; font-size:14px;">{rows}</table></div>'
    )


def _training_duration_html(epoch_metrics: List[Dict]) -> str:
    """Render training duration summary."""
    train_times = [m.get("train_elapsed_secs", 0) for m in epoch_metrics]
    eval_times = [m.get("eval_elapsed_secs", 0) for m in epoch_metrics]
    if not any(t > 0 for t in train_times):
        return ""

    total_secs = sum(train_times) + sum(eval_times)
    avg_epoch_secs = total_secs / len(epoch_metrics) if epoch_metrics else 0

    def _fmt_time(secs: float) -> str:
        if secs >= 3600:
            return f"{secs / 3600:.1f}h"
        if secs >= 60:
            return f"{secs / 60:.1f}m"
        return f"{secs:.0f}s"

    boxes = (
        f'<div class="metric-box"><div class="value">{_fmt_time(total_secs)}</div>'
        f'<div class="label">Total Time</div></div>'
        f'<div class="metric-box"><div class="value">{_fmt_time(avg_epoch_secs)}</div>'
        f'<div class="label">Avg Epoch</div></div>'
        f'<div class="metric-box"><div class="value">{len(epoch_metrics)}</div>'
        f'<div class="label">Epochs</div></div>'
    )
    return f'<div class="card"><h2>Training Duration</h2><div class="metrics-grid">{boxes}</div></div>'


def _early_stopping_html(es_info: Dict[str, Any]) -> str:
    """Render early stopping status."""
    if not es_info:
        return ""

    triggered = es_info.get("triggered", False)
    patience = es_info.get("patience", 0)
    best_score = es_info.get("best_score", 0)
    metric = es_info.get("metric", "")
    stopped_epoch = es_info.get("stopped_epoch")

    status = "Triggered" if triggered else "Not triggered"
    status_color = "#d55e00" if triggered else "#029e73"

    parts = [
        f"<strong>Status:</strong> <span style='color:{status_color};font-weight:600;'>{status}</span>",
        f"<strong>Patience:</strong> {patience} epochs",
        f"<strong>Metric:</strong> {metric} (best = {_fmt(best_score)})",
    ]
    if stopped_epoch is not None:
        parts.append(f"<strong>Stopped at:</strong> epoch {stopped_epoch}")

    return '<div class="card"><h2>Early Stopping</h2>' f'<p style="font-size:14px;">{"<br>".join(parts)}</p></div>'


_DATA_LABELS = {
    "detection_cache": "Detection cache (phase 1)",
    "group_cache": "Stop-group cache (phase 2)",
    "tune_dir": "Tune genomes (per-epoch validation, thresholds)",
    "final_eval_dir": "Final eval genomes",
}


def _dataset_config_html(parsed_config: Dict[str, Any]) -> str:
    """Render the training / evaluation data locations."""
    data_cfg = parsed_config.get("data", {})
    if not data_cfg:
        return ""

    def _short_path(p: str) -> str:
        """Show last 2 path segments for readability."""
        parts = p.replace("\\", "/").rstrip("/").split("/")
        return "/".join(parts[-2:]) if len(parts) > 2 else p

    items: List[str] = []

    train_dir = data_cfg.get("train_dir")
    eval_dir = data_cfg.get("eval_dir")
    if train_dir and eval_dir and train_dir == eval_dir:
        items.append(
            f"<strong>Dataset:</strong> <span class='path' title='{html.escape(str(train_dir))}'>"
            f"{html.escape(_short_path(str(train_dir)))}</span>"
        )
    else:
        if train_dir:
            items.append(
                f"<strong>Train Dataset:</strong> <span class='path' title='{html.escape(str(train_dir))}'>"
                f"{html.escape(_short_path(str(train_dir)))}</span>"
            )
        if eval_dir:
            items.append(
                f"<strong>Eval Dataset:</strong> <span class='path' title='{html.escape(str(eval_dir))}'>"
                f"{html.escape(_short_path(str(eval_dir)))}</span>"
            )

    # Other data locations a recipe records (two_phase: its caches and genome directories), labelled by role.
    for key, value in data_cfg.items():
        if key in ("train_dir", "eval_dir") or not isinstance(value, str) or not value:
            continue
        label = _DATA_LABELS.get(key, key.replace("_", " ").capitalize())
        items.append(
            f"<strong>{html.escape(label)}:</strong> <span class='path' title='{html.escape(value)}'>"
            f"{html.escape(_short_path(value))}</span>"
        )

    if not items:
        return ""

    return f'<div class="dataset-info">{"<br>".join(items)}</div>'


def _provenance_html(config_yaml: Optional[str], parsed_config: Optional[Dict[str, Any]] = None) -> str:
    """Render the data locations and the full config YAML."""
    content_parts = []

    # Data locations (visible)
    if parsed_config:
        ds_html = _dataset_config_html(parsed_config)
        if ds_html:
            content_parts.append(ds_html)

    # Full YAML (collapsible)
    if config_yaml:
        escaped = html.escape(config_yaml)
        content_parts.append(
            '<details style="margin-top:8px;">'
            "<summary>Full Configuration YAML</summary>"
            f'<pre style="margin-top:6px; font-size:11px; max-height:400px; overflow:auto;"><code>{escaped}</code></pre>'
            "</details>"
        )

    if not content_parts:
        return ""
    return '<div class="card"><h2>Training Configuration</h2>' f'{"".join(content_parts)}' "</div>"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_training_report(
    epoch_metrics: List[Dict[str, float]],
    best_epoch: Optional[int],
    best_curve_data: Dict[str, Any],
    save_path: str,
    export_graphs: bool = False,
    run_dir: Optional[str] = None,
    config_yaml: Optional[str] = None,
    model_info: Optional[Dict[str, Any]] = None,
    early_stopping_info: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
) -> None:
    """Generate a self-contained HTML training report with Plotly charts.

    Args:
        epoch_metrics: One dict per epoch with scalar metrics.
        best_epoch: Epoch number of the best model.
        best_curve_data: curve_data dict from the best model's evaluation.
        save_path: Output HTML file path.
        export_graphs: If True, save each chart as PNG in a ``figures/`` subdirectory.
        run_dir: Run output directory path (displayed in report).
        config_yaml: Resolved training config YAML string (displayed in collapsible section).
        model_info: Model architecture metadata (name, param counts, layer config).
        early_stopping_info: Early stopping state (patience, triggered, best_score).
        run_name: Name of this run (train-two-phase: the checkpoint's file stem). Shown in the page title.
    """
    try:
        best_curve_data = best_curve_data or {}

        # Parse config YAML for structured extraction
        parsed_config: Dict[str, Any] = {}
        if config_yaml:
            try:
                parsed_config = yaml.safe_load(config_yaml) or {}
            except Exception:
                parsed_config = {}

        # Build best-model scalar metrics dict for the summary cards
        best_metrics: Dict[str, Any] = {}
        if best_epoch is not None:
            for m in epoch_metrics:
                if m.get("epoch") == best_epoch:
                    best_metrics = m
                    break

        # --- Build figures dict ---
        figures = {
            "loss_curves": render_loss_chart(epoch_metrics, best_epoch),
            "metric_trends": render_metric_trends(epoch_metrics, best_epoch),
            "roc_curve": render_roc_chart(best_curve_data),
            "pr_curve": render_pr_chart(best_curve_data),
            "f1_threshold": render_f1_chart(best_curve_data),
            "lr_schedule": render_lr_chart(epoch_metrics),
            "gradient_norms": render_gradient_chart(
                epoch_metrics,
                grad_clip=parsed_config.get("training", {}).get("grad_clip") if parsed_config else None,
            ),
            "score_histogram": render_score_histogram(best_curve_data),
        }

        # Export graphs (PNG) if requested
        if export_graphs:
            from gene_finder.utils.export_figures import save_figures

            save_figures(
                {k: v for k, v in figures.items() if v is not None},
                os.path.dirname(os.path.abspath(save_path)),
                report_prefix="training",
            )

        # Convert to HTML
        fig_html = {k: fig_to_html(v) for k, v in figures.items() if v is not None}

        # Confusion matrix as HTML table (not Plotly)
        cm_html = render_confusion_matrix_html(best_metrics.get("confusion_matrix", {}) if best_metrics else {})
        if cm_html:
            fig_html["confusion_heatmap"] = cm_html

        # --- Assemble sections ---
        sections: List[str] = []
        nav_links: List[str] = []

        # 1. Best model metrics summary
        if best_metrics:
            sections.append(f'<div id="metrics">{_metrics_summary_html(best_metrics, best_epoch)}</div>')
            nav_links.append('<a href="#metrics">Metrics</a>')

        # 2. Model architecture + Training parameters (collapsible)
        model_html = _model_info_html(model_info) if model_info else ""
        params_html = _training_params_html(parsed_config) if parsed_config else ""
        if model_html or params_html:
            sections.append(
                f'<div class="card" id="model"><details class="per-group" open>'
                f"<summary>Model &amp; Training Parameters</summary>"
                f'<div class="side-by-side"><div>{model_html}</div><div>{params_html}</div></div>'
                f"</details></div>"
            )
            nav_links.append('<a href="#model">Model</a>')

        # 3. Loss + trends (side by side)
        if "loss_curves" in fig_html or "metric_trends" in fig_html:
            inner = ""
            if "loss_curves" in fig_html:
                inner += f"<div>{fig_html['loss_curves']}</div>"
            if "metric_trends" in fig_html:
                inner += f"<div>{fig_html['metric_trends']}</div>"
            sections.append(
                f'<div class="card" id="progress"><h2>Training Progress</h2><div class="side-by-side">{inner}</div></div>'
            )
            nav_links.append('<a href="#progress">Progress</a>')

        # 4. Training dynamics: LR + gradient norms (side by side)
        if "lr_schedule" in fig_html or "gradient_norms" in fig_html:
            inner = ""
            if "lr_schedule" in fig_html:
                inner += f"<div>{fig_html['lr_schedule']}</div>"
            if "gradient_norms" in fig_html:
                inner += f"<div>{fig_html['gradient_norms']}</div>"
            sections.append(
                f'<div class="card" id="dynamics"><h2>Training Dynamics</h2><div class="side-by-side">{inner}</div></div>'
            )
            nav_links.append('<a href="#dynamics">Dynamics</a>')

        # 5. ROC + PR (side by side)
        if "roc_curve" in fig_html or "pr_curve" in fig_html:
            inner = ""
            if "roc_curve" in fig_html:
                inner += f"<div>{fig_html['roc_curve']}</div>"
            if "pr_curve" in fig_html:
                inner += f"<div>{fig_html['pr_curve']}</div>"
            sections.append(
                f'<div class="card" id="curves"><h2>Classification Curves (Best Model)</h2><div class="side-by-side">{inner}</div></div>'
            )
            nav_links.append('<a href="#curves">Curves</a>')

        # 6. Score distribution + confusion matrix (side by side)
        if "score_histogram" in fig_html or "confusion_heatmap" in fig_html:
            inner = ""
            if "score_histogram" in fig_html:
                inner += f"<div>{fig_html['score_histogram']}</div>"
            if "confusion_heatmap" in fig_html:
                inner += f"<div>{fig_html['confusion_heatmap']}</div>"
            sections.append(
                f'<div class="card" id="scores"><h2>Score Distribution &amp; Confusion Matrix (Best Model)</h2>'
                f'<div class="side-by-side">{inner}</div></div>'
            )
            nav_links.append('<a href="#scores">Scores</a>')

        # 7. F1 vs threshold (full width)
        if "f1_threshold" in fig_html:
            sections.append(
                f'<div class="card" id="f1-threshold"><h2>F1 vs Threshold (Best Model)</h2>{fig_html["f1_threshold"]}</div>'
            )
            nav_links.append('<a href="#f1-threshold">F1 Threshold</a>')

        # 8. Epoch table
        table = _epoch_table_html(epoch_metrics, best_epoch)
        if table:
            sections.append(f'<div id="epochs">{table}</div>')
            nav_links.append('<a href="#epochs">Epochs</a>')

        # 9. Early stopping
        if early_stopping_info:
            sections.append(f'<div id="early-stopping">{_early_stopping_html(early_stopping_info)}</div>')

        # 10. Training duration
        duration_html = _training_duration_html(epoch_metrics)
        if duration_html:
            sections.append(f'<div id="duration">{duration_html}</div>')
            nav_links.append('<a href="#duration">Duration</a>')

        # 11. Provenance: data locations and the full YAML
        prov = _provenance_html(config_yaml, parsed_config)
        if prov:
            sections.append(f'<div id="configuration">{prov}</div>')
            nav_links.append('<a href="#configuration">Configuration</a>')

        # --- Title + Subtitle ---
        n_epochs = len(epoch_metrics)
        parts = [f"{n_epochs} epoch{'s' if n_epochs != 1 else ''}"]
        if best_epoch is not None:
            parts.append(f"best model at epoch {best_epoch}")
        parts.append(datetime.now().strftime("%Y-%m-%d %H:%M"))
        subtitle = " &middot; ".join(parts)

        title_suffix = f" &mdash; {html.escape(run_name)}" if run_name else ""
        run_dir_subtitle = f'<p class="subtitle">{html.escape(run_dir)}</p>' if run_dir else ""

        nav_bar = f'<div class="nav-bar">{"".join(nav_links)}</div>' if nav_links else ""

        page = (
            '<!DOCTYPE html><html lang="en"><head>'
            '<meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>DeepGeneFinder Training Report{title_suffix}</title>"
            f'<script src="{PLOTLY_CDN_URL}"></script>'
            f"<style>{_CSS}</style>"
            "</head><body>"
            f"<h1>DeepGeneFinder Training Report{title_suffix}</h1>"
            f'<p class="subtitle">{subtitle}</p>'
            f"{run_dir_subtitle}"
            f"{nav_bar}"
            f'{"".join(sections)}'
            "</body></html>"
        )

        dir_name = os.path.dirname(os.path.abspath(save_path))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(page)
        logger.info("Saved training report to %s", save_path)

    except Exception as e:
        logger.warning("Failed to save training report: %s", e, exc_info=True)
