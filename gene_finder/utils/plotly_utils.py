"""Shared Plotly colors, fonts, CSS and helpers of the training and inference HTML reports.

Color palette is colorblind-safe (Okabe-Ito inspired).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Tuple

import numpy as np
import plotly.graph_objects as go

if TYPE_CHECKING:
    import pandas as pd

# ---------------------------------------------------------------------------
# Plotly CDN - pinned for stability
# ---------------------------------------------------------------------------

PLOTLY_CDN_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js"

# ---------------------------------------------------------------------------
# Color palette - colorblind-safe
# ---------------------------------------------------------------------------

CLR_DGF = "#0173b2"

# Semantic
CLR_GENE = "#029e73"
CLR_NONGENE = "#d5d8dc"
CLR_BG = "#fafafa"

# Training chart colors
CLR_TRAIN_LOSS = "#0173b2"
CLR_EVAL_LOSS = "#d55e00"
CLR_ROC = "#0173b2"
CLR_PR = "#de8f05"
CLR_F1_TREND = "#029e73"
CLR_BEST_EPOCH = "#029e73"
CLR_OPTIMAL = "#d55e00"

# Training dynamics colors
CLR_LR = "#cc79a7"
CLR_GRAD_AVG = "#0173b2"
CLR_GRAD_MAX = "#d55e00"
CLR_SCORE_POS = "#029e73"
CLR_SCORE_NEG = "#d55e00"

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

PLOTLY_LAYOUT = dict(
    font=dict(family="'Segoe UI', Arial, sans-serif", size=13),
    plot_bgcolor=CLR_BG,
    margin=dict(t=55, b=65, l=65, r=30),
)

TITLE_FONT = dict(size=16)
AXIS_TITLE_FONT = dict(size=14)
LEGEND_FONT = dict(size=12)

LINE_WIDTH_DATA = 2.0
LINE_WIDTH_REFERENCE = 1.5

LEGEND_HORIZONTAL = dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=LEGEND_FONT)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fig_to_html(fig: go.Figure) -> str:
    """Convert a Plotly figure to embeddable HTML (no JS header)."""
    return fig.to_html(full_html=False, include_plotlyjs=False)


# Maximum number of points kept per curve for HTML report data.
_MAX_CURVE_POINTS = 2_000


def downsample_curve(*arrays: np.ndarray, max_points: int = _MAX_CURVE_POINTS) -> Tuple[List, ...]:
    """Uniformly downsample parallel arrays, always keeping the first and last points.

    sklearn metrics (``roc_curve``, ``precision_recall_curve``) can return
    hundreds of thousands of unique thresholds.  Keeping them all inflates the
    Plotly JSON to tens of megabytes.  2 000 points is visually
    indistinguishable from the full curve in a browser chart.

    Returns plain Python lists so that downstream JSON serialisation (Plotly
    ``to_html``) avoids per-element numpy scalar repr overhead.
    """
    n = len(arrays[0])
    if n <= max_points:
        return tuple(a.tolist() if isinstance(a, np.ndarray) else list(a) for a in arrays)
    idx = np.linspace(0, n - 1, max_points, dtype=int)
    idx = np.unique(idx)  # de-dup when n is small relative to max_points
    return tuple(a[idx].tolist() if isinstance(a, np.ndarray) else [a[i] for i in idx] for a in arrays)


# ---------------------------------------------------------------------------
# Shared chart builders (used by the inference report)
# ---------------------------------------------------------------------------


def confidence_histogram(df: "pd.DataFrame", threshold: float) -> go.Figure:
    """Confidence score distribution histogram split by gene/non-gene."""
    genes = df.loc[df["score"] >= threshold, "score"]
    nongenes = df.loc[df["score"] < threshold, "score"]

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=nongenes, nbinsx=50, name="Non-gene", marker_color=CLR_NONGENE, opacity=0.8))
    fig.add_trace(go.Histogram(x=genes, nbinsx=50, name="Gene", marker_color=CLR_GENE, opacity=0.8))
    fig.add_vline(x=threshold, line_dash="dash", line_color="#e74c3c", annotation_text=f"threshold={threshold}")
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Confidence Score Distribution", font=TITLE_FONT),
        xaxis_title=dict(text="Score", font=AXIS_TITLE_FONT),
        yaxis_title=dict(text="Count", font=AXIS_TITLE_FONT),
        barmode="stack",
        legend=LEGEND_HORIZONTAL,
    )
    return fig


def gene_density_chart(df: "pd.DataFrame", threshold: float, top_n: int = 30) -> go.Figure:
    """Horizontal bar chart of gene density by contig."""
    genes = df[df["score"] >= threshold]
    counts = genes.groupby("sequence_id").size().nlargest(top_n).sort_values(ascending=True)

    fig = go.Figure(go.Bar(x=counts.values, y=counts.index.astype(str), orientation="h", marker_color=CLR_DGF))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Top {min(top_n, len(counts))} Contigs by Gene Count", font=TITLE_FONT),
        xaxis_title=dict(text="Predicted Genes", font=AXIS_TITLE_FONT),
        yaxis_title=dict(text="Contig", font=AXIS_TITLE_FONT),
        height=max(400, len(counts) * 22 + 100),
    )
    return fig


def length_distribution(df: "pd.DataFrame", threshold: float) -> go.Figure:
    """ORF length distribution histogram split by gene/non-gene."""
    genes = df.loc[df["score"] >= threshold, "length"]
    nongenes = df.loc[df["score"] < threshold, "length"]

    fig = go.Figure()
    fig.add_trace(go.Histogram(x=nongenes, nbinsx=50, name="Non-gene", marker_color=CLR_NONGENE, opacity=0.8))
    fig.add_trace(go.Histogram(x=genes, nbinsx=50, name="Gene", marker_color=CLR_GENE, opacity=0.8))
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="ORF Length Distribution", font=TITLE_FONT),
        xaxis_title=dict(text="Length (bp)", font=AXIS_TITLE_FONT),
        yaxis_title=dict(text="Count", font=AXIS_TITLE_FONT),
        barmode="stack",
        legend=LEGEND_HORIZONTAL,
    )
    return fig


# ---------------------------------------------------------------------------
# Shared CSS
# ---------------------------------------------------------------------------

SHARED_CSS = """\
* { box-sizing: border-box; }
body {
    font-family: 'Segoe UI', Arial, sans-serif;
    margin: 0 auto; padding: 20px;
    max-width: 1400px;
    background-color: #f0f2f5; color: #333;
}
h1 {
    color: #1a1a2e; text-align: center;
    font-size: 30px; font-weight: 700;
    margin-bottom: 6px; letter-spacing: -0.5px;
}
h2 {
    color: #2c3e50; font-size: 20px; font-weight: 600;
    border-bottom: 2px solid #3498db;
    padding-bottom: 8px; margin-top: 28px;
}
h3 {
    color: #2c3e50; font-size: 16px;
    border-bottom: 1px solid #eee;
    padding-bottom: 4px; margin-top: 24px;
}
.summary {
    background: white; padding: 24px;
    border-radius: 10px; margin-bottom: 20px;
    box-shadow: 0 1px 8px rgba(0,0,0,0.06);
    text-align: center;
}
.summary-stat {
    display: inline-block; margin: 8px 18px; text-align: center;
}
.summary-stat .label {
    font-weight: 600; color: #888;
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px;
}
.summary-stat .value {
    font-size: 28px; font-weight: 700; color: #1a1a2e;
}
.card, .chart-container {
    background: white; padding: 20px;
    border-radius: 10px; margin-bottom: 16px;
    box-shadow: 0 1px 8px rgba(0,0,0,0.06);
}
.side-by-side {
    display: grid; grid-template-columns: 1fr 1fr;
    gap: 12px; margin-top: 8px;
}
details.per-group { margin-top: 12px; }
details.per-group summary {
    cursor: pointer; font-size: 13px; color: #1a73e8;
    font-weight: 500; padding: 6px 0;
}
details.per-group summary:hover { text-decoration: underline; }
table.results {
    width: 100%; border-collapse: collapse; margin: 15px 0; font-size: 13px;
}
table.results th, table.results td {
    padding: 8px 12px; text-align: left; border-bottom: 1px solid #e0e0e0;
}
table.results th {
    background: #f8f9fa; font-weight: 600; color: #495057;
    font-size: 12px; text-transform: uppercase; letter-spacing: 0.3px;
}
table.results tr:hover { background: #f8f9fa; }
.subtitle { color: #888; font-size: 14px; text-align: center; margin-bottom: 20px; }
.footer { text-align: center; color: #aaa; margin-top: 30px; padding: 16px; font-size: 12px; }
@media (max-width: 700px) { .side-by-side { grid-template-columns: 1fr; } }
"""

# Report-specific CSS extensions
_NAV_BAR_CSS = """\
.nav-bar {
    position: sticky; top: 0; z-index: 100;
    background: rgba(255,255,255,0.97);
    border-bottom: 1px solid #ddd;
    padding: 8px 0; margin-bottom: 20px; text-align: center;
    box-shadow: 0 1px 6px rgba(0,0,0,0.06);
    backdrop-filter: blur(6px);
}
.nav-bar a {
    display: inline-block; padding: 6px 14px; margin: 0 3px;
    text-decoration: none; color: #555;
    border-radius: 4px; font-size: 14px; font-weight: 500;
    transition: background 0.15s;
}
.nav-bar a:hover { background: #e8f0fe; color: #1a73e8; }
"""

TRAINING_CSS_EXT = _NAV_BAR_CSS + """\
.metrics-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 12px;
}
.metric-box {
    background: linear-gradient(180deg, #fbfcfd 0%, #f4f6f8 100%);
    border: 1px solid #e2e6ea;
    border-radius: 8px;
    padding: 14px 12px;
    text-align: center;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.75);
}
.metric-box .value { font-size: 1.4rem; font-weight: 700; color: #111; letter-spacing: -0.02em; }
.metric-box .label { font-size: .78rem; color: #5f6b76; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.04em; }
.summary-stat .label.metric-detail {
    font-size: 9px;
    color: #7a7f87;
    margin-top: 4px;
    letter-spacing: 0.02em;
    text-transform: none;
    font-weight: 500;
}
.best-row { background: #e8f5e9 !important; font-weight: 600; }
.table-wrap {
    max-height: 600px; overflow-y: auto;
    border: 1px solid #eee; border-radius: 6px;
}
.dataset-info { font-size: 13px; line-height: 1.8; margin-bottom: 8px; }
.dataset-info .path { font-family: monospace; font-size: 12px; color: #555; }
"""
