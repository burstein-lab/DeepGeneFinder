"""Self-contained HTML report for gene prediction inference results.

Generates a single-file HTML report with Plotly charts and summary statistics.
Reuses colors, layout, and CSS from ``gene_finder.utils.plotly_utils``.
"""

import datetime
import html as html_lib
import logging
from pathlib import Path
from typing import Optional, Union

import pandas as pd
import plotly.graph_objects as go

from gene_finder.inference.summary import summarize_predictions
from gene_finder.utils.plotly_utils import (
    AXIS_TITLE_FONT,
    CLR_DGF,
    CLR_GENE,
    CLR_NONGENE,
    PLOTLY_CDN_URL,
    PLOTLY_LAYOUT,
    SHARED_CSS,
    TITLE_FONT,
    confidence_histogram,
    fig_to_html,
    gene_density_chart,
    length_distribution,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CSS extension for inference report
# ---------------------------------------------------------------------------

_INFERENCE_CSS = """\
.threshold-line { stroke: #e74c3c; stroke-width: 2; stroke-dasharray: 6,3; }
.gene-badge { background: #029e73; color: white; padding: 2px 8px; border-radius: 4px; font-size: 12px; }
.nongene-badge { background: #d5d8dc; color: #333; padding: 2px 8px; border-radius: 4px; font-size: 12px; }
table.predictions { font-size: 12px; }
table.predictions td { font-family: monospace; }
.config-section { margin-top: 20px; }
.config-section pre { background: #f8f9fa; padding: 12px; border-radius: 6px; font-size: 12px; overflow-x: auto; }
"""


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------


def _contig_gene_map_fig(df: pd.DataFrame, threshold: float, top_n: int = 5, max_orfs: int = 5000) -> go.Figure:
    genes = df[df["score"] >= threshold]
    top_contigs = genes.groupby("sequence_id").size().nlargest(top_n).index.tolist()
    contig_idx = {c: i for i, c in enumerate(top_contigs)}

    fig = go.Figure()

    # Build one trace per category using None separators between segments
    for label, color, is_gene in [("Gene", CLR_GENE, True), ("Non-gene", CLR_NONGENE, False)]:
        xs, ys, hovers = [], [], []
        for contig in top_contigs:
            cdf = df[df["sequence_id"] == contig].head(max_orfs)
            subset = cdf[cdf["score"] >= threshold] if is_gene else cdf[cdf["score"] < threshold]
            ci = contig_idx[contig]
            for _, row in subset.iterrows():
                y_offset = ci + (0.15 if row["strand"] == "+" else -0.15)
                xs.extend([row["start"], row["stop"], None])
                ys.extend([y_offset, y_offset, None])
                hovers.extend(
                    [f"{contig}:{row['start']}-{row['stop']} ({row['strand']}) score={row['score']:.3f}"] * 2 + [None]
                )
        if xs:
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(width=4, color=color),
                    name=label,
                    hovertext=hovers,
                    hoverinfo="text",
                )
            )

    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text=f"Gene Map - Top {len(top_contigs)} Contigs", font=TITLE_FONT),
        xaxis_title=dict(text="Position (bp)", font=AXIS_TITLE_FONT),
        yaxis=dict(
            tickvals=list(range(len(top_contigs))),
            ticktext=[str(c)[:30] for c in top_contigs],
            title=dict(text="Contig", font=AXIS_TITLE_FONT),
        ),
        height=max(300, len(top_contigs) * 80 + 100),
    )
    return fig


def _strand_frame_figs(df: pd.DataFrame, threshold: float):
    """Return (strand-balance, frame-balance) figures for genes above threshold."""
    genes = df[df["score"] >= threshold]

    strand_counts = genes["strand"].value_counts()
    fig_strand = go.Figure(
        go.Bar(x=strand_counts.index.tolist(), y=strand_counts.values, marker_color=[CLR_DGF, CLR_GENE])
    )
    fig_strand.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Strand Balance (Genes)", font=TITLE_FONT),
        xaxis_title=dict(text="Strand", font=AXIS_TITLE_FONT),
        yaxis_title=dict(text="Count", font=AXIS_TITLE_FONT),
    )

    frame_counts = genes["frame"].value_counts().sort_index()
    fig_frame = go.Figure(
        go.Bar(x=frame_counts.index.astype(str).tolist(), y=frame_counts.values, marker_color=CLR_DGF)
    )
    fig_frame.update_layout(
        **PLOTLY_LAYOUT,
        title=dict(text="Frame Balance (Genes)", font=TITLE_FONT),
        xaxis_title=dict(text="Frame", font=AXIS_TITLE_FONT),
        yaxis_title=dict(text="Count", font=AXIS_TITLE_FONT),
    )
    return fig_strand, fig_frame


def _predictions_table(df: pd.DataFrame, max_rows: int = 500) -> str:
    # Every row is an emitted call (see generate_inference_report), so none is filtered by score here.
    genes = df.sort_values("score", ascending=False).head(max_rows)
    if genes.empty:
        return "<p>No genes predicted.</p>"

    # "partial": partial-genes runs (`predict --partial-genes`) - the Prodigal-style open-end code, so a call cut by a
    # contig end is not mistaken for a complete gene in the table.
    cols = ["sequence_id", "start", "stop", "strand", "frame", "score", "length", "partial"]
    display_cols = [c for c in cols if c in genes.columns]

    rows_html = []
    for _, row in genes[display_cols].iterrows():
        cells = "".join(
            f"<td>{row[c]:.4f}</td>" if c == "score" else f"<td>{html_lib.escape(str(row[c]))}</td>"
            for c in display_cols
        )
        rows_html.append(f"<tr>{cells}</tr>")

    header = "".join(f"<th>{html_lib.escape(c)}</th>" for c in display_cols)
    n_genes = len(df)
    truncated = f" (showing top {max_rows} of {n_genes:,})" if n_genes > max_rows else ""

    return f"""
    <h3>Predicted Genes{truncated}</h3>
    <div class="table-wrap" style="max-height:500px;overflow-y:auto;">
    <table class="results predictions">
        <thead><tr>{header}</tr></thead>
        <tbody>{"".join(rows_html)}</tbody>
    </table>
    </div>
    """


# ---------------------------------------------------------------------------
# Main report generator
# ---------------------------------------------------------------------------


def generate_inference_report(
    df: pd.DataFrame,
    output_path: Union[str, Path],
    fasta_path: Optional[str] = None,
    threshold: float = 0.5,
    config: Optional[dict] = None,
    export_graphs: bool = False,
    threshold_label: Optional[str] = None,
) -> None:
    """Generate a self-contained HTML inference report.

    Args:
        df: Unified predictions DataFrame (from to_dataframe() or load_predictions()).
        output_path: Where to write the HTML file.
        fasta_path: Original input path (for display only).
        threshold: The model's scalar score threshold - shown and drawn on the score histogram for reference only;
            every row of ``df`` counts as a predicted gene (it holds only emitted calls).
        config: Optional config dict to display in the report.
        export_graphs: If True, also save each chart as a standalone image under ``figures/``.
        threshold_label: What the summary's "Threshold" tile shows (default: ``threshold``); ``predict`` names the
            length-bin gate there when that regime selected the calls.
    """
    # `df` holds only the calls the pipeline emitted: its length-conditional thresholds (some bins well below
    # `threshold`) and, with partial genes, the partial-gene classifier's cut (partial calls can score below 0.5)
    # already applied. So every row is a predicted gene: re-cutting at the scalar `threshold` would hide real calls.
    # It is still shown, and drawn on the score histogram, for reference.
    every_call = float("-inf")  # the "gene" cut-off for the counts and the gene charts
    stats = summarize_predictions(df, every_call)
    n_total, n_genes, n_contigs = stats["n_total"], stats["n_genes"], stats["n_contigs"]
    mean_length = int(df["length"].mean()) if n_genes > 0 else 0
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    partial_html = ""
    if "partial" in df.columns:  # partial-genes run: how many calls run off a contig end
        n_partial = int((df["partial"].fillna("00").astype(str) != "00").sum())
        partial_html = (
            f'\n        <div class="summary-stat"><div class="label">Partial Genes</div>'
            f'<div class="value">{n_partial:,}</div></div>'
        )

    # Summary stats row
    summary_html = f"""
    <div class="summary">
        <div class="summary-stat"><div class="label">Total Calls</div><div class="value">{n_total:,}</div></div>
        <div class="summary-stat"><div class="label">Predicted Genes</div><div class="value" style="color:{CLR_GENE}">{n_genes:,}</div></div>
        <div class="summary-stat"><div class="label">Contigs</div><div class="value">{n_contigs:,}</div></div>
        <div class="summary-stat"><div class="label">Mean Gene Length</div><div class="value">{mean_length:,} bp</div></div>
        <div class="summary-stat"><div class="label">Threshold</div><div class="value">{threshold if threshold_label is None else threshold_label}</div></div>{partial_html}
    </div>
    """

    # Build figures as go.Figure objects (so they can also be exported as standalone images),
    # then assemble the chart HTML in display order.
    figures: dict = {}
    if n_total > 0:
        figures["confidence_histogram"] = confidence_histogram(df, threshold)
        figures["length_distribution"] = length_distribution(df, every_call)
        if n_genes > 0:
            figures["gene_density"] = gene_density_chart(df, every_call)
            figures["contig_gene_map"] = _contig_gene_map_fig(df, every_call)
            figures["strand_balance"], figures["frame_balance"] = _strand_frame_figs(df, every_call)

    if export_graphs and figures:
        from gene_finder.utils.export_figures import save_figures

        save_figures(figures, str(Path(output_path).parent), report_prefix="inference")

    charts = []
    if n_total > 0:
        charts.append(f'<div class="chart-container">{fig_to_html(figures["confidence_histogram"])}</div>')
        if n_genes > 0:
            charts.append(f'<div class="chart-container">{fig_to_html(figures["gene_density"])}</div>')
            charts.append(f'<div class="chart-container">{fig_to_html(figures["contig_gene_map"])}</div>')
        charts.append(f'<div class="chart-container">{fig_to_html(figures["length_distribution"])}</div>')
        if n_genes > 0:
            charts.append(
                '<div class="chart-container"><div class="side-by-side">'
                f'{fig_to_html(figures["strand_balance"])}{fig_to_html(figures["frame_balance"])}</div></div>'
            )
            charts.append(f'<div class="card">{_predictions_table(df)}</div>')

    # Config section
    config_html = ""
    if config:
        import json

        config_html = f"""
        <details class="config-section per-group">
            <summary>Inference Configuration</summary>
            <pre>{html_lib.escape(json.dumps(config, indent=2, default=str))}</pre>
        </details>
        """

    fasta_display = html_lib.escape(str(fasta_path)) if fasta_path else "N/A"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>DeepGeneFinder - Inference Report</title>
    <script src="{PLOTLY_CDN_URL}"></script>
    <style>{SHARED_CSS}\n{_INFERENCE_CSS}</style>
</head>
<body>
    <h1>DeepGeneFinder - Inference Report</h1>
    <div class="subtitle">Input: {fasta_display} &nbsp;|&nbsp; {now}</div>
    {summary_html}
    {"".join(charts)}
    {config_html}
    <div class="footer">Generated by DeepGeneFinder</div>
</body>
</html>
"""

    Path(output_path).write_text(html_content, encoding="utf-8")
    logger.info(f"Inference report written to {output_path}")
