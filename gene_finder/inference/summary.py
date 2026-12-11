"""Summary statistics over a predictions DataFrame.

Used by the HTML report (``inference/report.py``). This only computes the numbers; the caller formats them.
"""

from typing import TYPE_CHECKING, Dict

if TYPE_CHECKING:
    import pandas as pd


def summarize_predictions(df: "pd.DataFrame", threshold: float) -> Dict[str, float]:
    """Return ``{n_total, n_genes, n_contigs, pos_rate}`` for a predictions frame.

    ``n_genes`` counts ORFs scoring at/above ``threshold``; ``pos_rate`` is the
    gene fraction (0.0 when the frame is empty).
    """
    n_total = len(df)
    n_genes = int((df["score"] >= threshold).sum())
    n_contigs = int(df["sequence_id"].nunique())
    pos_rate = n_genes / n_total if n_total > 0 else 0.0
    return {"n_total": n_total, "n_genes": n_genes, "n_contigs": n_contigs, "pos_rate": pos_rate}
