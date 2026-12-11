"""Shared test helpers: reference ORF finder and tiny GeneModel builders."""

from typing import Optional

import numpy as np
import torch

_RC_TR = str.maketrans({"A": "T", "T": "A", "C": "G", "G": "C"})


def _rc(seq: str) -> str:
    """Reverse complement (A<->T, C<->G; other chars including N pass through)."""
    return seq.translate(_RC_TR)[::-1]


# ---------------------------------------------------------------------------
# ORF finder reference implementations (pure-Python, no GPU)
# ---------------------------------------------------------------------------


def _scan_codons_indices(seq: str, start_set, stop_set):
    """Return (starts, stops) indices where a codon begins on 'seq'."""
    starts, stops = [], []
    n = len(seq)
    for i in range(0, n - 2):
        c = seq[i : i + 3]
        if c in start_set:
            starts.append(i)
        if c in stop_set:
            stops.append(i)
    return np.array(starts, dtype=np.int64), np.array(stops, dtype=np.int64)


def _orfs_reference_on_plus(seq: str, start_set, stop_set):
    """
    Reference ORFs on the plus strand: returns (starts, ends_exclusive) as numpy int32 arrays.
    For each frame, pair each start with the earliest stop strictly after it.
    """
    s_all, t_all = _scan_codons_indices(seq, start_set, stop_set)
    sf, tf = s_all % 3, t_all % 3
    orf_s, orf_t = [], []
    for frame in (0, 1, 2):
        s = s_all[sf == frame]
        t = t_all[tf == frame]
        if len(s) == 0 or len(t) == 0:
            continue
        for si in s:
            ts = t[t > si]
            if len(ts) > 0:
                orf_s.append(si)
                orf_t.append(ts[0] + 3)  # exclusive end
    if not orf_s:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    order = np.argsort(orf_s)
    return np.asarray(orf_s, dtype=np.int32)[order], np.asarray(orf_t, dtype=np.int32)[order]


def _orfs_reference_both_strands(seq: str, start_set, stop_set):
    """
    Reference ORFs for forward and reverse strands.
    Reverse strand ORFs are computed on RC(seq) and mapped back to plus coords:
      [rc_s, rc_t)  ->  [n - rc_t, n - rc_s)
    """
    n = len(seq)
    f_s, f_t = _orfs_reference_on_plus(seq, start_set, stop_set)
    rc = _rc(seq)
    rc_s, rc_t = _orfs_reference_on_plus(rc, start_set, stop_set)
    if len(rc_s) == 0:
        r_s = np.zeros(0, dtype=np.int32)
        r_t = np.zeros(0, dtype=np.int32)
    else:
        r_s = (n - rc_t).astype(np.int32)
        r_t = (n - rc_s).astype(np.int32)
        order = np.argsort(r_s)
        r_s, r_t = r_s[order], r_t[order]
    return (f_s, f_t), (r_s, r_t)


# ---------------------------------------------------------------------------
# Model builder helper
# ---------------------------------------------------------------------------


def build_test_model(
    upstream_bp: int = 120,
    orf_head_bp: int = 30,
    embedding_dim: int = 32,
    tower_dim: int = 32,
    classifier_hidden_dim: int = 64,
    dropout: float = 0.0,
    non_coding_kernel: int = 3,
    seed: Optional[int] = 1234,
    eval_mode: bool = True,
    **kwargs,
):
    """Build a small up + start GeneModel for testing (no codon-GC features unless ``n_features`` is given).

    Extra kwargs are forwarded to GeneModel.
    """
    from gene_finder.model import GeneModel

    if seed is not None:
        torch.manual_seed(seed)
    kwargs.setdefault("n_features", 0)
    model = GeneModel(
        embedding_dim=embedding_dim,
        tower_dim=tower_dim,
        classifier_hidden_dim=classifier_hidden_dim,
        dropout=dropout,
        upstream_bp=upstream_bp,
        orf_head_bp=orf_head_bp,
        non_coding_kernel=non_coding_kernel,
        **kwargs,
    )
    if eval_mode:
        model.eval()
    return model


def tiny_up_start_model(seed: Optional[int] = 0):
    """A tiny up + start GeneModel with codon-GC features (eval mode, CPU): the shape the genome / altcode
    benchmark scoring tests run end to end."""
    from gene_finder.model import GeneModel

    if seed is not None:
        torch.manual_seed(seed)
    return GeneModel(
        towers=("up", "start"),
        embedding_dim=16,
        tower_dim=24,
        classifier_hidden_dim=16,
        dropout=0.0,
        n_features=4,
        non_coding_dilations=(1, 2, 4),
        coding_layers=2,
        upstream_bp=90,
        orf_head_bp=60,
        pool_heads=4,
    ).eval()
