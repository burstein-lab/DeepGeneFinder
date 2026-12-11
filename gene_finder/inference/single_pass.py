"""Single-pass inference helpers: encode a contig's non-coding tower(s) once, then slice
per ORF (the amortized scoring path for halo / single-pass models).

Used by ``inference/pipeline.py::_score_single_pass``. The architecture (``LocalNonCodingEncoder``,
``required_halo``) lives in ``gene_finder.model``; the C++/TRT export wrappers live in
``gene_finder.inference.export.export_single_pass``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import numpy as np
import torch

if TYPE_CHECKING:  # avoid importing model at module load; helpers are duck-typed on GeneModel
    from gene_finder.model import GeneModel


def extract_halo_window(tokens: np.ndarray, lo: int, hi: int, halo: int) -> np.ndarray:
    """tokens[lo-halo : hi+halo], zero-padded off the contig ends. Length (hi-lo)+2*halo."""
    out = np.zeros(hi - lo + 2 * halo, dtype=np.uint8)
    src_lo, src_hi = max(0, lo - halo), min(len(tokens), hi + halo)
    dst = src_lo - (lo - halo)
    out[dst : dst + (src_hi - src_lo)] = tokens[src_lo:src_hi]
    return out


@torch.no_grad()
def encode_range(
    model: "GeneModel", encoder, contig_tokens: torch.Tensor, lo: int, hi: int, tile: int = 8192
) -> torch.Tensor:
    """Run one non-coding tower over ``contig_tokens[lo:hi]`` via halo-tiling -> (hi-lo, C).

    Interior tiles read a real halo of ``model.halo`` tokens on each side, so every returned
    position is halo-exact - identical to the corresponding slice of a whole-contig encode; the
    contig's own ends are zero-padded by the convolution. Peak memory is ``O((hi-lo) * C)`` rather
    than ``O(L * C)`` - this is what makes budget-bounded segmented single-pass possible. Mirrors
    the C++ ``single_pass.cpp::encode_range``.
    """
    H, L, emb = model.halo, int(contig_tokens.shape[0]), model.sequence_embedding
    lo, hi = max(0, lo), min(L, hi)
    outs = []
    for s in range(lo, hi, tile):
        e = min(s + tile, hi)
        ls, le = max(0, s - H), min(L, e + H)
        feat = encoder(emb(contig_tokens[ls:le].unsqueeze(0)))[0]
        outs.append(feat[s - ls : s - ls + (e - s)])
    return torch.cat(outs, dim=0)


@torch.no_grad()
def encode_contig_noncoding(model: "GeneModel", encoder, contig_tokens: torch.Tensor, tile: int = 8192) -> torch.Tensor:
    """Run one non-coding tower over a full contig via halo-tiling -> (L, C).

    Thin wrapper over :func:`encode_range` for the full ``[0, L)`` range; the C++-parity
    reference and single-segment building block used with :func:`score_orfs_single_pass`.
    """
    return encode_range(model, encoder, contig_tokens, 0, int(contig_tokens.shape[0]), tile=tile)


def _slice_pad(feat: torch.Tensor, lo: int, hi: int, C: int, dev) -> Tuple[torch.Tensor, torch.Tensor]:
    L = feat.shape[0]
    n = hi - lo
    out = torch.zeros(n, C, device=dev, dtype=feat.dtype)
    mask = torch.zeros(n, dtype=torch.bool, device=dev)
    s, e = max(0, lo), min(L, hi)
    if e > s:
        out[s - lo : s - lo + (e - s)] = feat[s:e]
        mask[s - lo : s - lo + (e - s)] = True
    return out, mask


def _tok_slice_pad(tokens: torch.Tensor, lo: int, hi: int, n: int, dev) -> torch.Tensor:
    L = tokens.shape[0]
    out = torch.zeros(n, dtype=tokens.dtype, device=dev)
    s, e = max(0, lo), min(L, hi)
    if e > s:
        out[s - lo : s - lo + (e - s)] = tokens[s:e]
    return out


def _gather_rows_pad(feat: torch.Tensor, lo: torch.Tensor, width: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batched :func:`_slice_pad`: ``feat[lo_i : lo_i + width]`` for every ``lo_i`` (``(n,)`` int64), zero rows and a
    False mask off ``feat``'s ends -> ``(n, width, C)``, ``(n, width)``. One gather instead of a loop of copies;
    the values are exact copies (or exact zeros), so the result equals the stacked per-ORF slices bit for bit."""
    L = feat.shape[0]
    idx = lo.unsqueeze(1) + torch.arange(width, device=lo.device, dtype=lo.dtype)
    mask = (idx >= 0) & (idx < L)
    if L == 0:
        return feat.new_zeros(lo.shape[0], width, feat.shape[1]), mask
    rows = feat[idx.clamp(0, L - 1)]
    return torch.where(mask.unsqueeze(-1), rows, torch.zeros((), dtype=feat.dtype, device=feat.device)), mask


def _gather_tokens_pad(tokens: torch.Tensor, lo: torch.Tensor, width: int) -> torch.Tensor:
    """Batched :func:`_tok_slice_pad`: ``tokens[lo_i : lo_i + width]``, 0 (the pad token) off the ends -> ``(n, width)``."""
    L = tokens.shape[0]
    idx = lo.unsqueeze(1) + torch.arange(width, device=lo.device, dtype=lo.dtype)
    valid = (idx >= 0) & (idx < L)
    if L == 0:
        return tokens.new_zeros(lo.shape[0], width)
    return torch.where(valid, tokens[idx.clamp(0, L - 1)], torch.zeros((), dtype=tokens.dtype, device=tokens.device))


@torch.no_grad()
def score_orfs_single_pass(model, feat_up_contig, contig_tokens, orfs, fv=None, feat_offset=0):
    """Score ORFs by slicing a precomputed contig upstream map + per-ORF start towers.

    Mirrors the model's own ``forward``/``_pool_towers`` over ``model.towers``:
      - the upstream (non-coding) window is *sliced* from the precomputed contig map
        ``feat_up_contig`` - this is what single-pass amortizes;
      - the start (coding) window is frame-locked and computed per ORF here.

    ``feat_offset`` is the absolute contig position of the map's first row (``map_lo`` for a
    segment from :func:`score_orfs_single_pass_streamed`; ``0`` for a whole-contig map). Upstream
    slices are taken with segment-local indices ``coord - feat_offset``; the start tower always indexes
    ``contig_tokens`` with absolute coordinates.
    """
    up, head = model.upstream_bp, model.orf_head_bp
    dev = contig_tokens.device
    use_up, use_start = "up" in model.towers, "start" in model.towers
    # Every window in one gather per tower instead of a per-ORF loop of small copies (and GPU launches);
    # bit-identical to stacking _slice_pad / _tok_slice_pad per ORF.
    se = torch.as_tensor([(int(a), int(b)) for a, b in orfs], dtype=torch.int64).reshape(-1, 2).to(dev)
    starts = se[:, 0]
    fu = m_up = fs = m_start = None
    if use_up:
        fu, m_up = _gather_rows_pad(feat_up_contig, starts - up - feat_offset, up)
    if use_start:
        x_start = _gather_tokens_pad(contig_tokens, starts, head)
        fs = model.encoder_start(model.sequence_embedding(x_start))
        m_start = model._adapt_mask(x_start != 0, fs.shape[1])
    return model._pool_towers(fu, fs, m_up, m_start, fv)


@torch.no_grad()
def score_orfs_single_pass_streamed(
    model, contig_tokens, orfs, fv=None, map_budget_bytes: int = 1 << 30, sub_batch: int = 2048
):
    """Memory-bounded single-pass scoring: never materializes the whole-contig map.

    Mirrors the C++ ``single_pass.cpp::score_contig``. ORFs are sorted by start and grouped into
    start-sorted segments whose positional footprint ``max_stop - (min_start-up)`` fits a
    per-segment budget; each segment encodes only its sub-range of the upstream map via
    :func:`encode_range` (peak memory ``O(segment * C)``, freed before the next segment). Scores are
    bit-identical to a whole-contig :func:`score_orfs_single_pass` (every position is still
    halo-exact); throughput is preserved because each position is encoded ~once plus a small
    ``up+2*halo`` re-encode at segment boundaries (<2% at the 1 GiB default budget).

    Returns a ``(n, n_classes)`` logits tensor in the **input** order of ``orfs`` - the same
    per-ORF logits that a whole-contig :func:`score_orfs_single_pass` would produce.
    """
    orfs = list(orfs)
    n = len(orfs)
    if n == 0:
        return torch.zeros(0, 2, device=contig_tokens.device, dtype=torch.float32)
    out = None  # allocated (n, n_classes) from the first segment's output
    L = int(contig_tokens.shape[0])
    up = model.upstream_bp
    C = model.tower_dim
    use_up = "up" in model.towers
    # Positions per segment (the ``2 * C * 4`` bytes per position mirror the C++ default budget).
    max_pos = max(up + 1, map_budget_bytes // (2 * C * 4))

    starts = [int(s) for s, _ in orfs]
    stops = [int(e) for _, e in orfs]
    order = sorted(range(n), key=lambda i: starts[i])

    si = 0
    while si < n:
        # Grow a start-sorted segment until its footprint would exceed the budget.
        min_start, max_stop = starts[order[si]], stops[order[si]]
        sj = si + 1
        while sj < n:
            ns = min(min_start, starts[order[sj]])
            ne = max(max_stop, stops[order[sj]])
            if ne - (ns - up) > max_pos:
                break
            min_start, max_stop = ns, ne
            sj += 1
        map_lo, map_hi = max(0, min_start - up), min(L, max_stop)
        fu_seg = encode_range(model, model.encoder_up, contig_tokens, map_lo, map_hi) if use_up else None

        for base in range(si, sj, sub_batch):
            idx = order[base : min(base + sub_batch, sj)]
            seg_orfs = [orfs[i] for i in idx]
            fv_seg = fv[idx] if fv is not None else None
            logits = score_orfs_single_pass(model, fu_seg, contig_tokens, seg_orfs, fv_seg, feat_offset=map_lo)
            if out is None:
                out = torch.zeros(n, logits.shape[1], device=contig_tokens.device, dtype=logits.dtype)
            out[torch.as_tensor(idx, device=out.device)] = logits.to(out.dtype)

        del fu_seg
        si = sj
    return out
