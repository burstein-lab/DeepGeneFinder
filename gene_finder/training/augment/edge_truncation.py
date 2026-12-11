"""Contig-edge truncation augmentation for single-pass up+start GeneModel training.

Why
---
The upstream tower reads ``upstream_bp`` (90) bp before each candidate start codon. Training candidates come
from whole genomes, so that window always exists; on a short (metagenomic) contig many candidates sit near the
5' edge and inference zero-pads the part of the window that runs off the contig. Unseen in training, those
windows get uncalibrated scores (false complete calls near contig edges). This augmentation shows the network
such windows, *exactly* as inference computes them.

Geometry of a single-pass cache row (``x_up``, length ``up + 2*halo``, e.g. 90 + 128 = 218)::

    window index j  <->  strand-local contig position  start - up - halo + j
    pooled (valid) region j in [halo, halo+up)  <->  [start-up, start)

A contig 5' edge (in reading orientation) ``d`` bp upstream of the start codon means positions ``< start-d``
do not exist, i.e. window indices ``j < cut = halo + up - d`` are outside the contig. With probability ``p`` a
row gets ``d ~ U[0, up+halo)`` (covers the window plus the halo the encoder reads); otherwise ``cut = 0``.

What inference does at that edge (``gene_finder.inference.single_pass``):

* ``encode_range`` runs the encoder over a contig that simply begins there, so every conv layer's ``padding=``
  zero-pads it - the input of EVERY layer is 0 at positions < 0, not only the embedding;
* ``_slice_pad`` zero-fills feature rows for positions < 0 and masks them out of the attention pool.

The exact training equivalent (below): tokens ``j < cut`` -> PAD (zero embedding, ``padding_idx=0``); each
encoder block's input zeroed at ``j < cut`` (the per-layer conv zero padding); pool mask ANDed with ``j >= cut``.
Setting the tokens to PAD alone is NOT exact: layer-1 outputs at PAD positions are nonzero (residual +
act(conv over the neighbouring real bases)) and would leak into deeper layers.

Rows that already begin with PAD (token 0 occurs only off the contig: ``N`` / IUPAC codes are token 1) come from
candidates near a REAL contig 5' edge in the cache; every row gets ``cut = max(cut, leading-PAD count)``, so those
rows take the exact path too instead of the PAD-only one.

Exactness preconditions (checked by :func:`check_supported`): a single-pass model with towers ``("up",
"start")`` whose upstream encoder is position-local. Out-of-contig positions never reach an in-contig output: each
block's input is re-zeroed there and the pool masks them, so per-position layers -- conv bias, activation,
LayerNorm (``encoder_norm="layernorm"``) -- are exact even though they turn a zeroed input into a nonzero output.
Only a layer that mixes statistics ACROSS positions breaks it: GroupNorm, or BatchNorm in train mode (its batch
statistics would include the cut positions; this augmentation only runs in train mode), so
``encoder_norm="batchnorm"`` is refused.

The start window is never cut: inference keeps only ORFs whose start and stop lie inside the contig with length
>= ``orf_head_bp``, so ``tokens[start:start+head]`` always exists.

Labels are unchanged, and the augmentation acts in train mode only: the model's parameters, state_dict and
config are untouched, so a checkpoint trained with it is identical in form to one trained without, and
inference is unchanged. ``tests/training/test_edge_truncation.py`` proves a cut row equals
``score_orfs_single_pass_streamed`` on a contig that really begins at the cut.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

__all__ = [
    "EXACT_ENCODER_NORMS",
    "SUPPORTED_TOWERS",
    "EdgeTruncation",
    "check_supported",
    "edge_cut",
    "encode_up_truncated",
    "forward_edge",
    "leading_pad",
]

SUPPORTED_TOWERS = ("up", "start")
EXACT_ENCODER_NORMS = ("none", "layernorm")  # per-position; "batchnorm" uses batch statistics in train mode


def check_supported(model) -> None:
    """Raise ``ValueError`` unless edge truncation is exact for ``model`` (see the module docstring)."""
    problems = []
    if tuple(getattr(model, "towers", ())) != SUPPORTED_TOWERS:
        problems.append(f"towers={tuple(getattr(model, 'towers', ()))} (only {SUPPORTED_TOWERS} is supported)")
    if getattr(model, "encoder_norm", None) not in EXACT_ENCODER_NORMS:
        problems.append(f"encoder_norm={getattr(model, 'encoder_norm', None)!r} (must be one of {EXACT_ENCODER_NORMS})")
    enc = model.encoders["up"] if "up" in getattr(model, "encoders", {}) else None
    if enc is not None:
        for name, mod in enc.named_modules():
            # cross-position statistics: GroupNorm always, BatchNorm in train mode (= whenever the augmentation runs)
            if isinstance(mod, (nn.GroupNorm, nn.modules.batchnorm._BatchNorm)):
                problems.append(f"upstream encoder layer {name!r} ({type(mod).__name__}) mixes positions")
    if problems:
        raise ValueError(
            "edge-truncation augmentation is only exact for an up+start GeneModel whose upstream encoder "
            "is position-local (no GroupNorm / BatchNorm): " + "; ".join(problems)
        )


def edge_cut(B: int, up: int, halo: int, p: float, device, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Per-row cut index into the halo window (0 = row not truncated); ``d ~ U[0, up+halo)`` w.p. ``p``."""
    sel = torch.rand(B, device=device, generator=generator) < p
    d = torch.randint(0, up + halo, (B,), device=device, generator=generator)
    cut = (halo + up - d).clamp_min(0)
    return torch.where(sel, cut, torch.zeros_like(cut))


def leading_pad(x_up: torch.Tensor) -> torch.Tensor:
    """Per-row count of leading PAD (token 0) positions -- the part of the window before a real contig 5' edge."""
    return ((x_up != 0).cumsum(1) == 0).sum(1)


def encode_up_truncated(model, x_up: torch.Tensor, cut: torch.Tensor):
    """Upstream tower over halo windows truncated at ``cut`` -> ``(feat (B, up, C), pool mask (B, up))``."""
    H, up = model.halo, model.upstream_bp
    Lw = x_up.shape[1]
    keep = torch.arange(Lw, device=x_up.device)[None, :] >= cut[:, None]  # (B, Lw): inside the contig
    x = torch.where(keep, x_up, torch.zeros_like(x_up))  # PAD before the edge
    h = model.embed(x).transpose(1, 2)  # (B, E, Lw)
    km = keep[:, None, :].to(h.dtype)
    for block in model.encoders["up"].net:
        h = block(h * km)  # zero every layer's input beyond the edge == conv zero padding at a contig start
    feat = h.transpose(1, 2)[:, H : H + up]
    mask = (x[:, H : H + up] != 0) & keep[:, H : H + up]
    return feat, mask


def forward_edge(model, x_up: torch.Tensor, x_start: torch.Tensor, fv: Optional[torch.Tensor], cut: torch.Tensor):
    """``model.forward`` for an up+start single-pass model with the upstream windows truncated at ``cut``.
    ``cut == 0`` rows equal the plain forward."""
    feat, mask = encode_up_truncated(model, x_up, cut)
    pooled = {
        "up": model.pools["up"](model.pos["up"](feat), mask=mask),
        "start": model._pool_tower("start", x_start),
    }
    return model._head(pooled, fv)


class EdgeTruncation:
    """Training forward with edge truncation: ``aug(x_up=..., x_start=..., fv=...)`` -> logits.

    In train mode with ``p > 0`` a random fraction ``p`` of rows is truncated (:func:`edge_cut` +
    :func:`forward_edge`), and every row's cut is raised to its leading-PAD count (:func:`leading_pad`: rows
    from candidates near a real contig 5' edge); in eval mode (or ``p <= 0``) it is exactly ``model(...)``. The model
    itself is not modified. ``seed=None`` draws from torch's global RNG (seeded by ``--seed`` when given); an
    integer seed uses a dedicated generator, independent of the dropout / init RNG.
    """

    def __init__(self, model, p: float, seed: Optional[int] = None):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"edge-truncation p must be in [0, 1], got {p}")
        if p > 0:
            check_supported(model)
        self.model = model
        self.p = float(p)
        self.seed = seed
        self._gen: Optional[torch.Generator] = None

    def _generator(self, device) -> Optional[torch.Generator]:
        if self.seed is None:
            return None
        if self._gen is None:  # created once, on the device of the first training batch
            self._gen = torch.Generator(device=device)
            self._gen.manual_seed(int(self.seed))
        return self._gen

    def __call__(self, x_up=None, x_start=None, fv=None):
        m = self.model
        if not m.training or self.p <= 0 or x_up is None:
            return m(x_up=x_up, x_start=x_start, fv=fv)
        cut = edge_cut(x_up.shape[0], m.upstream_bp, m.halo, self.p, x_up.device, self._generator(x_up.device))
        cut = torch.maximum(cut, leading_pad(x_up))  # a real contig edge in the cache row: exact path, not PAD-only
        return forward_edge(m, x_up, x_start, fv, cut)

    def describe(self) -> str:
        m = self.model
        return f"p={self.p} d~U[0,{m.upstream_bp + m.halo}) halo={m.halo} seed={self.seed}"
