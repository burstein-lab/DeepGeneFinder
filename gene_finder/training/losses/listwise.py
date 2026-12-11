"""Listwise ranking loss for start-codon discrimination.

Competing start codons share a biological stop coordinate (their stop group in the
candidate cache). A per-sample BCE loss gives no gradient that forces
``P(gene | real start) > P(gene | alternative start in same group)`` - both are
equally "gene-like". This loss closes that gap: for every stop group co-batched
with a positive, apply cross-entropy over the intra-group softmax of the
class-1 log-odds. The positive is the listwise target.
"""

__all__ = ["compute_stop_group_listwise_loss"]

from typing import Dict, Union

import numpy as np
import torch


def compute_stop_group_listwise_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    stop_group_ids: Union[np.ndarray, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Listwise cross-entropy over stop groups present in the batch.

    Args:
        logits: ``[B, 2]`` raw classifier output (class 0, class 1).
        labels: ``[B]`` integer labels (0 or 1).
        stop_group_ids: Length-B integer stop-group ids (NumPy integer array or tensor; negative = ungrouped).
            A group contributes when it has at least two members and at least one positive.

    Returns:
        dict with:
            - ``loss``: scalar mean listwise loss (zero tensor if no groups).
            - ``num_groups``: number of qualifying groups.
            - ``top1_correct``: number of groups where a positive has the
              highest intra-group log-odds (diagnostic; ties resolve to the
              group's first maximal member, like ``torch.argmax``).

    Vectorized over groups (segment max / log-sum-exp via ``scatter_reduce`` + ``index_add``, one host sync
    for the diagnostics); equal to a per-group ``log_softmax`` up to float summation order.
    """
    device = logits.device
    # Keep the listwise loss in fp32 - under bf16 autocast the small log-prob
    # gaps quantize badly if downcast; the backward path handles dtype.
    zero = torch.zeros((), device=device, dtype=torch.float32)

    if logits.ndim != 2 or logits.size(1) < 2:
        return {"loss": zero, "num_groups": 0, "top1_correct": 0}

    if isinstance(stop_group_ids, torch.Tensor):
        gid = stop_group_ids.to(device=device, dtype=torch.long)
    else:
        gid = torch.from_numpy(np.asarray(stop_group_ids).astype(np.int64, copy=False)).to(device)

    sel = torch.nonzero(gid >= 0, as_tuple=True)[0]
    if sel.numel() == 0:
        return {"loss": zero, "num_groups": 0, "top1_correct": 0}
    _, g = torch.unique(gid.index_select(0, sel), return_inverse=True)  # dense group index per grouped row
    G = int(g.max().item()) + 1
    pos = (labels.index_select(0, sel) == 1).to(torch.float32)
    size = torch.bincount(g, minlength=G)
    npos = torch.zeros(G, device=device, dtype=torch.float32).index_add_(0, g, pos)
    qualifies = (size >= 2) & (npos > 0)
    num_groups = int(qualifies.sum().item())
    if num_groups == 0:
        return {"loss": zero, "num_groups": 0, "top1_correct": 0}

    # Log-odds of class 1 - the model's gene-likelihood score per sample.
    s = (logits[:, 1] - logits[:, 0]).float().index_select(0, sel)
    # Segment log-sum-exp: subtract the (detached) group max for stability; the gradient is unchanged.
    gmax = torch.full((G,), float("-inf"), device=device).scatter_reduce(0, g, s.detach(), "amax")
    sumexp = torch.zeros(G, device=device, dtype=s.dtype).index_add(0, g, torch.exp(s - gmax[g]))
    log_prob = s - (gmax + torch.log(sumexp))[g]
    # Mean CE over each group's positives (several positives share the group weight), then over groups.
    group_ce = -torch.zeros(G, device=device, dtype=s.dtype).index_add(0, g, log_prob * pos) / npos.clamp_min(1)
    loss = group_ce[qualifies].mean()

    # Top-1 diagnostic: the group's first maximal member (torch.argmax order) is a positive.
    rows = torch.arange(len(g), device=device)
    big = torch.full((G,), len(g), device=device, dtype=torch.long)
    first_max = big.scatter_reduce(0, g, torch.where(s.detach() == gmax[g], rows, len(g)), "amin")
    top1 = (pos[first_max.clamp_max(len(g) - 1)] > 0) & qualifies
    return {"loss": loss, "num_groups": num_groups, "top1_correct": int(top1.sum().item())}
