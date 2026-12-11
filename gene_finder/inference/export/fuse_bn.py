"""Fuse BatchNorm layers into preceding Conv layers for faster inference."""

from collections import OrderedDict

import torch
import torch.nn as nn

# Supported types
CONV_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
# accept any BatchNorm kind (incl. SyncBatchNorm) by using the base class
BN_BASE = nn.modules.batchnorm._BatchNorm


def _fuse_conv_bn_(conv: nn.modules.conv._ConvNd, bn: BN_BASE):
    """
    In-place fuse a ConvNd + BatchNormNd pair into the conv.
    Uses BN running stats; call model.eval() before fusing.
    """
    # Safety: need running stats to exist
    if not getattr(bn, "track_running_stats", True) or bn.running_mean is None or bn.running_var is None:
        raise ValueError(
            f"Cannot fuse {conv.__class__.__name__} with {bn.__class__.__name__}: "
            "BatchNorm has no running stats (track_running_stats=False)."
        )

    with torch.no_grad():
        W = conv.weight
        device = W.device
        # do the math in float32 for stability when needed
        compute_dtype = torch.float32 if W.dtype in (torch.float16, torch.bfloat16) else W.dtype

        # Conv bias (or zeros if absent)
        if conv.bias is None:
            bias = torch.zeros(conv.out_channels, device=device, dtype=compute_dtype)
        else:
            bias = conv.bias.to(device=device, dtype=compute_dtype)

        # BN buffers
        mu = bn.running_mean.to(device=device, dtype=compute_dtype)
        var = bn.running_var.to(device=device, dtype=compute_dtype)
        eps = bn.eps

        # BN affine params (may not exist if affine=False)
        if getattr(bn, "affine", True) and bn.weight is not None:
            gamma = bn.weight.to(device=device, dtype=compute_dtype)
            beta = bn.bias.to(device=device, dtype=compute_dtype)
        else:
            gamma = torch.ones_like(mu, device=device, dtype=compute_dtype)
            beta = torch.zeros_like(mu, device=device, dtype=compute_dtype)

        denom = torch.sqrt(var + eps)  # per-out-channel
        A = gamma / denom  # scale
        b = beta - gamma * mu / denom  # shift after scaling

        # Broadcast A over conv weights: [out_c, in_c/groups, *kernel]
        A_reshape = A.view(A.shape[0], *([1] * (W.dim() - 1)))

        # Update conv params in the original dtype
        W.mul_(A_reshape.to(W.dtype))
        fused_bias = bias.mul(A).add_(b).to(W.dtype)

        if conv.bias is None:
            conv.bias = nn.Parameter(fused_bias)
        else:
            conv.bias.copy_(fused_bias)

    return conv


def fuse_bn_sequential(seq: nn.Sequential) -> nn.Sequential:
    """
    Fuse (ConvNd -> BatchNormNd) pairs inside a Sequential, dropping the BN layers.
    Works for 1D/2D/3D. Modifies convs in-place and returns a new Sequential
    that preserves child names.
    """
    if not isinstance(seq, nn.Sequential):
        return seq

    items = []
    for name, m in seq._modules.items():
        if isinstance(m, BN_BASE) and items:
            prev_name, prev = items[-1]
            pair_ok = isinstance(prev, CONV_TYPES)
            # features must match
            channels_match = getattr(prev, "out_channels", None) == getattr(m, "num_features", None)
            has_stats = (
                getattr(m, "track_running_stats", True) and (m.running_mean is not None) and (m.running_var is not None)
            )

            if pair_ok and channels_match and has_stats:
                _fuse_conv_bn_(prev, m)  # fused into 'prev' in-place
                continue  # drop BN by not appending it
        # default: keep the module
        items.append((name, m))

    return nn.Sequential(OrderedDict(items))


def fuse_bn_recursively(model: nn.Module) -> nn.Module:
    """
    Recursively fuse Conv+BN pairs that appear as adjacent elements
    inside nn.Sequential containers across the module tree.
    """
    for child_name, child in model.named_children():
        if isinstance(child, nn.Sequential):
            fused = fuse_bn_sequential(child)
            setattr(model, child_name, fused)
            # recurse into the (possibly) fused child
            fuse_bn_recursively(fused)
        else:
            # recurse normally
            fuse_bn_recursively(child)
    return model
