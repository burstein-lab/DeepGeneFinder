"""
GeneModel for DeepGeneFinder: a single-pass CNN-MLP over an upstream (non-coding) window and a start
(coding) window of each candidate ORF. Every shipped model is a parameterization of this one class.

Use get_model_class(name) to retrieve model classes by name.
"""

__all__ = [
    "get_model_class",
    "register_model",
    "filter_model_kwargs",
    "MODEL_REGISTRY",
    "GeneModel",
    "SEBlock",
    "VOCAB_SIZE",
]

import logging
import math
import os
from typing import Optional

import bioenc
import torch
import torch.nn as nn
import torch.nn.functional as F

from gene_finder.utils.model_utils import (
    MODEL_REGISTRY,
    extract_state_dict,
    filter_model_kwargs,
    get_model_class,
    register_model,
)

VOCAB_SIZE = bioenc.vocab_size(k=1)
logger = logging.getLogger(__name__)


def _coding_output_len(input_len: int, stride: int = 3) -> int:
    """Compute output length after the frame-locking (stride) layer."""
    return (input_len + stride - 1) // stride


# Narrow-output projection layers (attention scorer, final classifier) are re-initialised
# with this small std so attention starts near-uniform and the classifier near the prior.
POOL_INIT_STD = 0.01


def adapt_mask(mask: torch.Tensor, target_len: int) -> torch.Tensor:
    """Downsample a (B, L) validity mask to a CNN output length.

    Stride-1 towers keep their length (mask passes through). Stride-3 coding towers
    frame-lock output i to input window [s*i, s*i+s) (left-aligned), so a frame is valid
    iff its anchor input position is valid -> exact subsample ``mask[:, ::s]``. Upsampling /
    ragged ratios (not produced by current geometry) fall back to nearest-neighbor resize.
    Shared across GeneModel's tower blocks.
    """
    L = int(mask.shape[1])
    target_len = int(target_len)
    if L == target_len:
        return mask
    if L > target_len:
        stride = max(1, round(L / target_len))
        sub = mask[:, ::stride]
        if sub.shape[1] >= target_len:
            return sub[:, :target_len]
    mask_float = mask.float().unsqueeze(1)
    return F.interpolate(mask_float, size=target_len, mode="nearest").squeeze(1).bool()


def _make_activation(name: str) -> "nn.Module":
    """Activation factory. ReLU fuses into the preceding conv/matmul epilogue in TRT; SiLU (`x*sigma(x)`) is
    emitted as a separate pointwise kernel (extra memory pass), so ReLU is cheaper on the towers. Activations carry
    no parameters, so switching does not change state_dict keys - the trained-with activation is recorded in the
    checkpoint config instead."""
    if name == "relu":
        return nn.ReLU(inplace=True)
    if name == "silu":
        return nn.SiLU(inplace=True)
    raise ValueError(f"activation must be silu|relu, got {name!r}")


def build_classifier_mlp(input_dim: int, hidden_dim: int, dropout: float, activation: str = "silu") -> "nn.Sequential":
    """The shared 3-linear classifier head (LayerNorm -> hidden -> hidden//2 -> 2 logits).

    The single definition for all tower models. The activation is in-place; this does not affect
    state_dict keys.
    """
    return nn.Sequential(
        nn.LayerNorm(input_dim),
        nn.Linear(input_dim, hidden_dim),
        _make_activation(activation),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        _make_activation(activation),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim // 2, 2),
    )


def _choose_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(channels, max_groups), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block for channel attention.

    Learns per-channel scaling factors from global context, allowing the network
    to emphasize discriminative channels and suppress noisy ones.
    """

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        reduced = max(2, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


# =============================================================================
# GeneModel tower components
# =============================================================================


class BoundaryPositionalEncoding(nn.Module):
    """
    Learnable positional encoding relative to ORF boundaries.

    This encodes the distance of each position from the ORF start,
    allowing the model to distinguish motifs based on their location
    (e.g., -35 box far from start vs RBS close to start).

    ``right_aligned=True`` (the upstream tower) anchors the encoding to the right edge of the buffer, i.e. to
    the start codon; it only differs from left alignment when ``L < max_len``.
    """

    def __init__(self, max_len: int, dim: int, right_aligned: bool = False):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, dim))
        self.right_aligned = right_aligned
        nn.init.normal_(self.pos_embed, mean=0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features (B, L, C)
        Returns:
            Features with positional encoding added (B, L, C)
        """
        L = x.shape[1]
        max_len = self.pos_embed.shape[1]
        if L > max_len:
            raise ValueError(
                f"Input sequence length ({L}) exceeds positional encoding max_len ({max_len}). "
                f"Increase context length parameters or check model configuration."
            )
        if self.right_aligned:
            return x + self.pos_embed[:, max_len - L :, :]
        return x + self.pos_embed[:, :L, :]


class AttentionPooling(nn.Module):
    """
    Multi-head attention pooling that learns which positions are important.

    Each head can attend to a different motif pattern (e.g., one head for RBS,
    another for -35 box in upstream). Head outputs are projected back to the
    original dimension so the pooling is a drop-in replacement.

    Handles padding via masking to prevent attention dilution.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        if num_heads == 1:
            self.attention = nn.Linear(dim, 1)
        else:
            self.attention = nn.Linear(dim, num_heads)
            self.head_proj = nn.Linear(dim * num_heads, dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input features (B, L, C)
            mask: Boolean mask (B, L) where True = valid position, False = padding
                  If None, assumes all positions are valid
        Returns:
            Pooled features (B, C)
        """
        attn_logits = self.attention(x)  # (B, L, 1) or (B, L, H)

        # Apply mask: set padding positions to -inf before softmax
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)  # (B, L, 1)
            attn_logits = attn_logits.masked_fill(~mask_expanded, float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=1)  # (B, L, H)

        # Handle edge case: if all positions are masked, softmax produces NaN.
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

        if self.num_heads == 1:
            pooled = (x * attn_weights).sum(dim=1)  # (B, C)
        else:
            # Per-head weighted sum: out[b,h,c] = sum_l x[b,l,c] * attn[b,l,h].
            # flatten(1) gives the head-major (B, H*C) layout, then project back to (B, C).
            pooled = torch.einsum("blc,blh->bhc", x, attn_weights).flatten(1)  # (B, H * C)
            pooled = self.head_proj(pooled)  # (B, C)

        return pooled


class ResidualConvBlock(nn.Module):
    """1D conv block of the coding (start) tower: left-aligned (frame-locking) padding, optional GroupNorm,
    activation, dropout, optional squeeze-and-excitation and an optional residual connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int = 1,
        dropout: float = 0.1,
        num_groups: int = 8,
        use_residual: bool = True,
        use_se: bool = False,
        se_reduction: int = 4,
        norm: str = "groupnorm",
        activation: str = "silu",
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.use_residual = use_residual
        self.norm_type = norm

        # Padding=0 in the layer; applied in forward (left alignment keeps the reading frame)
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, padding=0, bias=False
        )

        groups = _choose_groups(out_channels, num_groups)
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels) if norm == "groupnorm" else None
        self.activation = _make_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.se = SEBlock(out_channels, reduction=se_reduction) if use_se else nn.Identity()

        self.projection = None
        if use_residual and (in_channels != out_channels or stride != 1):
            self.projection = nn.Conv1d(in_channels, out_channels, 1, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L_in = x.shape[-1]
        L_out = (L_in + self.stride - 1) // self.stride
        k_eff = self.kernel_size + (self.kernel_size - 1) * (self.dilation - 1)
        pad_right = max(0, (L_out - 1) * self.stride + k_eff - L_in)

        # Explicit float fill avoids TRT pad type mismatches during ONNX export.
        x_padded = F.pad(x, (0, pad_right), value=0.0)

        conv_out = self.conv(x_padded)
        normed = conv_out if self.norm is None else self.norm(conv_out)
        out = self.se(self.dropout(self.activation(normed)))

        if self.use_residual:
            identity = x
            if self.projection is not None:
                identity = self.projection(identity)
            if identity.shape[-1] != out.shape[-1]:
                # Residual length mismatch from the stride: crop from the right, keeping the reading frame
                # (the start of the window is the codon boundary).
                target_len = min(identity.shape[-1], out.shape[-1])
                identity = identity[..., :target_len]
                out = out[..., :target_len]
            out = out + identity

        return out


class _LocalConvBlock(nn.Module):
    """Dilated residual conv with optional per-position normalization.

    ``norm`` selects the normalizer after the conv: ``layernorm`` (per-position), ``batchnorm`` (per-channel;
    folds into the conv at inference), or ``none`` (default). Dropping the norm removes the input-dependent
    normalize and its NCL<->NLC transposes (a faster encoder).
    """

    def __init__(
        self, in_ch, out_ch, kernel_size, dilation, dropout, use_residual=True, norm="none", activation="silu"
    ):
        super().__init__()
        self.kernel_size, self.dilation, self.use_residual = kernel_size, dilation, use_residual
        self.norm_type = norm
        # Symmetric "same"-length zero padding folded into the conv (cudnn applies it implicitly,
        # avoiding a standalone Pad kernel). Equivalent to an explicit F.pad; halo tiling keeps the
        # kept region clear of tile-edge padding, so single-pass output is unchanged.
        k_eff = kernel_size + (kernel_size - 1) * (dilation - 1)
        pad = (k_eff - 1) // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=pad, bias=False)
        if norm == "layernorm":
            self.norm = nn.LayerNorm(out_ch)
        elif norm == "batchnorm":
            self.norm = nn.BatchNorm1d(out_ch)
        elif norm == "none":
            self.norm = None
        else:
            raise ValueError(f"norm must be layernorm|batchnorm|none, got {norm!r}")
        self.act = _make_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(in_ch, out_ch, 1, bias=False) if (use_residual and in_ch != out_ch) else None

    def forward(self, x):  # (B, C, L)
        out = self.conv(x)
        if self.norm_type == "layernorm":
            out = self.norm(out.transpose(1, 2)).transpose(1, 2)
        elif self.norm_type == "batchnorm":
            out = self.norm(out)
        out = self.dropout(self.act(out))
        if self.use_residual:
            out = out + (x if self.projection is None else self.projection(x))
        return out


# Position-local non-coding tower (length-invariant): encoded once per contig and sliced per ORF.
class LocalNonCodingEncoder(nn.Module):
    """Stack of dilated position-local residual conv blocks. (B, L, C) -> (B, L, C)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        dropout,
        kernel_size=7,
        dilations=(1, 4, 16),
        norm="none",
        activation="relu",
    ):
        super().__init__()
        if not dilations:
            raise ValueError("dilations must be non-empty")
        self.net = nn.Sequential(
            *[
                _LocalConvBlock(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size,
                    d,
                    dropout,
                    norm=norm,
                    activation=activation,
                )
                for i, d in enumerate(dilations)
            ]
        )

    def forward(self, x):  # (B, L, C)
        return self.net(x.transpose(1, 2)).transpose(1, 2)


def noncoding_receptive_field(kernel_size: int, dilations) -> int:
    return 1 + sum((kernel_size - 1) * d for d in dilations)


def required_halo(kernel_size: int, dilations, align: int = 8) -> int:
    """Minimum halo (>= ceil(RF/2)) so valid-region features are edge-padding-free, aligned."""
    rf = noncoding_receptive_field(kernel_size, dilations)
    h = (rf + 1) // 2
    return ((h + align - 1) // align) * align


class CodingRegionEncoder(nn.Module):
    """Frame-locking encoder of the start tower: (B, L, C_in) -> (B, ceil(L / 3), C_out)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
        num_layers: int = 1,
        num_groups: int = 8,
        use_se: bool = False,
        se_reduction: int = 4,
        norm: str = "none",
        activation: str = "relu",
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}")
        kw = dict(
            dropout=dropout,
            num_groups=num_groups,
            use_se=use_se,
            se_reduction=se_reduction,
            norm=norm,
            activation=activation,
        )
        # Layer 1 locks the frame (stride 3, no residual); layers 2+ add context (stride 1, residual).
        # Parameters stay ``net.N.*`` (the checkpoint / exporter layout).
        self.net = nn.Sequential(
            ResidualConvBlock(in_channels, out_channels, 3, 3, 1, use_residual=False, **kw),
            *(
                ResidualConvBlock(out_channels, out_channels, 3, 1, 1, use_residual=True, **kw)
                for _ in range(num_layers - 1)
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # (B, C, L)
        for block in self.net:
            x = block(x)
        return x.permute(0, 2, 1)  # (B, L, C)


def _extract_model_params(ckpt: dict) -> dict:
    """The model hyperparameters a checkpoint records (``config.model.params``)."""
    try:
        return dict(ckpt["config"]["model"]["params"])
    except (KeyError, TypeError) as e:
        raise ValueError("checkpoint has no config.model.params (the model hyperparameters)") from e


TOWER_ORDER = ("up", "start")


@register_model
class GeneModel(nn.Module):
    """Single-pass CNN-MLP gene-prediction model over two boundary towers:

    - ``up``: the upstream non-coding window (``upstream_bp`` bases before the start codon), a position-local
      dilated CNN (:class:`LocalNonCodingEncoder`) that single-pass inference runs once per contig with a
      ``halo`` and slices per ORF;
    - ``start``: the first ``orf_head_bp`` bases of the ORF, a frame-locking coding CNN
      (:class:`CodingRegionEncoder`).

    Each tower is attention-pooled; the pooled vectors (plus the projected codon-GC / log-length features when
    ``n_features > 0``) are concatenated into the classifier MLP. ``towers`` may select one of the two.

    The defaults are the shipped architecture (cl1). A checkpoint's ``config.model.params`` is what counts when
    loading (``checkpoint_loader.load_model`` builds the model from it); it records ``head_type="concat"`` and
    ``single_pass=True``, the only values accepted.
    """

    def __init__(
        self,
        towers=TOWER_ORDER,
        embedding_dim: int = 64,
        tower_dim: int = 128,
        classifier_hidden_dim: int = 96,
        dropout: float = 0.15,
        n_features: int = 4,
        head_type: str = "concat",
        single_pass: bool = True,
        non_coding_dilations=(1, 4, 16),
        coding_layers: int = 1,
        non_coding_kernel: int = 7,
        encoder_norm: str = "none",
        coding_norm: str = "none",
        activation: str = "relu",
        norm_num_groups: int = 8,
        upstream_bp: int = 90,
        orf_head_bp: int = 60,
        use_se: bool = False,
        se_reduction: int = 4,
        pool_heads: int = 8,
        prior_positive_rate: Optional[float] = None,
        halo: Optional[int] = None,
    ):
        super().__init__()
        unknown = set(towers) - set(TOWER_ORDER)
        if unknown:
            raise ValueError(f"towers must be a subset of {TOWER_ORDER}, got {sorted(unknown)}")
        towers = [t for t in TOWER_ORDER if t in set(towers)]  # canonical order, dedup
        if not towers:
            raise ValueError("at least one of up/start must be active")
        if head_type != "concat":
            raise ValueError(f"head_type must be 'concat', got {head_type!r}")
        if not single_pass:
            raise ValueError("GeneModel is single-pass only (single_pass=True)")
        self.towers = towers
        self.head_type = head_type
        self.single_pass = True
        self.tower_dim = tower_dim  # non-coding map width C; used to size single-pass segments
        self.n_features = n_features
        self.non_coding_kernel = non_coding_kernel
        self.non_coding_dilations = list(non_coding_dilations)
        self.encoder_norm = encoder_norm
        self.coding_norm = coding_norm
        self.activation = activation
        self.upstream_bp, self.orf_head_bp = upstream_bp, orf_head_bp
        self.bp = {"up": upstream_bp, "start": orf_head_bp}

        self.embed = nn.Embedding(VOCAB_SIZE, embedding_dim, padding_idx=0)
        self.halo = halo if halo is not None else required_halo(non_coding_kernel, non_coding_dilations)

        # --- towers (built only for the active set; module names are tower-keyed) ---
        self.encoders = nn.ModuleDict()
        self.pos = nn.ModuleDict()
        self.pools = nn.ModuleDict()
        for t in towers:
            if t == "up":
                self.encoders[t] = LocalNonCodingEncoder(
                    embedding_dim,
                    tower_dim,
                    dropout,
                    kernel_size=non_coding_kernel,
                    dilations=non_coding_dilations,
                    norm=encoder_norm,
                    activation=activation,
                )
                self.pos[t] = BoundaryPositionalEncoding(upstream_bp, tower_dim, right_aligned=True)
            else:
                self.encoders[t] = CodingRegionEncoder(
                    embedding_dim,
                    tower_dim,
                    dropout,
                    num_layers=coding_layers,
                    num_groups=norm_num_groups,
                    use_se=use_se,
                    se_reduction=se_reduction,
                    norm=coding_norm,
                    activation=activation,
                )
                self.pos[t] = BoundaryPositionalEncoding(_coding_output_len(orf_head_bp, stride=3), tower_dim)
            self.pools[t] = AttentionPooling(tower_dim, num_heads=pool_heads)

        # --- feature path ---
        self.feature_proj = (
            nn.Sequential(nn.Linear(n_features, 32), _make_activation(activation)) if n_features > 0 else None
        )

        cls_in = tower_dim * len(towers) + (32 if n_features > 0 else 0)
        self.classifier = build_classifier_mlp(cls_in, classifier_hidden_dim, dropout, activation=activation)
        self._init_weights(prior_positive_rate)

    # -------- weight init --------
    def _init_weights(self, prior_positive_rate: Optional[float]):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].fill_(0)
            elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        for pool in self.pools.values():
            nn.init.normal_(pool.attention.weight, mean=0.0, std=POOL_INIT_STD)
            if pool.attention.bias is not None:
                nn.init.constant_(pool.attention.bias, 0.0)
        final = self.classifier[-1]
        nn.init.normal_(final.weight, mean=0.0, std=POOL_INIT_STD)
        nn.init.constant_(final.bias, 0.0)
        if prior_positive_rate is not None:
            with torch.no_grad():
                final.bias[0] = math.log(1.0 - prior_positive_rate)
                final.bias[1] = math.log(prior_positive_rate)

    # -------- per-tower pooled feature (token input -> pooled vector) --------
    def _pool_tower(self, t, x):
        if t == "up":
            # the upstream tower reads a halo window [s - up - halo, s + halo); anything narrower would
            # silently be sliced at the wrong offsets
            if x.shape[1] != self.bp[t] + 2 * self.halo:
                raise ValueError(
                    f"GeneModel: '{t}' tower expects halo windows of width "
                    f"{self.bp[t]} + 2*{self.halo} = {self.bp[t] + 2 * self.halo}, got {x.shape[1]}"
                )
            feat = self.encoders[t](self.embed(x))[:, self.halo : self.halo + self.bp[t]]
            mask = x[:, self.halo : self.halo + self.bp[t]] != 0
        else:  # coding tower (stride-3) - adapt the mask to the frame-locked length
            feat = self.encoders[t](self.embed(x))
            mask = adapt_mask(x != 0, feat.shape[1])
        return self.pools[t](self.pos[t](feat), mask=mask)

    def forward(self, x_up=None, x_start=None, fv=None):
        xs = {"up": x_up, "start": x_start}
        pooled = {t: self._pool_tower(t, xs[t]) for t in self.towers}
        return self._head(pooled, fv)

    # -------- classifier head over a {tower: pooled} dict (shared by both paths) --------
    def _head(self, pooled, fv=None):
        parts = [pooled[t] for t in self.towers]
        if self.feature_proj is not None:
            if fv is None:  # dropping the features would only fail later as a cryptic matmul shape error
                raise ValueError(f"this model uses n_features={self.n_features} codon-GC/log-length features; pass fv")
            parts.append(self.feature_proj(fv))
        return self.classifier(torch.cat(parts, dim=1))

    # ===================================================================== #
    #  Single-pass helper surface - used by inference.single_pass's          #
    #  encode_contig_noncoding / score_orfs_single_pass + the export wrappers.#
    # ===================================================================== #
    def _pool_towers(self, fu, fs, m_up, m_start, fv=None):
        """Pool *precomputed* per-tower feature maps + masks into logits (single-pass path).
        Mirrors forward()'s head exactly over the active tower subset."""
        feats = {"up": fu, "start": fs}
        masks = {"up": m_up, "start": m_start}
        pooled = {t: self.pools[t](self.pos[t](feats[t]), mask=masks[t]) for t in self.towers}
        return self._head(pooled, fv)

    @staticmethod
    def _adapt_mask(mask: torch.Tensor, target_len: int) -> torch.Tensor:
        """Delegates to the module-level :func:`adapt_mask` (single source)."""
        return adapt_mask(mask, target_len)

    # ===================================================================== #
    #  Per-tower attribute views: let the single-pass helpers / TensorRT     #
    #  export / parity tests reference towers by name against the            #
    #  ModuleDict-keyed model. Read-only; zero new params.                    #
    # ===================================================================== #
    @property
    def sequence_embedding(self):
        return self.embed

    @property
    def uses_features(self):
        return self.n_features > 0

    @property
    def encoder_up(self):
        return self.encoders["up"] if "up" in self.encoders else None

    @property
    def encoder_start(self):
        return self.encoders["start"] if "start" in self.encoders else None

    @classmethod
    def from_checkpoint(
        cls, checkpoint_path: str, device: Optional[str] = None, checkpoint: Optional[dict] = None, **model_kwargs
    ):
        """Load a model from a saved checkpoint (config params + state_dict). ``checkpoint``: the already
        ``torch.load``-ed dict of ``checkpoint_path`` (skips a second load)."""
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = (
            checkpoint if checkpoint is not None else torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        )
        params = {**_extract_model_params(ckpt), **model_kwargs}
        sd = extract_state_dict(ckpt)
        model = cls(**filter_model_kwargs(cls, params))
        model.load_state_dict(sd, strict=True)
        return model.to(device).eval()
