"""Two-graph export wrappers for the C++/TensorRT single-pass backend.

Split the model into (1) a per-contig upstream encoder and (2) a per-ORF fusion+classifier, so the C++ backend
can encode each contig once and slice per ORF. Used by ``inference/export/export_tensorrt.py``. Mirrors
``inference/single_pass.py``'s runtime helpers exactly.
"""

import contextlib

import torch.nn as nn


class ContigNonCodingEncoder(nn.Module):
    """Graph 1 of the C++ single-pass split: embedding + the upstream (non-coding) tower.

    forward(x_tokens [B, L]) -> feat_up [B, L, C]. Run once per contig per strand over a halo-tiled token array;
    the C++ backend stitches the valid interiors into the per-contig feature map and slices it per ORF. Exported
    to a dynamic-length ONNX/engine (the tower is position-local).
    """

    def __init__(self, sp):  # sp: a GeneModel with the upstream tower
        super().__init__()
        self.embedding = sp.sequence_embedding
        self.encoder_up = sp.encoder_up

    def forward(self, x_tokens):
        return self.encoder_up(self.embedding(x_tokens))


class SinglePassFusion(nn.Module):
    """Graph 2 of the C++ single-pass split: per-ORF fusion + classifier.

    Takes the *sliced* upstream feature window ``fu`` + its validity mask ``m_up`` (as float {0,1}, since
    TensorRT I/O bools are awkward) + the start token window ``x_start`` (if the model has the start tower) + the
    codon-GC feature vector ``fv`` (if ``n_features > 0``). Mirrors ``score_orfs_single_pass``'s tail exactly.
    Fixed-shape, batched per ORF.
    """

    def __init__(self, sp):
        super().__init__()
        self.sp = sp

    def forward(self, *args):
        # Inputs: fu, m_up, [x_start], [fv]  ->  logits
        sp = self.sp
        has_start, has_feat = "start" in sp.towers, sp.n_features > 0
        it = iter(args)
        fu = next(it)
        m_up = next(it)
        x_start = next(it) if has_start else None
        fv = next(it) if has_feat else None
        fs = sp.encoder_start(sp.sequence_embedding(x_start)) if has_start else None
        m_start = sp._adapt_mask(x_start != 0, fs.shape[1]) if has_start else None
        return sp._pool_towers(fu, fs, m_up > 0.5, m_start, fv)


class SinglePassFusionFusedUp(nn.Module):
    """Fusion graph for the fused gather+attention-pool kernel.

    The C++ backend does the upstream gather + positional-add + attention `Linear(C->H)` +
    masked softmax + per-head weighted sum in one kernel, emitting ``up_preproj`` = the
    pre-``head_proj`` vector ``[B, H*C]`` (H = ``pool_heads``). This graph consumes that
    directly: it applies only ``head_proj`` (for H>1) to recover the pooled upstream vector,
    pools the start tower normally, and runs the head + classifier, so the numerics of everything except the
    upstream pool are identical.

    Inputs: ``up_preproj`` [B, H*C], [x_start], [fv].
    """

    def __init__(self, sp):
        super().__init__()
        self.sp = sp

    def forward(self, *args):
        sp = self.sp
        has_start, has_feat = "start" in sp.towers, sp.n_features > 0
        it = iter(args)
        up_preproj = next(it)  # [B, H*C] - fused upstream (pos + attn + softmax + weighted sum)
        x_start = next(it) if has_start else None
        fv = next(it) if has_feat else None

        pooled = {}
        # Upstream: only head_proj remains (H>1); for single-head, preproj IS the pooled vector.
        pooled["up"] = sp.pools["up"].head_proj(up_preproj) if sp.pools["up"].num_heads > 1 else up_preproj
        if has_start:
            fs = sp.encoder_start(sp.sequence_embedding(x_start))
            pooled["start"] = sp.pools["start"](sp.pos["start"](fs), mask=sp._adapt_mask(x_start != 0, fs.shape[1]))
        return sp._head({t: pooled[t] for t in sp.towers}, fv)


def _fold_first_block(block, emb_weight, cin=8):
    """Copy of a ``_LocalConvBlock`` whose input is a one-hot token map instead of the embedding.

    ``conv(E[tok])`` == ``conv'(onehot(tok))`` with ``W'[o, t, k] = sum_d W[o, d, k] E[t, d]`` (exact in real
    arithmetic; the padding token's embedding row is zero, so conv zero-padding is a zero one-hot column). The
    residual branch becomes an explicit 1x1 conv on the one-hot map (``P E^T``, or ``E^T`` for an identity
    residual). Norm / activation / dropout of the block are kept as-is.
    """
    import copy

    import torch

    E = emb_weight.detach().double()  # [V, D]
    V, D = E.shape
    if V > cin:
        raise ValueError(f"vocabulary {V} > {cin} one-hot channels")
    blk = copy.deepcopy(block)
    W = block.conv.weight.detach().double()  # [n_out, D, K]
    n_out, _, K = W.shape
    conv = nn.Conv1d(
        cin, n_out, K, dilation=block.conv.dilation, padding=block.conv.padding, bias=block.conv.bias is not None
    )
    w = torch.zeros(n_out, cin, K, dtype=torch.float64)
    w[:, :V, :] = torch.einsum("odk,vd->ovk", W, E)
    conv.weight.data = w.float()
    if block.conv.bias is not None:
        conv.bias.data = block.conv.bias.detach().clone()
    blk.conv = conv
    if block.use_residual:
        if block.projection is not None:
            P = block.projection.weight.detach().double()[:, :, 0]  # [n_out, D]
        else:
            if D != n_out:
                raise ValueError("identity residual with in_ch != out_ch")
            P = torch.eye(D, dtype=torch.float64)
        proj = nn.Conv1d(cin, n_out, 1, bias=False)
        p = torch.zeros(n_out, cin, 1, dtype=torch.float64)
        p[:, :V, 0] = torch.einsum("od,vd->ov", P, E)
        proj.weight.data = p.float()
        blk.projection = proj
    return blk


class FoldedContigEncoder(nn.Module):
    """Graph 1 of the C++ single-pass split with the embedding folded into the first conv block.

    Same outputs as :class:`ContigNonCodingEncoder` (fp32 max |d| ~2e-7), but the token embedding (6 x 64) is
    folded into layer 0 of the upstream encoder, which then reads an 8-channel one-hot map: layer 0
    does ~8x fewer FLOPs and the 64-channel embedding tensor is never materialized. ``hwc8=True`` (single
    output, C % 8 == 0) emits ``[B, C, L, 1]`` so a TensorRT ``HWC8`` output has exactly the ``[L, C]`` memory
    layout the C++ map uses - no final transpose/copy kernel.
    """

    def __init__(self, sp, hwc8=False):
        super().__init__()
        import torch

        emb = sp.sequence_embedding.weight
        self.register_buffer("onehot", torch.eye(8)[: emb.shape[0]].float())
        n = sp.encoder_up.net
        self.nets = nn.ModuleList([nn.Sequential(_fold_first_block(n[0], emb), *list(n)[1:])])
        self.hwc8 = hwc8

    def forward(self, x_tokens):
        x = self.onehot[x_tokens].transpose(1, 2)  # [B, 8, L]
        outs = [net(x) for net in self.nets]  # each [B, C, L]
        outs = [z.unsqueeze(-1) if self.hwc8 else z.transpose(1, 2) for z in outs]
        return tuple(outs) if len(outs) > 1 else outs[0]


MASK_SENTINEL = 7  # token id the k=1 encoder never emits (vocab 6); its folded one-hot weights are exactly 0


def masked_encoder_gap(sp) -> int:
    """Smallest sentinel gap between packed windows: the widest single-conv reach ((k-1)/2 * dilation)."""
    return max((b.kernel_size - 1) // 2 * b.dilation for b in sp.encoder_up.net)


class MaskedFoldedContigEncoder(nn.Module):
    """:class:`FoldedContigEncoder` (HWC8 or linear) that zeroes every block's output but the last at positions
    holding :data:`MASK_SENTINEL`.

    The C++ backend packs many small contig windows as ``[gap][w0][gap][w1]...[gap]`` (sentinel gaps of at
    least :func:`masked_encoder_gap`) into ONE enqueue: each window then sees exactly the zero padding a
    per-window enqueue sees at every layer (the sentinel's one-hot column has zero weights, and the masks
    stop layer-k activations of the gap from leaking into layer k+1). Interior math is the plain encoder's;
    the exporter keeps the engine only if it reproduces the plain encoder engine bit for bit.
    """

    def __init__(self, sp, hwc8=True):
        super().__init__()
        import torch

        base = FoldedContigEncoder(sp, hwc8=True)
        self.register_buffer("onehot", torch.eye(8).float())  # rows >= vocab: zero folded weights
        self.net = base.nets[0]
        # hwc8=False: [B, L, C] (the plain encoder's layout when C % 8 != 0, e.g. C = 4)
        self.hwc8 = hwc8

    def forward(self, x_tokens):
        import torch

        # float compare: the exported x_tokens is int32 while ONNX constants are int64
        m = (x_tokens.to(torch.float32) != float(MASK_SENTINEL)).to(torch.float32).unsqueeze(1)  # [B, 1, L]
        h = self.onehot[x_tokens].transpose(1, 2)  # [B, 8, L]
        blocks = list(self.net)
        for i, blk in enumerate(blocks):
            h = blk(h)
            if i + 1 < len(blocks):
                h = h * m
        return h.unsqueeze(-1) if self.hwc8 else h.transpose(1, 2)


# Fused narrow encoder (sidecar "encoder_fused"): the C++ backend runs its own kernel (src/fused_encoder.cu) instead of
# the encoder engines for towers this narrow (C = 4 / 8), where TensorRT's per-layer kernels are launch- and
# memory-bound; C = 16 is slower than TensorRT, so not written. fp32 arithmetic, so the scores are closer to the
# PyTorch model than the fp16 engines' (deploy's fidelity check) but not bit-identical to them.
FUSED_ENCODER_CHANNELS = (4, 8)
FUSED_ENCODER_DILATIONS = (1, 4, 16)


def fused_encoder_supported(sp) -> bool:
    """The model's upstream encoder is the geometry the C++ fused kernel implements: 3 blocks of k=7 convs with
    dilations 1, 4, 16, no bias / norm, ReLU, a residual in every block (block 0's, projection or identity, is
    folded into a one-hot projection; identity after), a C = 4 or 8 tower and a token vocabulary of at most 8 (the
    folded one-hot)."""
    import torch

    if "up" not in sp.towers or sp.tower_dim not in FUSED_ENCODER_CHANNELS:
        return False
    net = list(sp.encoder_up.net)
    if len(net) != 3 or sp.sequence_embedding.weight.shape[0] > 8:
        return False
    for i, b in enumerate(net):
        c = b.conv
        if (
            c.kernel_size[0] != 7
            or c.dilation[0] != FUSED_ENCODER_DILATIONS[i]
            or c.bias is not None
            or getattr(b, "norm_type", None) != "none"
            or not isinstance(b.act, torch.nn.ReLU)
            or not b.use_residual
            or (i > 0 and b.projection is not None)  # block 0's residual (projection or identity) is folded
            or c.out_channels != sp.tower_dim
        ):
            return False
    return True


def write_fused_encoder(sp, path) -> dict:
    """Write the fused encoder's weights (``path``) and return the sidecar entry ``{"encoder_fused": {...}}``.

    Layout (little-endian): ``DGFE``, int32 version 1, C, K = 7, 3 blocks, 0, dilations 1 4 16, then float32 W0
    [8][K][C] (block 0 with the embedding folded in: one-hot class x tap), P0 [8][C] (its residual projection of
    the one-hot), W1 and W2 [K][C][C] ([tap][in][out]). The pad token and classes >= the vocabulary (the sentinel)
    have zero rows, so a zero one-hot column is exactly the convolutions' zero padding."""
    import os
    import struct

    import numpy as np

    if not fused_encoder_supported(sp):
        raise ValueError("model geometry not supported by the fused encoder")
    net = FoldedContigEncoder(sp).nets[0]
    b0, b1, b2 = net[0], net[1], net[2]
    C = sp.tower_dim
    W0 = b0.conv.weight.detach().double().cpu().numpy()  # [C, 8, K]
    P0 = b0.projection.weight.detach().double().cpu().numpy()[:, :, 0]  # [C, 8]
    with open(path, "wb") as f:
        f.write(b"DGFE")
        f.write(struct.pack("<5i", 1, C, 7, 3, 0))
        f.write(struct.pack("<3i", *FUSED_ENCODER_DILATIONS))
        f.write(np.ascontiguousarray(W0.transpose(1, 2, 0), dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(P0.T, dtype="<f4").tobytes())
        for b in (b1, b2):
            W = b.conv.weight.detach().double().cpu().numpy()  # [C, C, K]
            f.write(np.ascontiguousarray(W.transpose(2, 1, 0), dtype="<f4").tobytes())
    return {
        "encoder_fused": {
            "weights": os.path.basename(path),
            "channels": C,
            "sentinel": MASK_SENTINEL,
            "gap": masked_encoder_gap(sp),
        }
    }


def _plain_start_tower(sp) -> bool:
    """The start tower is 1 block: a k=3, stride 3 conv without bias / norm / residual / SE, ReLU,
    on an embedding of at most 8 tokens (what the fused head and the fused start pool fold into tables)."""
    import torch

    net = list(sp.encoder_start.net)
    b = net[0]
    return not (
        len(net) != 1
        or b.kernel_size != 3
        or b.stride != 3
        or b.dilation != 1
        or b.use_residual
        or b.norm is not None
        or not isinstance(b.activation, torch.nn.ReLU)
        or not isinstance(b.conv, nn.Conv1d)
        or b.conv.bias is not None
        or not isinstance(b.se, nn.Identity)
        or sp.sequence_embedding.weight.shape[0] > 8
        or sp.pos["start"].pos_embed.shape[1] != (sp.orf_head_bp + 2) // 3
    )


# Fused fusion network (sidecar "head_fused"): for concat-head up + start models with 4 codon features and the
# 96 -> 48 -> 2 classifier, the C++ backend runs one fp32 kernel per candidate (src/fused_head.cu) instead of the
# fusion engine, whose small per-batch GEMMs are launch-bound. Geometries compiled into the kernel:
FUSED_HEAD_GEOMETRIES = {(4, 4, 8), (8, 8, 8), (8, 8, 16), (16, 8, 16)}  # (tower_dim, pool heads, orf_head_bp)
# the wide kernels (start pool + tensor-core head_proj + fp32 MLP): any orf_head_bp <= 96 (<= 32 codons)
FUSED_HEAD_WIDE_CHANNELS = (32, 48, 64, 96, 128)
FUSED_HEAD_WIDE_HEADS = (4, 8)
FUSED_HEAD_WIDE_MAX_HEAD_BP = 96


def _fused_head_wide(sp) -> bool:
    return (
        sp.tower_dim in FUSED_HEAD_WIDE_CHANNELS
        and sp.pools["up"].num_heads in FUSED_HEAD_WIDE_HEADS
        and 0 < sp.orf_head_bp <= FUSED_HEAD_WIDE_MAX_HEAD_BP
    )


def fused_head_supported(sp) -> bool:
    """The fusion network is the one the C++ kernel implements: concat head over the up + start towers (the up
    tower pooled by the fused gather + attention-pool kernel), 4 codon features through ``Linear(4, 32) + ReLU``,
    a 1-block start tower (k=3, stride 3, no bias / norm / residual / SE, ReLU), equal multi-head
    attention pools, ``LayerNorm -> Linear -> ReLU -> Linear -> ReLU -> Linear`` with widths 96, 48, 2, and one of
    :data:`FUSED_HEAD_GEOMETRIES` (one thread per candidate) or a wide geometry (:data:`FUSED_HEAD_WIDE_CHANNELS`
    x :data:`FUSED_HEAD_WIDE_HEADS`, orf_head_bp <= 96: three kernels)."""
    if list(sp.towers) != ["up", "start"] or sp.n_features != 4:
        return False
    H = sp.pools["up"].num_heads
    narrow = (sp.tower_dim, H, sp.orf_head_bp) in FUSED_HEAD_GEOMETRIES
    if not (narrow or _fused_head_wide(sp)) or sp.pools["start"].num_heads != H:
        return False
    if not _plain_start_tower(sp):
        return False
    fp = sp.feature_proj
    if not (len(fp) == 2 and isinstance(fp[0], nn.Linear) and fp[0].out_features == 32 and isinstance(fp[1], nn.ReLU)):
        return False
    layers = list(sp.classifier)
    lin = [m for m in layers if isinstance(m, nn.Linear)]
    acts = [m for m in layers if isinstance(m, nn.ReLU)]
    return (
        isinstance(layers[0], nn.LayerNorm)
        and layers[0].eps == 1e-5
        and [m.out_features for m in lin] == [96, 48, 2]
        and len(acts) == 2
    )


def start_pool_tables(sp):
    """float64 tables of the fused start pool: ``R`` [512, C] = ReLU(conv)(codon) for every token triple
    (t0, t1, t2) at index 64 t0 + 8 t1 + t2 (embedding folded into the conv; the padding token's row is zero),
    ``POS`` [S, C], and the attention logit split ``AT_W[h] . (R[codon] + POS[s]) + AT_B[h] = T1[codon, h] +
    T2[s, h]``."""
    import numpy as np

    g = lambda t: t.detach().double().cpu().numpy()  # noqa: E731
    C = sp.tower_dim
    E = g(sp.sequence_embedding.weight)  # [V, D]
    SW = np.zeros((8, 3, C))  # one-hot class x tap -> C
    SW[: E.shape[0]] = np.einsum("odt,vd->vto", g(sp.encoder_start.net[0].conv.weight), E)
    t = np.arange(512)
    R = np.maximum(SW[t // 64, 0] + SW[(t // 8) % 8, 1] + SW[t % 8, 2], 0.0)
    POS = g(sp.pos["start"].pos_embed)[0]
    AT_W, AT_B = g(sp.pools["start"].attention.weight), g(sp.pools["start"].attention.bias)
    return R, POS, R @ AT_W.T, POS @ AT_W.T + AT_B


def write_fused_head(sp, path) -> dict:
    """Write the fused fusion network's weights (``path``) and return the sidecar entry ``{"head_fused": {...}}``.

    Layout (little-endian): ``DGFH``, int32 version 1, C, H, head_bp, S (= ceil(head_bp / 3) codons), nf (4),
    F (32), Z (= 2C + F), D1 (96), D2 (48), 0, then float32 HU_W [C][H*C], HU_B [C] (up head_proj), SW [8][3][C]
    (start conv with the embedding folded in: one-hot class x tap; zero rows past the vocabulary), POS [S][C],
    AT_W [H][C], AT_B [H] (start attention), HS_W [C][H*C], HS_B [C] (start head_proj), FP_W [F][nf], FP_B [F],
    LN_G [Z], LN_B [Z], W1 [D1][Z], B1 [D1], W2 [D2][D1], B2 [D2], W3 [2][D2], B3 [2].

    Wide geometries (C >= 32) use ``DGFW`` with the same header, then float32 R [512][C], POS [S][C], T1 [512][H],
    T2 [S][H] (:func:`start_pool_tables`), HU_B [C], HS_B [C], FP_W [F][nf], FP_B [F], LN_G [Z], LN_B [Z],
    W1T [Z][D1], B1 [D1], W2T [D1][D2], B2 [D2], W3T [D2][2], B3 [2] (MLP weights transposed), then float16
    HU_W [C][H*C], HS_W [C][H*C] (the tensor-core head_proj weights)."""
    import os
    import struct

    import numpy as np

    if not fused_head_supported(sp):
        raise ValueError("model geometry not supported by the fused head")
    g = lambda t: t.detach().double().cpu().numpy()  # noqa: E731
    C, H, hb = sp.tower_dim, sp.pools["up"].num_heads, sp.orf_head_bp
    S = (hb + 2) // 3
    lin = [m for m in sp.classifier if isinstance(m, nn.Linear)]
    ln = sp.classifier[0]
    header = struct.pack("<11i", 1, C, H, hb, S, 4, 32, 2 * C + 32, 96, 48, 0)
    if (C, H, hb) not in FUSED_HEAD_GEOMETRIES:
        f32 = [*start_pool_tables(sp), g(sp.pools["up"].head_proj.bias), g(sp.pools["start"].head_proj.bias)]
        f32 += [g(sp.feature_proj[0].weight), g(sp.feature_proj[0].bias), g(ln.weight), g(ln.bias)]
        for m in lin:
            f32 += [g(m.weight).T, g(m.bias)]
        f16 = [g(sp.pools["up"].head_proj.weight), g(sp.pools["start"].head_proj.weight)]
        with open(path, "wb") as f:
            f.write(b"DGFW")
            f.write(header)
            for b in f32:
                f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())
            for b in f16:
                f.write(np.ascontiguousarray(b, dtype="<f2").tobytes())
        return {"head_fused": {"weights": os.path.basename(path)}}
    E = g(sp.sequence_embedding.weight)  # [V, D]
    SW = np.zeros((8, 3, C))
    SW[: E.shape[0]] = np.einsum("odt,vd->vto", g(sp.encoder_start.net[0].conv.weight), E)
    blocks = [
        g(sp.pools["up"].head_proj.weight),
        g(sp.pools["up"].head_proj.bias),
        SW,
        g(sp.pos["start"].pos_embed)[0],
        g(sp.pools["start"].attention.weight),
        g(sp.pools["start"].attention.bias),
        g(sp.pools["start"].head_proj.weight),
        g(sp.pools["start"].head_proj.bias),
        g(sp.feature_proj[0].weight),
        g(sp.feature_proj[0].bias),
        g(ln.weight),
        g(ln.bias),
    ]
    for m in lin:
        blocks += [g(m.weight), g(m.bias)]
    with open(path, "wb") as f:
        f.write(b"DGFH")
        f.write(header)
        for b in blocks:
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())
    return {"head_fused": {"weights": os.path.basename(path)}}


def _attention_pool_softmax_last(self, x, mask=None):
    import torch
    import torch.nn.functional as F

    attn_logits = self.attention(x)  # (B, L, H)
    if mask is not None:
        attn_logits = attn_logits.masked_fill(~mask.unsqueeze(-1), float("-inf"))
    attn_weights = F.softmax(attn_logits.transpose(1, 2), dim=-1).transpose(1, 2)  # == softmax(dim=1)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
    if self.num_heads == 1:
        return (x * attn_weights).sum(dim=1)
    return self.head_proj(torch.einsum("blc,blh->bhc", x, attn_weights).flatten(1))


@contextlib.contextmanager
def trt_safe_attention_pooling():
    """Export-time patch: ``AttentionPooling`` computes its softmax over the last axis (identical math).

    TensorRT 10.8 mis-fuses ``Linear -> softmax(dim=1)`` when the pooled axis is tiny (e.g. a start tower of
    3 codon positions): the engine's attention weights are wrong even in fp32. The ONNX graph itself is correct
    (onnxruntime matches eager); the transposed form is converted correctly. Only the exported graph changes -
    never training/inference.
    """
    import gene_finder.model as gm

    orig = gm.AttentionPooling.forward
    gm.AttentionPooling.forward = _attention_pool_softmax_last
    try:
        yield
    finally:
        gm.AttentionPooling.forward = orig
