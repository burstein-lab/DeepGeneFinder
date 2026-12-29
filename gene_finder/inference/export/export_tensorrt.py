#!/usr/bin/env python3
"""
Export a single-pass DeepGeneFinder checkpoint to the C++/TensorRT backend (what ``gene-finder deploy`` runs).

Writes, under the ``--output`` base path: ``<base>.encoder.engine`` (contig encoder: embedding + upstream tower,
variable length), ``<base>.fusion.engine`` (per-ORF pooling + start tower + classifier), the optional
segment-masked encoder and fused-kernel weights, and the ``<base>.singlepass.json`` sidecar the C++ engine loads.
By default each export is checked against the PyTorch model (fp32) through ``dgf_infer`` before the files are moved
into place (``--no-verify-cpp`` skips the check; a missing ``dgf_infer`` only logs a warning).

Usage:
    gene-finder export-tensorrt --ckpt path/to/model.pt --output outputs/engines/model.engine
"""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from gene_finder.cli_common import add_model_or_ckpt, finish, resolved_ckpt
from gene_finder.inference.checkpoint_loader import load_checkpoint, load_model
from gene_finder.inference.export.export_single_pass import (
    MASK_SENTINEL,
    ContigNonCodingEncoder,
    FoldedContigEncoder,
    MaskedFoldedContigEncoder,
    SinglePassFusion,
    fused_encoder_supported,
    fused_head_supported,
    trt_safe_attention_pooling,
    write_fused_encoder,
    write_fused_head,
)
from gene_finder.inference.export.fuse_bn import fuse_bn_recursively
from gene_finder.utils.default_paths import default_dgf_infer
from gene_finder.utils.runtime import configure_logging

logger = logging.getLogger(__name__)


def build_parser():
    """The exporter's argument parser."""
    parser = argparse.ArgumentParser(description="Export a single-pass DeepGeneFinder checkpoint to TensorRT engines")
    add_model_or_ckpt(parser, dest="checkpoint", required=True, ckpt_help="Path to a model checkpoint (.pt).")
    parser.add_argument(
        "-o",
        "--output",
        metavar="PATH",
        type=str,
        required=True,
        help="Output base path (<base>.encoder.engine, <base>.fusion.engine, <base>.singlepass.json, ...)",
    )
    parser.add_argument(
        "--keep-onnx",
        action="store_true",
        help="Keep the intermediate ONNX files next to the engines (for debugging)",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=1024,
        help="Max batch size (candidates) of the fusion engine (default: 1024).",
    )
    parser.add_argument(
        "--tile",
        type=int,
        default=16384,
        help="Encoder tile length T (fixed); valid step = T - 2*halo.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
        help="Engine precision (default: fp16). fp32 builds the exact (unfused) reference path.",
    )
    parser.add_argument(
        "--workspace",
        "-w",
        type=int,
        default=4,
        help="TensorRT workspace size in GB (default: 4)",
    )
    parser.add_argument(
        "--timing-iterations",
        type=int,
        default=None,
        help="Times TensorRT times each candidate kernel while building (default: 1, TensorRT's default). "
        "8 gives steadier, often faster engines at a longer build; outputs are unchanged.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Verbose output",
    )

    parser.add_argument(
        "--thresholds",
        default=None,
        help="Per-model tuned length-conditional thresholds JSON (from `gene-finder tune-reranker`) to embed in "
        "the single-pass sidecar so the C++ backend deploys the model at its tuned F1. Defaults to auto-loading "
        "<ckpt stem>.thresholds.json if it exists next to the checkpoint.",
    )
    parser.add_argument(
        "--no-verify-cpp",
        dest="verify_cpp",
        action="store_false",
        help="Skip the post-export fidelity check (per-candidate C++ scores vs the PyTorch model in "
        "fp32 on a synthetic genome; the export fails if the engine does not reproduce the model).",
    )
    parser.add_argument(
        "--dgf-infer",
        default=default_dgf_infer(),
        help="dgf_infer binary used by the fidelity check (default: $DGF_INFER, the pip-installed dgf_infer, "
        "else gene_finder_cpp/build/dgf_infer).",
    )
    parser.add_argument(
        "--no-masked-encoder",
        dest="masked_encoder",
        action="store_false",
        help="Do not build the segment-masked encoder engine (packs many small contig windows "
        "into one encoder enqueue in the C++ backend; kept only when bit-identical to the plain encoder).",
    )
    parser.add_argument(
        "--no-fused-encoder",
        dest="fused_encoder",
        action="store_false",
        help="Do not write the fused-kernel weights (encoder of C = 4 / 8 towers, fusion network of the "
        "supported concat heads): the C++ backend then runs the TensorRT engines instead of its own fp32 kernels.",
    )

    return finish(parser)


TIMING_ENV = "DGF_TRT_TIMING_ITERATIONS"


def timing_iterations():
    """How many times TensorRT times each candidate kernel while building (``--timing-iterations``, passed to the
    exporter processes deploy starts through ``$DGF_TRT_TIMING_ITERATIONS``). 1 = TensorRT's default."""
    v = os.environ.get(TIMING_ENV, "").strip()
    return int(v) if v else 1


def parse_args(argv=None):
    """Parse ``argv`` (default ``sys.argv[1:]``)."""
    args = build_parser().parse_args(argv)
    args.checkpoint = resolved_ckpt(args, args.checkpoint)
    return args


def build_tensorrt_engine(
    onnx_path: str,
    engine_path: str,
    batch_size: int,
    precision: str,
    workspace_gb: int,
    verbose: bool = False,
    fp16_io_inputs=None,
):
    """Build a TensorRT engine from an ONNX model (dynamic batch 1..``batch_size``, builder optimization level 5).

    ``fp16_io_inputs``: names of network inputs to declare as fp16 I/O instead of
    fp32. Used by the fused-up fusion engine for ``up_preproj``, which the C++ pool
    kernel produces in fp16 on-device - this removes the fp32->fp16 input reformat and
    halves that input's HBM footprint.
    """
    try:
        import tensorrt as trt
    except ImportError:
        logger.error("TensorRT Python package not found. Please install TensorRT: pip install tensorrt")
        sys.exit(1)

    logger.info("Building TensorRT engine: %s", engine_path)
    logger.info("  Precision: %s", precision)
    logger.info("  Max batch size: %d", batch_size)
    logger.info("  Workspace: %d GB", workspace_gb)

    trt_logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)

    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)

    logger.info("  Parsing ONNX model...")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("  ONNX Parse Error: %s", parser.get_error(i))
            sys.exit(1)

    # Declare selected inputs as fp16 I/O (the C++ backend feeds them fp16 on-device).
    if fp16_io_inputs:
        want = set(fp16_io_inputs)
        for i in range(network.num_inputs):
            t = network.get_input(i)
            if t.name in want:
                t.dtype = trt.DataType.HALF
                logger.info("  Input %s -> fp16 I/O", t.name)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    # Level 5 (max) lets TensorRT explore more tactics and avoids spurious layout reformats, at a longer build.
    config.builder_optimization_level = 5
    config.avg_timing_iterations = timing_iterations()

    if precision == "fp32":
        # True fp32: TensorRT enables TF32 tensor-core matmuls by default (~fp16 mantissa), which makes an
        # ostensibly-"fp32" engine score like fp16. Clear it so fp32 is genuinely a bit-exact baseline.
        if hasattr(trt.BuilderFlag, "TF32"):
            config.clear_flag(trt.BuilderFlag.TF32)
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16":
        if not hasattr(trt.BuilderFlag, "BF16"):
            logger.error(
                "Installed TensorRT does not support BF16 (BuilderFlag.BF16 missing). "
                "Upgrade to TensorRT >= 9 or select --precision fp16/fp32."
            )
            sys.exit(1)
        config.set_flag(trt.BuilderFlag.BF16)

    profile = builder.create_optimization_profile()

    for i in range(network.num_inputs):
        input_tensor = network.get_input(i)
        name = input_tensor.name
        shape = input_tensor.shape

        min_shape = [1] + list(shape[1:])
        opt_shape = [batch_size] + list(shape[1:])
        max_shape = [batch_size] + list(shape[1:])

        profile.set_shape(name, min_shape, opt_shape, max_shape)
        if verbose:
            logger.info("  Input %s: min=%s, opt=%s, max=%s", name, min_shape, opt_shape, max_shape)

    config.add_optimization_profile(profile)

    logger.info("  Building engine (this may take a few minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        logger.error("Failed to build TensorRT engine")
        sys.exit(1)

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    logger.info("  TensorRT engine saved: %s", engine_path)

    runtime = trt.Runtime(trt_logger)
    engine = runtime.deserialize_cuda_engine(serialized_engine)
    logger.info("  Engine inputs: %d", engine.num_io_tensors)


# Single-pass export: the model is split into a contig encoder engine (embedding + position-local upstream
# tower, variable length) and a per-ORF fusion engine (pooling + start tower + classifier).


def export_encoder_onnx(model, path, tile, hwc8=False):
    """Contig-encoder ONNX: the embedding folded into each first conv block (FoldedContigEncoder), int32
    x_tokens. ``hwc8``: emit [B, C, L, 1] for a TensorRT HWC8 output (= the C++ [L, C] map layout)."""
    import onnx

    ref = ContigNonCodingEncoder(model).eval()
    enc = FoldedContigEncoder(model, hwc8=hwc8).eval()
    x = torch.randint(0, 6, (1, 4096), dtype=torch.long)
    x[0, :64] = 0
    with torch.no_grad():
        r, f = ref(x), enc(x)
        r = r if isinstance(r, tuple) else (r,)
        f = f if isinstance(f, tuple) else (f,)
        d = max(float((a - (b[..., 0].transpose(1, 2) if hwc8 else b)).abs().max()) for a, b in zip(r, f))
    if d > 1e-3:
        raise RuntimeError(f"folded encoder deviates from the model: max|d|={d:.3g}")
    logger.info("  folded encoder vs model (fp32): max|d| = %.2e", d)
    out_names = ["feat_up"]
    out_axes = {0: "batch", 2: "length"} if hwc8 else {0: "batch", 1: "length"}
    with torch.no_grad():
        torch.onnx.export(
            enc,
            (torch.randint(0, 6, (1, tile), dtype=torch.long),),
            path,
            input_names=["x_tokens"],
            output_names=out_names,
            dynamic_axes={"x_tokens": {0: "batch", 1: "length"}, **{k: out_axes for k in out_names}},
            opset_version=17,
            dynamo=False,  # the TorchScript exporter (the default up to torch 2.8; 2.9 switched to dynamo)
            do_constant_folding=True,
        )
    m = onnx.load(path)  # int32 tokens: half the token traffic of int64 (C++ detects the dtype)
    for i in m.graph.input:
        if i.name == "x_tokens":
            i.type.tensor_type.elem_type = onnx.TensorProto.INT32
    onnx.save(m, path)
    logger.info(
        "  encoder ONNX -> %s (%d output map[s], int32 tokens%s)", path, len(out_names), ", HWC8" if hwc8 else ""
    )


def build_encoder_engine(
    onnx_path, engine_path, tile, precision, workspace_gb, verbose=False, fp16_out=False, hwc8=False
):
    """Build the contig-encoder engine with a dynamic-length profile.

    length in [1, tile] (interior tiles = tile; edge/short-contig tiles clipped); batch 1 (one tile per
    enqueue). ``fp16_out`` declares the map output fp16 (the fused fp16-map path); ``hwc8`` additionally asks
    for the HWC8 format so TensorRT writes the [L, C] layout directly.
    """
    import tensorrt as trt

    trt_logger = trt.Logger(trt.Logger.VERBOSE if verbose else trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, trt_logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("  ONNX parse error: %s", parser.get_error(i))
            sys.exit(1)
    if fp16_out:
        for i in range(network.num_outputs):
            network.get_output(i).dtype = trt.float16
            if hwc8:
                network.get_output(i).allowed_formats = 1 << int(trt.TensorFormat.HWC8)

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    config.builder_optimization_level = 5
    config.avg_timing_iterations = timing_iterations()
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)

    profile = builder.create_optimization_profile()
    profile.set_shape("x_tokens", (1, 1), (1, tile), (1, tile))
    config.add_optimization_profile(profile)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        logger.error("Failed to build encoder engine")
        sys.exit(1)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    logger.info("  encoder engine -> %s", engine_path)


MASKED_ENCODER_MAX_LEN = 65536  # packed-buffer length per enqueue (activation memory ~1/4 of a 262144 tile)
MASKED_ENCODER_MAX_WINDOW = 2048  # windows the C++ packs; larger ones are not launch-bound (plain engine)
# Narrow towers (C < 128, scratch-map path): the masked engine costs little per bp while every unpacked window
# pays an encoder enqueue + a cast/project launch, so longer windows still gain.
MASKED_ENCODER_MAX_WINDOW_NARROW = 8192
# The narrowest towers (C <= 16) are launch-bound even on 8-65 kb windows: a 262,144-bp packed buffer (the largest
# default deploy tile; each build is bit-checked against the plain engine) takes windows up to 131,072 bp.
# Wider towers do not gain from it; 1 Mbp buffers are not bit-identical.
MASKED_ENCODER_TINY_MAX_C = 16
MASKED_ENCODER_MAX_LEN_TINY = 262144
MASKED_ENCODER_MAX_WINDOW_TINY = 131072


def masked_max_window(model):
    """Longest window the C++ packs into the masked encoder (and the bit check covers)."""
    if model.tower_dim >= 128:
        return MASKED_ENCODER_MAX_WINDOW
    if model.tower_dim <= MASKED_ENCODER_TINY_MAX_C:
        return MASKED_ENCODER_MAX_WINDOW_TINY
    return MASKED_ENCODER_MAX_WINDOW_NARROW


def masked_max_len(model):
    """Packed-buffer length per masked-encoder enqueue (its TensorRT profile max and opt)."""
    return MASKED_ENCODER_MAX_LEN_TINY if model.tower_dim <= MASKED_ENCODER_TINY_MAX_C else MASKED_ENCODER_MAX_LEN


def masked_encoder_supported(model, fp16_out, hwc8):
    """The C++ masked path needs the fp16 map (up-only) and int32 tokens: the direct-write map (C = 128 k)
    unpacks rows in place, narrower towers copy the valid rows + project their pool A rows (K1: 4 or 8 pool
    heads). The masked engine writes the plain encoder's layout: HWC8 when C % 8 == 0, else linear [B, L, C]
    (C % 4 == 0, e.g. C = 4). Mirrors ``SinglePassScorer::init_masked_encoder`` (direct_map_ || scratch_ok):
    a key the C++ cannot use is ignored there with a warning."""
    if not fp16_out:
        return False
    if model.tower_dim % 128 == 0:  # direct-write map (row = k * 256 B)
        return True
    heads = model.pools["up"].num_heads
    return (hwc8 or model.tower_dim % 4 == 0) and heads in (4, 8)


def export_masked_encoder_onnx(model, path, max_len, hwc8=True):
    """Segment-masked contig-encoder ONNX (MaskedFoldedContigEncoder), int32 x_tokens, HWC8 [B, C, L, 1]
    (``hwc8=False``: [B, L, C], the plain encoder's layout for towers with C % 8 != 0)."""
    import onnx

    enc = MaskedFoldedContigEncoder(model, hwc8=hwc8).eval()
    with torch.no_grad():
        torch.onnx.export(
            enc,
            (torch.randint(0, 6, (1, max_len), dtype=torch.long),),
            path,
            input_names=["x_tokens"],
            output_names=["feat_up"],
            dynamic_axes={"x_tokens": {0: "batch", 1: "length"}, "feat_up": {0: "batch", 2 if hwc8 else 1: "length"}},
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
    m = onnx.load(path)
    for i in m.graph.input:
        if i.name == "x_tokens":
            i.type.tensor_type.elem_type = onnx.TensorProto.INT32
    onnx.save(m, path)


def check_masked_encoder(
    plain_engine, masked_engine, C, gap, max_len, n_windows=400, seed=0, max_window=MASKED_ENCODER_MAX_WINDOW
):
    """Bit-for-bit check: windows packed with sentinel gaps through the masked engine vs each window alone
    through the plain encoder engine (fp16 HWC8 rows). Returns (identical rows, total rows)."""
    import numpy as np
    import tensorrt as trt

    rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    ctxs = []
    for p in (plain_engine, masked_engine):
        with open(p, "rb") as f:
            e = rt.deserialize_cuda_engine(f.read())
        ctxs.append((e, e.create_execution_context()))
    stream = torch.cuda.Stream()

    def run(ctx, tok):
        x = torch.from_numpy(tok.astype(np.int32)).cuda()[None]
        out = torch.empty(len(tok) * C, dtype=torch.float16, device="cuda")
        ctx.set_input_shape("x_tokens", (1, len(tok)))
        ctx.set_tensor_address("x_tokens", x.data_ptr())
        ctx.set_tensor_address("feat_up", out.data_ptr())
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("encoder enqueue failed")
        stream.synchronize()
        return out.view(len(tok), C).view(torch.int16).cpu()

    rng = np.random.default_rng(seed)
    lens = [1, 2, 7, 49, 127, 128] + list(rng.integers(60, max_window + 1, size=n_windows))
    if max_window > MASKED_ENCODER_MAX_WINDOW:  # also sample the masked-encoder range at full density
        lens += list(rng.integers(60, MASKED_ENCODER_MAX_WINDOW + 1, size=n_windows))
    wins = []
    for n in lens:
        w = rng.integers(1, 6, size=int(n))
        w[rng.integers(0, len(w), size=max(1, len(w) // 50))] = 5  # N
        w[rng.integers(0, len(w))] = 0  # pad token inside a contig
        wins.append(w)
    if any(len(w) + 2 * gap > max_len for w in wins):
        raise ValueError(f"masked encoder check: a window + 2 * gap exceeds max_len {max_len}")
    plain_rows = {}

    def plain(j):
        if j not in plain_rows:
            plain_rows[j] = run(ctxs[0][1], wins[j])
        return plain_rows[j]

    same = total = 0
    # Full buffers (as many windows as fit), then short ones: the C++ packs whatever a unit holds, so a packed
    # enqueue can be any length (TensorRT may pick a different tactic per shape -> different rounding).
    for cap in (None, 1, 2, 8):
        i = 0
        n_wins = len(wins) if cap is None else min(len(wins), 64 * cap)
        while i < n_wins:
            buf, offs, tot = [np.full(gap, MASK_SENTINEL)], [], gap
            while i < n_wins and tot + len(wins[i]) + gap <= max_len and (cap is None or len(offs) < cap):
                offs.append((tot, i))
                buf += [wins[i], np.full(gap, MASK_SENTINEL)]
                tot += len(wins[i]) + gap
                i += 1
            y = run(ctxs[1][1], np.concatenate(buf))
            for o, j in offs:
                same += int((y[o : o + len(wins[j])] == plain(j)).all(dim=1).sum())
                total += len(wins[j])
    return same, total


def engine_max_len(engine_path, tensor="x_tokens"):
    """The longest input (profile max of dim 1) a contig-encoder engine accepts."""
    import tensorrt as trt

    with open(engine_path, "rb") as f:
        e = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
    return int(e.get_tensor_profile_shape(tensor, 0)[2][1])


def build_masked_encoder(model, engine_path, plain_engine, precision, workspace_gb, verbose=False, tries=8):
    """Build the segment-masked encoder engine and keep it only if it reproduces ``plain_engine`` bit for bit
    (TensorRT picks tactics per build, by timing; a different fp16 tactic would change rounding: 8 tries,
    since a narrow tower can need several builds to match). Returns the sidecar
    entry ``{"encoder_masked": {...}}``, or ``{}`` (C++ keeps the per-window path)."""
    from gene_finder.inference.export.export_single_pass import masked_encoder_gap

    gap = masked_encoder_gap(model)
    # every packed window is checked against the plain encoder on its own, so none may exceed the plain engine's
    # input (its tile; with a smaller tile every check would fail): longer windows take the tiled plain path
    max_window = min(masked_max_window(model), engine_max_len(plain_engine))
    max_len = masked_max_len(model)
    hwc8 = model.tower_dim % 8 == 0  # the plain encoder's output layout (encoder_io)
    onnx_path = str(Path(engine_path).with_suffix(".onnx"))
    export_masked_encoder_onnx(model, onnx_path, max_len, hwc8=hwc8)
    try:
        for t in range(tries):
            build_encoder_engine(
                onnx_path,
                engine_path,
                max_len,
                precision,
                workspace_gb,
                verbose=verbose,
                fp16_out=True,
                hwc8=hwc8,
            )
            same, total = check_masked_encoder(
                plain_engine, engine_path, model.tower_dim, gap, max_len, max_window=max_window
            )
            logger.info(
                "  masked encoder (build %d): %d / %d rows bit-identical to the plain encoder", t + 1, same, total
            )
            if same == total:
                return {
                    "encoder_masked": {
                        "engine": Path(engine_path).name,
                        "sentinel": MASK_SENTINEL,
                        "gap": gap,
                        "max_window": max_window,
                        "bit_identical_rows": total,
                    }
                }
        logger.warning("  masked encoder is not bit-identical to the plain encoder; not used")
        os.remove(engine_path)
        return {}
    finally:
        if os.path.exists(onnx_path):
            os.remove(onnx_path)


def export_fused_fusion_onnx(model, path, batch):
    """Fused-upstream fusion ONNX: takes ``up_preproj`` [B, H*C] (the C++ gather+attn-pool
    kernel's output) instead of ``fu``+``m_up``, so only head_proj + head run here. The start
    tower is unchanged. Requires the upstream tower."""
    from gene_finder.inference.export.export_single_pass import SinglePassFusionFusedUp

    fusion = SinglePassFusionFusedUp(model).eval()
    C, H = model.tower_dim, model.pools["up"].num_heads
    head, nf = model.orf_head_bp, model.n_features
    args, names = [torch.randn(batch, H * C)], ["up_preproj"]
    if "start" in model.towers:
        args.append(torch.randint(0, 6, (batch, head), dtype=torch.long))
        names.append("x_start")
    if nf > 0:
        args.append(torch.randn(batch, nf))
        names.append("fv")
    dyn = {k: {0: "batch"} for k in names + ["logits"]}
    torch.onnx.export(
        fusion,
        tuple(args),
        path,
        input_names=names,
        output_names=["logits"],
        dynamic_axes=dyn,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    logger.info("  fused-up fusion ONNX -> %s (inputs: %s)", path, names)
    return C, H


def dump_pool_constants(model, path):
    """Write the upstream attention-pool constants the C++ fused kernel needs, as a flat
    little-endian binary: int32 header [magic, H, C, up_w] then float32 W_attn[H*C],
    b_attn[H], pos_enc[up_w*C]. head_proj stays in the engine, so it is NOT dumped."""
    import numpy as np

    pool, pos = model.pools["up"], model.pos["up"]
    H, C, up_w = pool.num_heads, model.tower_dim, model.upstream_bp
    W_attn = pool.attention.weight.detach().cpu().numpy().astype("<f4")  # [H, C]
    b_attn = pool.attention.bias.detach().cpu().numpy().astype("<f4")  # [H]
    pos_enc = pos.pos_embed.detach().cpu().numpy()[0].astype("<f4")  # [up_w, C]
    with open(path, "wb") as f:
        np.array([0x46555001, H, C, up_w], dtype="<i4").tofile(f)  # 'FUP\x01'
        W_attn.tofile(f)
        b_attn.tofile(f)
        pos_enc.tofile(f)
    logger.info("  pool constants -> %s (H=%d C=%d up_w=%d)", path, H, C, up_w)


def export_fusion_onnx(model, path, batch):
    fusion = SinglePassFusion(model).eval()
    C = model.tower_dim
    up, head, nf = model.upstream_bp, model.orf_head_bp, model.n_features
    # Input order: fu, m_up, [x_start], [fv]  (matches SinglePassFusion.forward)
    args, names = [torch.randn(batch, up, C), torch.rand(batch, up)], ["fu", "m_up"]
    if "start" in model.towers:
        args.append(torch.randint(0, 6, (batch, head), dtype=torch.long))
        names.append("x_start")
    if nf > 0:
        args.append(torch.randn(batch, nf))
        names.append("fv")
    args = tuple(args)
    torch.onnx.export(
        fusion,
        args,
        path,
        input_names=names,
        output_names=["logits"],
        dynamic_axes={k: {0: "batch"} for k in names + ["logits"]},
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    logger.info("  fusion ONNX -> %s", path)
    return C


def encoder_io(model, precision):
    """(fused, fp16_out, hwc8) for a single-pass export.

    The fused upstream pool (C++ kernel over an fp16 contig map) is used for every fp16/bf16 export; fp32 exports
    build the exact unfused path. On the fused path the encoder emits the fp16 map directly, in HWC8 layout when
    C % 8 == 0.
    """
    fused = precision in ("fp16", "bf16")
    return fused, fused, fused and model.tower_dim % 8 == 0


def export_single_pass(
    model,
    model_name,
    score_threshold,
    output,
    checkpoint_name,
    *,
    tile=16384,
    fusion_batch=2048,
    precision="fp16",
    workspace=4,
    keep_onnx=False,
    verbose=False,
    length_threshold_bins=None,
    length_threshold_bins_gbm=None,
    reranker_bin=None,
    gbm_tuning=None,
    verify_cpp=True,
    dgf_infer=None,
    masked_encoder=True,
    fused_encoder=True,
):
    """Build the 2-engine single-pass backend + ``.singlepass.json`` sidecar from an
    already-loaded model. Called by :func:`main`.

    ``output`` is a base path; writes ``<base>.encoder.engine``, ``<base>.fusion.engine``,
    ``<base>.singlepass.json``.

    ``tile=16384``: the encoder is conv-compute-bound, and a larger tile means fewer, bigger
    conv launches. The output does not depend on the tile (halo-tiling is exact) up to fp16
    kernel selection.
    """
    if "up" not in model.towers:
        raise ValueError("the TensorRT backend needs the upstream tower (the contig map it amortizes)")
    halo = model.halo
    step = tile - 2 * halo
    if step <= 0:
        raise ValueError(f"tile ({tile}) must exceed 2*halo ({2 * halo}).")

    model = fuse_bn_recursively(model.eval())
    # Build into a staging dir beside the output and move the files into place only after the fidelity
    # check passes: a failed (or crashed) export must never leave engines that dgf_infer would load, nor
    # overwrite a working deployment at the same path.
    final = Path(output)
    final.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{final.name}.staging-", dir=final.parent))
    try:
        return _export_single_pass_staged(
            model,
            model_name,
            score_threshold,
            final,
            stage / final.name,
            checkpoint_name,
            halo=halo,
            step=step,
            tile=tile,
            fusion_batch=fusion_batch,
            precision=precision,
            workspace=workspace,
            keep_onnx=keep_onnx,
            verbose=verbose,
            length_threshold_bins=length_threshold_bins,
            length_threshold_bins_gbm=length_threshold_bins_gbm,
            reranker_bin=reranker_bin,
            gbm_tuning=gbm_tuning,
            verify_cpp=verify_cpp,
            dgf_infer=dgf_infer,
            masked_encoder=masked_encoder,
            fused_encoder=fused_encoder,
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _export_single_pass_staged(
    model,
    model_name,
    score_threshold,
    final,
    out,
    checkpoint_name,
    *,
    halo,
    step,
    tile,
    fusion_batch,
    precision,
    workspace,
    keep_onnx,
    verbose,
    length_threshold_bins,
    length_threshold_bins_gbm,
    reranker_bin,
    verify_cpp,
    dgf_infer,
    masked_encoder=True,
    gbm_tuning=None,
    fused_encoder=True,
):
    """:func:`export_single_pass` body: writes every file under the staging base ``out``, verifies, then
    moves them to the same names under ``final``. Returns the final engine paths."""
    enc_onnx, fus_onnx = str(out.with_suffix(".encoder.onnx")), str(out.with_suffix(".fusion.onnx"))
    enc_engine, fus_engine = str(out.with_suffix(".encoder.engine")), str(out.with_suffix(".fusion.engine"))

    logger.info(
        "Exporting single-pass model '%s' (halo=%d, tile=%d, step=%d, nf=%d)",
        model_name,
        halo,
        tile,
        step,
        model.n_features,
    )
    do_fused, enc_fp16_out, enc_hwc8 = encoder_io(model, precision)
    export_encoder_onnx(model, enc_onnx, tile, hwc8=enc_hwc8)
    build_encoder_engine(
        enc_onnx, enc_engine, tile, precision, workspace, verbose=verbose, fp16_out=enc_fp16_out, hwc8=enc_hwc8
    )
    masked_meta = {}
    if masked_encoder and masked_encoder_supported(model, enc_fp16_out, enc_hwc8):
        masked_meta = build_masked_encoder(
            model,
            str(out.with_suffix(".encoder_masked.engine")),
            enc_engine,
            precision,
            workspace,
            verbose=verbose,
        )

    # Fused narrow encoder: the C++ kernel replaces the encoder engines for C = 4 / 8 towers (fp32; checked by the
    # fidelity check below like the engines).
    fused_enc_meta = {}
    if fused_encoder and fused_encoder_supported(model):
        fused_enc_meta = write_fused_encoder(model, str(out.with_suffix(".encoder_fused.bin")))

    C = model.tower_dim
    fused_meta = {}
    if do_fused:
        # Upstream gather + pos-add + attention pool run in the C++ kernel; the fusion engine consumes
        # up_preproj [B, H*C]. Writes <base>.pool.bin (attn/pos constants the kernel needs).
        with trt_safe_attention_pooling():
            export_fused_fusion_onnx(model, fus_onnx, fusion_batch)
        build_tensorrt_engine(
            fus_onnx,
            fus_engine,
            fusion_batch,
            precision,
            workspace,
            verbose=verbose,
            fp16_io_inputs=["up_preproj"],
        )
        pool_bin = str(out.with_suffix(".pool.bin"))
        dump_pool_constants(model, pool_bin)
        fused_meta = {
            "fused_up_pool": True,
            "pool_heads": model.pools["up"].num_heads,
            "pool_const": Path(pool_bin).name,
            "amortized_pool": True,
        }
    else:
        with trt_safe_attention_pooling():
            C = export_fusion_onnx(model, fus_onnx, fusion_batch)
        build_tensorrt_engine(
            fus_onnx,
            fus_engine,
            fusion_batch,
            precision,
            workspace,
            verbose=verbose,
        )

    from gene_finder.model import _coding_output_len

    sidecar = {
        "version": 1,
        "model_name": model_name,
        "kind": "single_pass",
        "geometry": {
            "halo": halo,
            "tile": tile,
            "step": step,
            "upstream_bp": model.upstream_bp,
            "downstream_bp": 0,
            "orf_head_bp": model.orf_head_bp,
            "orf_tail_bp": 0,
            "coding_start_len": _coding_output_len(model.orf_head_bp, 3),
            "coding_end_len": 0,
            "tower_dim": C,
            "n_features": model.n_features,
            "use_up": 1,
            "use_start": int("start" in model.towers),
            "use_end": 0,
            "use_downstream": 0,
        },
        "engines": {"encoder": Path(enc_engine).name, "fusion": Path(fus_engine).name},
        "fusion_batch": fusion_batch,
        "score_threshold": score_threshold,
        "export_config": {"precision": precision, "checkpoint": checkpoint_name},
        **({"length_threshold_bins": length_threshold_bins} if length_threshold_bins else {}),
        **({"length_threshold_bins_gbm": length_threshold_bins_gbm} if length_threshold_bins_gbm else {}),
        **({"reranker": os.path.abspath(reranker_bin)} if reranker_bin else {}),
        # the rule the GBM bins were tuned under (<ckpt stem>.thresholds.json gbm_tuning); the C++ pipeline warns when
        # its auto_gbm / auto_gbm_min_len differs
        **({"gbm_tuning": gbm_tuning} if gbm_tuning and length_threshold_bins_gbm else {}),
        **fused_meta,
        **masked_meta,
        **fused_enc_meta,
        # Fused fusion network (concat-head up + start models with the fused up pool): the C++ kernel replaces the
        # fusion engine (fp32; checked by the fidelity check below like the engines).
        **(
            write_fused_head(model, str(out.with_suffix(".head_fused.bin")))
            if fused_encoder and fused_meta.get("fused_up_pool") and fused_head_supported(model)
            else {}
        ),
    }
    sidecar_path = str(out.with_suffix(".singlepass.json"))
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f, indent=2)
    logger.info("  sidecar -> %s", final.with_suffix(".singlepass.json"))

    # Fidelity check (default on): per-candidate scores of the new engines vs the PyTorch model (fp32) on a
    # synthetic genome, through dgf_infer in a subprocess. A failing engine is not deployable -> exit 1.
    if verify_cpp:
        if dgf_infer and os.path.exists(dgf_infer):
            from gene_finder.inference.export.cpp_fidelity import check_engine

            fid = check_engine(sidecar_path, model.to("cuda"), dgf_infer, precision=precision)
            sidecar["cpp_fidelity"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in fid.items()}
            with open(sidecar_path, "w") as f:
                json.dump(sidecar, f, indent=2)
            logger.info(
                "  fidelity vs PyTorch fp32: corr %.6f, mean|d| %.2e, max|d| %.2e, flips@0.5 %d / %d -> %s",
                fid["corr"],
                fid["mean_abs"],
                fid["max_abs"],
                fid["flips_at_0.5"],
                fid["n"],
                "OK" if fid["ok"] else "FAIL",
            )
            if not fid["ok"]:
                logger.error("  The engine does not reproduce the model - do not deploy it (see cpp_fidelity).")
                sys.exit(1)
        else:
            logger.warning("  fidelity check skipped: dgf_infer not found at %s (--dgf-infer)", dgf_infer)

    # Verified (or verification skipped): move the staged files into place, the sidecar last so a reader
    # never sees a sidecar pointing at engines that are not there yet.
    staged = sorted(out.parent.iterdir(), key=lambda q: q.name.endswith(".singlepass.json"))
    for q in staged:
        if q.suffix == ".onnx" and not keep_onnx:
            continue
        os.replace(q, final.parent / q.name)
    enc_engine, fus_engine = str(final.with_suffix(".encoder.engine")), str(final.with_suffix(".fusion.engine"))
    logger.info("Single-pass export complete: %s, %s", enc_engine, fus_engine)
    return enc_engine, fus_engine


def main(argv=None):
    args = parse_args(argv)
    if args.timing_iterations is not None:
        if args.timing_iterations < 1:
            raise SystemExit("Error: --timing-iterations must be >= 1")
        os.environ[TIMING_ENV] = str(args.timing_iterations)
    configure_logging(logging.DEBUG if args.verbose else logging.INFO)

    # The checkpoint is read once: the shared loader builds the model from the already-loaded dict.
    ckpt = load_checkpoint(args.checkpoint)
    model_name = ckpt.get("config", {}).get("model", {}).get("name", "GeneModel")
    model = load_model(args.checkpoint, device="cpu", model_name=model_name, ckpt=ckpt)
    del ckpt

    # The sidecar's scalar score threshold: predict's default (only used when length-bin thresholds are off).
    from gene_finder.inference.pipeline import DEFAULT_SCORE_THRESHOLD

    # Per-model tuned length thresholds: explicit --thresholds, else the <ckpt stem>.thresholds.json sidecar
    # (written by `gene-finder tune-reranker`), so the exported engine deploys at its tuned F1.
    from gene_finder.inference.thresholds_sidecar import (
        load_gbm_tuning_rule,
        load_length_threshold_bins,
        thresholds_sidecar_path,
    )

    thr_path = args.thresholds or thresholds_sidecar_path(args.checkpoint)
    length_threshold_bins = length_threshold_bins_gbm = gbm_tuning = None
    if os.path.exists(thr_path):
        length_threshold_bins = load_length_threshold_bins(thr_path)
        length_threshold_bins_gbm = load_length_threshold_bins(thr_path, gbm=True)
        gbm_tuning = load_gbm_tuning_rule(thr_path)
        logger.info("Embedding tuned length thresholds from %s", thr_path)
    # Coding-potential re-ranker: embed the sidecar path (the GBM-tuned bins are embedded above) so the C++
    # from_engine auto-enables it (mirrors GenePredictionPipeline._load_reranker).
    from gene_finder.inference.reranker import reranker_sidecar_path

    rr_bin = reranker_sidecar_path(args.checkpoint)
    reranker_bin = rr_bin if os.path.exists(rr_bin) else None
    if reranker_bin:
        logger.info("Embedding coding re-ranker sidecar %s", reranker_bin)
    export_single_pass(
        model,
        model_name,
        DEFAULT_SCORE_THRESHOLD,
        args.output,
        str(Path(args.checkpoint).name),
        tile=args.tile,
        fusion_batch=args.batch_size,
        precision=args.precision,
        workspace=args.workspace,
        verbose=args.verbose,
        length_threshold_bins=length_threshold_bins,
        length_threshold_bins_gbm=length_threshold_bins_gbm,
        reranker_bin=reranker_bin,
        gbm_tuning=gbm_tuning,
        verify_cpp=args.verify_cpp,
        dgf_infer=args.dgf_infer,
        masked_encoder=args.masked_encoder,
        fused_encoder=args.fused_encoder,
        keep_onnx=args.keep_onnx,
    )
    logger.info("Export complete: <output>.encoder.engine / .fusion.engine / .singlepass.json")


if __name__ == "__main__":
    main()
