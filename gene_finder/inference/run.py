"""CLI for running gene prediction inference on FASTA files or directories."""

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import asdict
from functools import partial

from gene_finder import __version__
from gene_finder.cli_common import (
    GENETIC_CODES,
    add_model_or_ckpt,
    device_name,
    expert,
    finish,
    genetic_code,
    output_dir,
    removed_option,
)
from gene_finder.preprocess.fasta import FASTA_EXTS, with_gz

from .inference_config import InferenceConfig
from .parquet_schema import TABLE_COLUMN
from .progress import MODES as PROGRESS_MODES

# torch / CuPy / pandas (via .pipeline) are imported inside main(), so `predict --help` stays fast.

logger = logging.getLogger(__name__)

FASTA_EXTENSIONS = with_gz(FASTA_EXTS)

# Output formats --out-format accepts, in the order they are written.
OUT_FORMATS = ("parquet", "csv", "tsv", "gff3", "bed", "faa", "ffn")


def parse_out_formats(value: str) -> list:
    """Parse --out-format into an ordered, de-duplicated list. Accepts one name, a comma-separated
    list, or 'all'. Raises ValueError naming the offender so argparse can report it."""
    if value.strip().lower() == "all":
        return list(OUT_FORMATS)
    names, seen = [], set()
    for raw in value.split(","):
        name = raw.strip().lower()
        if not name:
            continue
        if name not in OUT_FORMATS:
            raise ValueError(f"invalid output format {name!r} (choose from {', '.join(OUT_FORMATS)}, or 'all')")
        if name not in seen:
            seen.add(name)
            names.append(name)
    if not names:
        raise ValueError("--out-format is empty")
    return names


def _filter_cfg_keys(d: dict) -> dict:
    """Coerce a few types; reject unknown keys so config typos fail loudly."""
    valid = set(InferenceConfig.__dataclass_fields__.keys())
    unknown = [k for k in d if k not in valid]
    if unknown:
        raise ValueError(f"Unknown InferenceConfig keys in JSON: {unknown!r}. " f"Valid keys: {sorted(valid)}")
    out = {}
    for k, v in d.items():
        if k == "orf_valid_length" and isinstance(v, (list, tuple)) and len(v) == 2:
            v = (int(v[0]), int(v[1]))
        out[k] = v
    return out


def _read_json(path: str):
    path = os.path.expanduser(os.path.expandvars(path))
    with open(path, "r") as f:
        return json.load(f)


def _load_json_overrides(path: str) -> dict:
    data = _read_json(path)
    # allow either flat or {"inference_config": {...}}
    if isinstance(data, dict) and "inference_config" in data and isinstance(data["inference_config"], dict):
        data = data["inference_config"]
    if not isinstance(data, dict):
        raise ValueError("Config JSON must be an object or have an 'inference_config' object.")
    return _filter_cfg_keys(data)


def _fasta_stem(file_name: str) -> str:
    """Input-file stem for pooled per-gene FASTA ids: the base name minus its FASTA extension."""
    lower = file_name.lower()
    for ext in sorted(FASTA_EXTENSIONS, key=len, reverse=True):
        if lower.endswith(ext):
            return file_name[: -len(ext)]
    return os.path.splitext(file_name)[0]


def _resolve_fasta_paths(path: str) -> list[str]:
    """Resolve a path to a list of FASTA files.

    Accepts a single file or a directory (non-recursive).
    """
    if os.path.isfile(path):
        return [path]
    if os.path.isdir(path):
        files = sorted(
            f
            for f in (os.path.join(path, name) for name in os.listdir(path))
            if os.path.isfile(f) and f.lower().endswith(FASTA_EXTENSIONS)
        )
        if not files:
            raise SystemExit(f"Error: no FASTA files found in directory: {path}")
        return files
    raise SystemExit(f"Error: path does not exist: {path}")


def _length_bins(value: str) -> list:
    """``--length-bins``: the JSON list of ``[max_length, threshold]`` pairs, checked."""
    from gene_finder.inference.post_processing.bins import validate_length_bins

    try:
        bins = [tuple(b) for b in json.loads(value)]
        validate_length_bins(bins)
    except (ValueError, TypeError) as e:  # json.JSONDecodeError is a ValueError
        raise argparse.ArgumentTypeError(f"{e} (expected JSON like '[[300, 0.6], [null, 0.4]]')")
    return bins


class _Reranker(argparse.Action):
    """``--reranker auto|all|off``: one name for the two settings the run keeps for the coding-potential GBM.

    Every value sets both, so the option says what it says whatever the config file holds, and the last one wins.
    """

    def __call__(self, parser, namespace, value, option_string=None):
        setattr(namespace, self.dest, value)
        namespace.gbm_reranker_enabled = value != "off"
        if value != "off":  # which contigs: every one, or those at least --reranker-min-len bp
            namespace.auto_gbm = value == "auto"


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder predict`` argument parser.

    The options are grouped as they are used: the model and the machine, the output, the genetic code, which genes
    are called, the expert knobs that change how candidates compete, and what the run prints.
    """
    p = argparse.ArgumentParser(
        prog="gene-finder predict",
        description="Run gene prediction inference on a FASTA file or a directory of FASTA files.",
    )
    p.add_argument("fasta", help="Path to a FASTA file or directory of FASTA files.")

    # ---- the model and the machine ----
    machine = p.add_argument_group("the model and the machine")
    machine.add_argument(
        "-c",
        "--config",
        dest="config_json",
        metavar="PATH",
        help="Path to JSON with InferenceConfig overrides (keys match dataclass fields).",
    )
    add_model_or_ckpt(
        machine,
        suppress_defaults=True,
        ckpt_help="Path to the model checkpoint (.pt); default: the bundled default model (lean_cl1_edge). The "
        "re-ranker next to it is auto-loaded (<ckpt stem>.reranker.bin). The checkpoint is read with "
        "torch.load(weights_only=True) (tensors and plain containers only).",
    )
    machine.add_argument(
        "--device",
        type=device_name,
        default=argparse.SUPPRESS,
        help="Where to score: cpu, or a GPU as cuda:0 or 0. Default: a GPU when there is one, else the CPU.",
    )
    machine.add_argument(
        "--backend",
        choices=["auto", "cpp", "python"],
        default="auto",
        help="What scores the genomes: 'auto' (default) the deployed C++ engine, else PyTorch on the GPU, else "
        "the CPU; 'cpp' or 'python' forces one ('cpp' exits with the reason when the engine cannot run). The same "
        "calls and the same files either way. The run's first line says which it used, and why not the engine.",
    )
    machine.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default=argparse.SUPPRESS,
        help="Autocast precision for inference (default: fp16).",
    )
    machine.add_argument(
        "--batch-size",
        type=int,
        metavar="N",
        default=argparse.SUPPRESS,
        help="ORFs per start-tower forward pass (default: 2048).",
    )

    # ---- output ----
    out = p.add_argument_group("output")
    out.add_argument(
        "-o",
        "--output-dir",
        metavar="DIR",
        default="predictions",
        help="Directory to write outputs (default: predictions).",
    )
    out.add_argument(
        "--out-format",
        metavar="FMT",
        default="gff3",
        help=f"Output format(s) (default: gff3): {', '.join(OUT_FORMATS)}, comma-separated, or 'all'. 'faa' is "
        "the translated proteins and 'ffn' the nucleotide CDSs. Several formats are written from one scoring "
        "pass, so they describe the same calls. 'parquet' needs pyarrow (the [parquet] extra).",
    )
    out.add_argument("--faa", action="store_true", help="Also write the proteins, predictions.faa.")
    out.add_argument("--ffn", action="store_true", help="Also write the nucleotide CDSs, predictions.ffn.")
    out.add_argument(
        "--coords",
        choices=["closed", "half-open"],
        default="closed",
        help="Coordinate convention for CSV/TSV/Parquet start/stop: 'closed' = 1-based inclusive "
        "(default, matches GFF3), 'half-open' = 0-based [start, stop). GFF3 is always 1-based "
        "closed and BED always 0-based half-open regardless of this flag.",
    )
    out.add_argument(
        "--per-genome",
        action="store_true",
        help="One result directory per input FASTA, named after the file, instead of one set of files for all of "
        "them. The model is still loaded once.",
    )
    out.add_argument(
        "--run-summary",
        action="store_true",
        help="Also write run_summary.json and run_summary.tsv to the output directory: one row per input file "
        "(contigs, bp, genes, partial genes, genetic code, seconds, contigs per table) and the run's totals.",
    )
    out.add_argument("--report", action="store_true", help="Also write report.html (summary plots of the run).")
    out.add_argument(
        "--export-graphs",
        action="store_true",
        help="Also write report.html and save each of its figures as a separate PNG under figures/.",
    )

    # ---- the genetic code ----
    code = p.add_argument_group("the genetic code")
    code.add_argument(
        "--genetic-code",
        type=genetic_code,
        choices=GENETIC_CODES,
        default=argparse.SUPPRESS,
        help=(
            "NCBI translation table to use for ORF extraction. "
            "'contig' (default) picks one table per file from the sequence (gene_finder.codon_table), and gives a "
            "contig its own where its evidence is strong; 'file' keeps the file's table for every contig; pin to 11/4/15/25 to skip classification."
        ),
    )
    code.add_argument(
        "--two-table-scoring",
        dest="two_table_scoring",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "With --genetic-code contig: score the contigs whose table is unclear under tables 11 and 4 and keep the "
            "better one (finds more short recoded contigs, with some false ones; default off)."
        ),
    )

    # ---- which genes are called ----
    calls = p.add_argument_group("which genes are called")
    calls.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Single score threshold for calling a gene (0-1). Replaces the default per-length-bin thresholds "
        "(the model's tuned <ckpt stem>.thresholds.json), so it changes the call set. Default: the length-bin "
        "thresholds.",
    )
    _lo, _hi = InferenceConfig.orf_valid_length
    calls.add_argument(
        "--orf-min",
        type=int,
        metavar="BP",
        default=argparse.SUPPRESS,
        help=f"Minimum ORF length in bp (default: {_lo}).",
    )
    calls.add_argument(
        "--orf-max",
        type=int,
        metavar="BP",
        default=argparse.SUPPRESS,
        help=f"Maximum ORF length in bp (default: {_hi}).",
    )
    calls.add_argument(
        "--partial-genes",
        dest="partial_genes",
        action=argparse.BooleanOptionalAction,
        default=argparse.SUPPRESS,
        help=(
            "Also call genes cut by a contig end (5'-open, 3'-open, both open) with the model's partial-gene "
            "assets (<ckpt stem>.partial/): a 'partial' column and GFF3 partial=XY. On by default, and off with "
            "a warning naming the reason when the model has no assets, or the run moves a setting they were not "
            "fitted under (an error when --partial-genes was asked for). --no-partial-genes calls complete genes "
            "only."
        ),
    )
    calls.add_argument(
        "--partial-genes-bundle",
        dest="partial_genes_bundle",
        metavar="PATH",
        default=argparse.SUPPRESS,
        help="Partial-gene assets: a v3_bundle.json or its directory (default: <ckpt stem>.partial/). Turns "
        "--partial-genes on.",
    )

    calls.add_argument(
        "--reranker",
        choices=["auto", "all", "off"],
        action=_Reranker,
        default=argparse.SUPPRESS,
        help="Where the coding-potential re-ranker runs: 'auto' (default) on contigs at least --reranker-min-len "
        "bp, where it helps and short fragments do not suffer; 'all' on every contig; 'off' nowhere. It needs a "
        "<ckpt stem>.reranker.bin sidecar, so 'auto' without one is already 'off'.",
    )
    calls.add_argument(
        "--reranker-model",
        dest="gbm_reranker_path",
        metavar="PATH",
        default=argparse.SUPPRESS,
        help="Path to a re-ranker sidecar, a .reranker.bin file (else the one next to --ckpt).",
    )
    calls.add_argument(
        "--reranker-min-len",
        dest="auto_gbm_min_len",
        type=int,
        metavar="BP",
        default=argparse.SUPPRESS,
        help="Contig length from which --reranker auto runs it (default: 100000).",
    )

    # Gone in 0.3.0. Each says what to use instead, so a command line from an older release is not a guessing game.
    removed_option(p, "--no-gbm", instead="--reranker off")
    removed_option(p, "--no-auto-gbm", instead="--reranker all")
    removed_option(p, "--gbm-model", instead="--reranker-model")
    removed_option(p, "--auto-gbm-min-len", instead="--reranker-min-len")

    # ---- the knobs an ablation moves: listed by --help-all, and keys of the -c config ----
    knobs = p.add_argument_group("expert: how candidates compete (also keys of -c)")

    def knob(*flags, **kw):
        expert(knobs.add_argument(*flags, default=argparse.SUPPRESS, **kw))

    knob("--wis", dest="wis_enabled", action="store_true",
         help="Resolve overlapping calls over the whole contig, by weighted interval scheduling (on by default).")  # fmt: skip
    knob("--no-wis", dest="wis_enabled", action="store_false", help="Keep overlapping calls.")
    knob("--overlap-budget", dest="wis_overlap_budget", type=int, metavar="BP",
         help="Overlap allowed between two kept calls (default: 60).")  # fmt: skip
    knob("--wis-weight", dest="wis_weight_fn", choices=["score_x_length", "score", "length"],
         help="What a call weighs when overlaps are resolved (default: score_x_length).")  # fmt: skip
    knob("--wis-per-strand", dest="wis_cross_strand", action="store_false",
         help="Resolve overlaps within each strand instead of across both.")  # fmt: skip
    knob("--keep-argmax-with-wis", dest="keep_argmax_with_wis", action="store_true",
         help="Keep only the best start of each stop before overlaps are resolved (on by default).")  # fmt: skip
    knob("--no-keep-argmax-with-wis", dest="keep_argmax_with_wis", action="store_false",
         help="Resolve overlaps over every start of a stop. Ignored when a re-ranker is loaded.")  # fmt: skip
    knob("--length-threshold", dest="length_threshold_enabled", action="store_true",
         help="Score thresholds per ORF-length bin (on by default). An error together with --threshold.")  # fmt: skip
    knob("--no-length-threshold", dest="length_threshold_enabled", action="store_false",
         help="One threshold for every length instead of the length bins.")  # fmt: skip
    knob("--length-bins", dest="length_threshold_bins", type=_length_bins, metavar="JSON",
         help="The length bins as [max_length, threshold] pairs, the last max_length null: "
         "'[[300, 0.6], [null, 0.4]]' (default: the model's <ckpt stem>.thresholds.json).")  # fmt: skip
    knob("--top-k-per-stop-frame", dest="top_k_per_stop_frame", type=int, metavar="K",
         help="Score only the K longest ORFs of each stop (default: 0, all of them).")  # fmt: skip
    knob("--no-tensor-cores", dest="use_tensor_cores", action="store_false",
         help="Turn TF32 tensor-core matmuls off on the GPU (on by default).")  # fmt: skip

    # ---- what the run prints ----
    say = p.add_argument_group("what the run prints")
    say.add_argument(
        "--progress",
        choices=PROGRESS_MODES,
        default="fudge",
        help="Progress display: 'fudge' (default) Fudge, the DeepGeneFinder dog, walks along the bar; 'normal' the "
        "bar alone; 'blank' no bar (the start and end lines only). Not on a terminal (a log file, a pipe, a cluster "
        "job) it is 'blank'.",
    )
    loudness = say.add_mutually_exclusive_group()
    loudness.add_argument(
        "-q", "--quiet", action="store_true", help="Print only warnings and errors: no progress, no summary."
    )
    loudness.add_argument(
        "-v", "--verbose", action="store_true", help="Also print the detailed log (each file, each stage, each output)."
    )

    return finish(p)


def _as_typed(message: str, parser: argparse.ArgumentParser | None, args: argparse.Namespace | None) -> str:
    """Name a bad setting as the reader wrote it: the flag when the command line set it, else the ``-c`` key.

    ``InferenceConfig`` knows only its own field names, and ``batch_size`` is what a config file holds; someone who
    typed ``--batch-size 0`` should be told about ``--batch-size``.
    """
    key = message.split(" ", 1)[0]
    if parser is None or args is None or key not in vars(args):  # the options default to SUPPRESS: set = given
        return message
    flag = next((f for a in parser._actions if a.dest == key for f in a.option_strings if f.startswith("--")), None)
    return f"{flag}{message[len(key) :]}" if flag else message


def check_settings(
    cfg_kwargs: dict, parser: argparse.ArgumentParser | None = None, args: argparse.Namespace | None = None
) -> None:
    """Exit with one line when a setting is invalid. A placeholder device keeps the check from loading PyTorch."""
    try:
        InferenceConfig(**{"device": "cpu", **cfg_kwargs})
    except (TypeError, ValueError) as e:
        raise SystemExit(f"Error: {_as_typed(str(e), parser, args)}")


def _refuse_void_options(p: argparse.ArgumentParser, given: dict) -> None:
    """An option that another one on the same command line switches off would be dropped without a word."""
    reranker = given.get("reranker")
    for dest, flag, void_with in (
        ("gbm_reranker_path", "--reranker-model", ("off",)),
        ("auto_gbm_min_len", "--reranker-min-len", ("off", "all")),
    ):
        if dest in given and reranker in void_with:
            p.error(f"{flag} has no effect with --reranker {reranker}; drop one")
    if "length_threshold_bins" in given:
        if given.get("threshold") is not None:
            p.error("--length-bins has no effect with --threshold, one score for every length; drop one")
        if given.get("length_threshold_enabled") is False:
            p.error("--length-bins has no effect with --no-length-threshold; drop one")


def resolve_cfg_kwargs(p: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    """``InferenceConfig`` keywords from ``--config`` JSON overridden by the CLI flags actually passed, with predict's
    threshold rule (a scalar ``--threshold`` selects the scalar regime; with ``--length-threshold`` it is an error)
    and lone-ORF-bound rule (the other bound keeps its default). Without a checkpoint, the default model."""
    args_dict = vars(args)
    _refuse_void_options(p, args_dict)
    # Start with JSON overrides (if any)
    cfg_kwargs = {}
    if "config_json" in args_dict and args.config_json:
        try:
            cfg_kwargs.update(_load_json_overrides(args.config_json))
        except (OSError, ValueError) as e:  # missing / unreadable file, bad JSON (a ValueError), unknown keys
            raise SystemExit(f"Error: --config {args.config_json}: {e}")

    # Then apply any CLI flags that were explicitly passed
    def set_if_present(dest_key, arg_key, transform=lambda x: x):
        if arg_key in args_dict:
            cfg_kwargs[dest_key] = transform(args_dict[arg_key])

    # Map CLI -> InferenceConfig
    set_if_present("ckpt_path", "ckpt")
    if "model" in args_dict:  # a shipped model by name (exclusive with --ckpt)
        from gene_finder.utils.default_paths import model_ckpt

        try:
            cfg_kwargs["ckpt_path"] = model_ckpt(args_dict["model"])
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"Error: --model: {e}")
    set_if_present("device", "device")
    set_if_present("precision", "precision")
    set_if_present("use_tensor_cores", "use_tensor_cores")
    set_if_present("batch_size", "batch_size")
    set_if_present("top_k_per_stop_frame", "top_k_per_stop_frame")
    set_if_present("genetic_code", "genetic_code")
    set_if_present("two_table_scoring", "two_table_scoring")
    set_if_present("partial_genes", "partial_genes")
    set_if_present("partial_genes_bundle", "partial_genes_bundle")
    if "partial_genes" not in args_dict:  # naming the assets asks for partial genes; else on where the run allows it
        if "partial_genes_bundle" in args_dict:
            cfg_kwargs["partial_genes"] = True
        else:
            named = True if cfg_kwargs.get("partial_genes_bundle") else None
            if cfg_kwargs.get("partial_genes") is None:
                cfg_kwargs["partial_genes"] = named

    # The re-ranker and the expert options: each option's dest is the setting it is.
    for key in (
        *("gbm_reranker_enabled", "gbm_reranker_path", "auto_gbm", "auto_gbm_min_len"),
        *("wis_enabled", "wis_overlap_budget", "wis_weight_fn", "wis_cross_strand", "keep_argmax_with_wis"),
        *("length_threshold_enabled", "length_threshold_bins"),
    ):
        set_if_present(key, key)

    # Threshold resolution: CLI --threshold > --config JSON; unset = pipeline.DEFAULT_SCORE_THRESHOLD.
    # Stored in cfg so the saved inference_config.json captures it.
    if args.threshold is not None:
        cfg_kwargs["threshold"] = float(args.threshold)
    # A null threshold (as in the inference_config.json predict itself writes) means "unset", not a scalar gate.
    if cfg_kwargs.get("threshold") is None:
        cfg_kwargs.pop("threshold", None)
    if "threshold" in cfg_kwargs:
        # A scalar threshold selects the scalar regime (length gate off). An error when the command line or the JSON
        # sets both; a CLI --threshold over a JSON with the length gate on (e.g. a predict snapshot) selects the
        # scalar regime.
        if args_dict.get("length_threshold_enabled"):
            p.error("--threshold cannot be combined with --length-threshold, which are two regimes; drop one")
        if args.threshold is None and cfg_kwargs.get("length_threshold_enabled"):
            p.error(
                '-c sets both "threshold" and "length_threshold_enabled": true, which are two regimes; drop one '
                "(a --threshold on the command line selects the scalar one)"
            )
        cfg_kwargs["length_threshold_enabled"] = False

    # ORF length tuple - allow partial CLI override of JSON (or defaults)
    if "orf_valid_length" in cfg_kwargs and isinstance(cfg_kwargs["orf_valid_length"], (list, tuple)):
        lo, hi = cfg_kwargs["orf_valid_length"]
    else:
        lo, hi = (None, None)
    if "orf_min" in args_dict:
        lo = args.orf_min
    if "orf_max" in args_dict:
        hi = args.orf_max
    if lo is not None or hi is not None:
        # One bound given: the other keeps its default (not 1 / 1e9, which floods scoring with tiny ORFs).
        default_lo, default_hi = InferenceConfig.orf_valid_length
        lo = default_lo if lo is None else lo
        hi = default_hi if hi is None else hi
        cfg_kwargs["orf_valid_length"] = (int(lo), int(hi))

    # No --ckpt and none in the JSON: the default model (source checkout or bundled with the installed package)
    if "ckpt_path" not in cfg_kwargs or not cfg_kwargs["ckpt_path"]:
        from gene_finder.utils.default_paths import DEFAULT_CKPT

        if not os.path.isfile(DEFAULT_CKPT):
            raise SystemExit(
                f"Error: no --ckpt given and the default model is missing ({DEFAULT_CKPT}); "
                "pass a model with --model, or a checkpoint with --ckpt or in the JSON as 'ckpt_path'."
            )
        cfg_kwargs["ckpt_path"] = DEFAULT_CKPT
    return cfg_kwargs


def check_device(device) -> None:
    """Exit with a one-line error when ``device`` names a CUDA device this machine does not have (or is not a
    device string at all); ``None`` (the default: ``cuda:0`` if a GPU is visible, else ``cpu``) passes."""
    if device is None:
        return
    import torch

    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError):  # torch's own text lists eighteen device types
        raise SystemExit(f"Error: --device {device!r} is not a valid device (use cpu, or a GPU as cuda:0 or 0)")
    if dev.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise SystemExit(f"Error: --device {device}: no CUDA GPU is available (use --device cpu)")
    n = torch.cuda.device_count()
    if dev.index is not None and dev.index >= n:
        raise SystemExit(f"Error: --device {device}: only {n} CUDA device(s) visible (cuda:0..cuda:{n - 1})")


def gene_tables(pipeline, output):
    """The NCBI genetic code of each gene in ``output``: its contig's, or the one of the whole file."""
    import numpy as np

    tables = getattr(pipeline, "contig_genetic_codes", None)
    if tables is None:
        return np.full(len(output), pipeline.resolved_genetic_code, dtype=np.int64)
    return np.asarray(tables, dtype=np.int64)[np.asarray(output.sequence_ids, dtype=np.int64)]


def predict_files(
    pipeline, fasta_files: list[str], want_faa: bool, want_ffn: bool, display=None, sizes=None, stats=None
):
    """Predict every FASTA (one pipeline, model loaded once) -> ``(dataframes, record_names, record_stems,
    row_records)``. With ``want_faa`` / ``want_ffn`` each frame gains ``protein`` / ``table`` / ``cds`` columns,
    and the record bookkeeping feeds the per-gene FASTA ids (:func:`write_gene_fasta`). ``display``
    (:class:`~gene_finder.inference.progress.ProgressDisplay`) gets each file's progress; ``sizes`` are the files'
    byte sizes it measures progress in. ``stats`` (a list, ``--run-summary``) gets one :func:`file_stats` row per
    file."""
    import numpy as np
    import pandas as pd

    # Per-gene FASTA ids: {contig}_{rank}, ranked per FASTA record. A directory of several inputs
    # pooled into one .faa/.ffn prefixes the input-file stem ({stem}|{contig}_{rank}); a repeated
    # contig name (within a file, or a repeated stem|name) gets {contig}#{k}_{rank}. The labels
    # are assigned over every record of every input in input order (protein.contig_labels).
    pooled = len(fasta_files) > 1
    record_names: list[str] = []  # every record, all inputs, in input order
    record_stems: list[str] = []
    row_records: list[np.ndarray] = []  # per kept file: global record index of each row

    # Run prediction on each file, collect DataFrames
    all_dfs = []
    empty_df = None  # the (empty) frame of a file without calls: the output schema when no file has any
    for i, fasta_path in enumerate(fasta_files):
        source_file = os.path.basename(fasta_path)
        logger.info(f"Predicting: {source_file}")

        size = sizes[i] if sizes else 0
        t_file = time.monotonic()
        if display is not None and display.mode != "blank":
            pred_output = pipeline.predict(
                fasta_path, progress_callback=lambda fraction, _stage, s=size: display.file_progress(s, fraction)
            )
        else:
            pred_output = pipeline.predict(fasta_path)
        seconds = time.monotonic() - t_file  # the prediction alone (not the protein output's re-read below)
        if display is not None:
            bp = getattr(pipeline, "last_input_bp", 0)
            display.file_done(size, bp if isinstance(bp, int) else 0, len(pred_output))
        if (want_faa or want_ffn) and (len(pred_output) or pooled):
            from .fasta_io import load_sequences_from_fasta

            seqs, names = load_sequences_from_fasta(fasta_path)
            first_record = len(record_names)
            record_names.extend(names)
            record_stems.extend([_fasta_stem(source_file)] * len(names))
        df = pred_output.to_dataframe()
        if stats is not None:
            stats.append(file_stats(source_file, pipeline, df, seconds))
        df.insert(0, "source_file", source_file)
        df[TABLE_COLUMN] = gene_tables(pipeline, pred_output)
        if len(pred_output) == 0:
            logger.warning(f"  No predictions for {source_file}")
            if empty_df is None:
                empty_df = df
                if want_faa:
                    empty_df["protein"] = pd.Series([], dtype=object)
                    empty_df["table"] = pd.Series([], dtype=np.int64)
                if want_ffn:
                    empty_df["cds"] = pd.Series([], dtype=object)
            continue
        if want_faa or want_ffn:
            from .protein import extract_cds, translate_predictions

            # Look contigs up by record index, not name: a repeated name must not resolve to the
            # other record's sequence.
            rec = np.asarray(pred_output.sequence_ids, dtype=np.int64)
            row_records.append(rec + first_record)
            by_record = df.assign(sequence_id=rec.astype(str))
            seq_of = {str(i): s for i, s in enumerate(seqs)}
            if want_faa:
                tables = getattr(pipeline, "contig_genetic_codes", None)
                if tables is None:
                    table = pipeline.resolved_genetic_code
                    df["protein"] = translate_predictions(by_record, seq_of, table)
                    df["table"] = table
                else:  # each contig's own table
                    df["table"] = tables[rec]
                    df["protein"] = ""
                    for table in np.unique(tables[rec]).tolist():
                        rows = tables[rec] == table
                        df.loc[rows, "protein"] = translate_predictions(by_record[rows], seq_of, table)
            if want_ffn:
                df["cds"] = extract_cds(by_record, seq_of)
            del seqs, seq_of, by_record
        all_dfs.append(df)

    if not all_dfs and empty_df is not None:
        # No calls in any input: the writers still get a frame with the output columns, so every requested file
        # is written (header only), as dgf_infer writes its output file for any input.
        all_dfs = [empty_df]
        row_records = [np.empty(0, dtype=np.int64)] if (want_faa or want_ffn) else []
    return all_dfs, record_names, record_stems, row_records


def write_tables(df_all, out_formats: list[str], output_dir: str, coords: str, n_files: int) -> None:
    """Write ``predictions.<fmt>`` for every coordinate-table format in ``out_formats`` (faa / ffn are written by
    :func:`write_gene_fasta`). One scoring pass feeds them all, so the files describe the same call set."""

    for fmt in out_formats:
        if fmt in ("faa", "ffn"):
            continue  # written by write_gene_fasta, together with the --faa / --ffn side-cars
        out_path = os.path.join(output_dir, f"predictions.{fmt}")
        if fmt == "parquet":
            from .parquet_schema import save_predictions

            save_predictions(df_all, out_path, coords=coords)
        elif fmt == "csv":
            from .output_writers import write_csv

            write_csv(df_all, out_path, coords=coords)
        elif fmt == "tsv":
            from .output_writers import write_tsv

            write_tsv(df_all, out_path, coords=coords)
        elif fmt == "gff3":
            from .output_writers import write_gff3

            write_gff3(df_all, out_path)
        elif fmt == "bed":
            from .output_writers import write_bed

            write_bed(df_all, out_path)
        logger.info(f"Predictions: {out_path} ({len(df_all):,} rows from {n_files} file(s))")


def write_gene_fasta(
    df_all, output_dir, fasta_label, want_faa, want_ffn, record_names, record_stems, row_records, pooled
) -> None:
    """``predictions.faa`` / ``predictions.ffn`` in ``output_dir`` with contig-qualified per-gene ids
    (:func:`protein.contig_labels`); ``fasta_label`` names the input in the renamed-contigs warning."""
    import numpy as np

    # Per-gene FASTA - the primary output for --out-format faa/ffn, a side-car otherwise.
    gene_labels = None
    if want_faa or want_ffn:
        from .protein import contig_labels, warn_renamed

        labels, n_renamed = contig_labels(record_names, record_stems if pooled else None)
        warn_renamed(n_renamed, fasta_label)
        gene_labels = np.asarray(labels, dtype=object)[np.concatenate(row_records)]
    if want_faa:
        from .protein import write_faa

        faa_path = os.path.join(output_dir, "predictions.faa")
        n_faa = write_faa(df_all, faa_path, labels=gene_labels)
        logger.info(f"Proteins:    {faa_path} ({n_faa:,} sequences)")
    if want_ffn:
        from .protein import write_ffn

        ffn_path = os.path.join(output_dir, "predictions.ffn")
        n_ffn = write_ffn(df_all, ffn_path, labels=gene_labels)
        logger.info(f"CDS:         {ffn_path} ({n_ffn:,} sequences)")


def _file_size(path: str) -> int:
    """Bytes of ``path`` (the progress measure); 0 when it cannot be read here (prediction reports the error)."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"  # pragma: no cover - the loop returns at GB


def backend_line(pipeline) -> str:
    """``Backend: Python (PyTorch 2.6.0, model lean_cl1_edge) on <GPU name | CPU>``."""
    import torch

    device = getattr(pipeline, "device", None)
    where = "CPU"
    if isinstance(device, torch.device) and device.type == "cuda":
        try:
            where = torch.cuda.get_device_name(device)
        except (RuntimeError, AssertionError):  # pragma: no cover - a visible device always has a name
            where = str(device)
    ckpt = getattr(getattr(pipeline, "cfg", None), "ckpt_path", None)
    model = os.path.splitext(os.path.basename(ckpt))[0] if isinstance(ckpt, str) else "?"
    return f"Backend: Python (PyTorch {torch.__version__.split('+')[0]}, model {model}) on {where}"


def output_files(out_formats: list[str], want_faa: bool, want_ffn: bool, report: bool) -> list[str]:
    """The files predict writes into the output directory, for the summary line."""
    files = [f"predictions.{fmt}" for fmt in out_formats if fmt not in ("faa", "ffn")]
    files += ["predictions.faa"] * want_faa + ["predictions.ffn"] * want_ffn + ["report.html"] * report
    return files


def main(argv=None):
    """CLI entry point for inference."""
    t_start = time.monotonic()
    p = build_parser()
    args = p.parse_args(argv)
    args.report = args.report or args.export_graphs

    # Logging: the start / end lines and the progress display by default; the detailed log with -v
    from gene_finder.utils.runtime import configure_logging

    from .cpp_backend import choose
    from .progress import ProgressDisplay, resolve_mode

    configure_logging(logging.INFO if args.verbose else logging.WARNING)
    logger.info("Starting inference CLI")
    cfg_kwargs = resolve_cfg_kwargs(p, args)
    try:
        out_formats = parse_out_formats(args.out_format)
    except ValueError as e:
        raise SystemExit(f"Error: {e}")
    if "parquet" in out_formats:
        from .parquet_schema import PYARROW_HINT, have_pyarrow

        if not have_pyarrow():  # before the model loads and the run starts, not after it
            raise SystemExit(f"Error: --out-format {args.out_format}: {PYARROW_HINT}")
    want_faa = args.faa or "faa" in out_formats
    want_ffn = args.ffn or "ffn" in out_formats

    # Resolve input path to list of FASTA files; their sizes measure the progress
    fasta_files = _resolve_fasta_paths(args.fasta)
    logger.info(f"Processing {len(fasta_files)} FASTA file(s)")
    from gene_finder.preprocess.fasta import looks_like_protein

    for f in fasta_files:
        if looks_like_protein(f):
            logger.warning("%s looks like protein sequences; predict finds genes in DNA (contigs or a genome)", f)
    if args.per_genome:
        genome_dirs = per_genome_dirs(fasta_files)  # before the model loads: two inputs may not share a folder
    sizes = [_file_size(f) for f in fasta_files]
    stems = [_fasta_stem(os.path.basename(f)) for f in fasta_files]

    check_settings(cfg_kwargs, p, args)
    # The backend: the C++ engine when it is installed and deployed for this GPU and model, else Python
    pooled_fasta = len(fasta_files) > 1 and not args.per_genome and (want_faa or want_ffn)
    choice = choose(args.backend, cfg_kwargs, fasta_files, stems if pooled_fasta else None, args.output_dir)
    if choice.backend == "python":
        check_device(cfg_kwargs.get("device"))
    elif cfg_kwargs.get("partial_genes") is None:
        cfg_kwargs["partial_genes"] = "--partial-genes" in choice.flags

    # tqdm_bar=false in a JSON config keeps its meaning: no progress display. The pipeline's own
    # per-stage tqdm bar stays off under predict either way: the display below replaces it.
    show_bar = cfg_kwargs.get("tqdm_bar", InferenceConfig.tqdm_bar)
    mode = resolve_mode(args.progress if show_bar else "blank", quiet=args.quiet)
    new_display = partial(ProgressDisplay, mode, sum(sizes), len(fasta_files), quiet=args.quiet)
    stats = [] if args.run_summary else None
    output_dir(args.output_dir)

    if choice.backend == "cpp":
        from gene_finder.preprocess.fasta import FastaFormatError, check_fasta_start

        from . import cpp_backend

        try:  # (the engine skips text before the first header; the Python backend stops there)
            for f in fasta_files:
                check_fasta_start(f)
        except FastaFormatError as e:
            raise SystemExit(f"Error: {e}")
        model = os.path.splitext(os.path.basename(cfg_kwargs["ckpt_path"]))[0]
        snapshot = cpp_backend.config_snapshot(choice, cfg_kwargs, show_bar)
        # one set of files per genome (--per-genome, or the one input) or pooled; the config next to each
        out_dirs = None
        if args.per_genome:
            out_dirs = [os.path.join(args.output_dir, d) for d in genome_dirs]
        elif len(fasta_files) == 1:
            out_dirs = [args.output_dir]
        for out_dir in out_dirs or [args.output_dir]:
            os.makedirs(out_dir, exist_ok=True)
            write_config(snapshot, out_dir)
        threshold = snapshot["threshold"] if snapshot["threshold"] is not None else choice.engine.get("score_threshold")
        report = _report_writer(args, threshold, snapshot["length_threshold_enabled"]) if args.report else None
        header = [
            cpp_backend.backend_line(choice, model),
            f"Input: {len(fasta_files)} file{'s' * (len(fasta_files) != 1)}, {_human_bytes(sum(sizes))}",
        ]
        predict_seconds, display = cpp_backend.run(
            choice,
            fasta_files,
            sizes,
            args=args,
            out_formats=out_formats,
            want_faa=want_faa,
            want_ffn=want_ffn,
            new_display=new_display,
            header=header,
            out_dirs=out_dirs,
            stems=stems,
            report=report,
            stats=stats,
        )
        run_info = dict(backend="cpp", model=model, device=f"cuda:{choice.device}")
    else:
        display = new_display()
        predict_seconds, run_info = _run_python(
            args,
            cfg_kwargs,
            choice,
            fasta_files,
            sizes,
            display,
            show_bar,
            out_formats,
            want_faa,
            want_ffn,
            stats,
            genome_dirs if args.per_genome else None,
        )
        if run_info is None:  # no input record at all
            return

    logger.info("Done.")
    elapsed = time.monotonic() - t_start
    if stats is not None:
        paths = write_run_summary(stats, args.output_dir, elapsed=elapsed, predict_seconds=predict_seconds, **run_info)
    files = output_files(out_formats, want_faa, want_ffn, args.report)
    where = os.path.join(args.output_dir, "<genome>") if args.per_genome else args.output_dir
    display.summary(elapsed, predict_seconds, where, files)
    if stats is not None:
        display.print(f"Run summary: {', '.join(paths)}")
    return run_info["backend"]


def cli():
    """``gene-finder predict``: :func:`main`; after a C++ engine run the process ends without Python's shutdown."""
    if main() == "cpp":
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _report_writer(args, threshold: float, length_gate: bool):
    """``report(df, path, fasta_label)``: one report.html, as :func:`write_outputs` writes it."""

    def report(df, path, fasta_label):
        from .report import generate_inference_report

        generate_inference_report(
            df,
            path,
            fasta_path=fasta_label,
            threshold=threshold,
            export_graphs=args.export_graphs,
            # in the length-bin regime the per-length bins selected the calls, not the scalar threshold
            threshold_label="per-length bins" if length_gate else None,
        )
        logger.info(f"Report:      {path}")

    return report


def _run_python(
    args, cfg_kwargs, choice, fasta_files, sizes, display, show_bar, out_formats, want_faa, want_ffn, stats, genome_dirs
):
    """The Python backend's run: the pipeline built once (the model loads once), every input predicted and written.
    Returns ``(predict_seconds, run_info)``; ``run_info`` None when the input has no FASTA record."""
    from gene_finder.inference.post_processing.partial_genes.predict import (
        PartialGenesBundleNotFoundError,
        PartialGenesConfigError,
    )
    from gene_finder.preprocess.fasta import FastaFormatError

    from .pipeline import GenePredictionPipeline

    # The model's tuned length thresholds (<ckpt stem>.thresholds.json, from `gene-finder tune-reranker`) are
    # auto-loaded by the pipeline itself (GenePredictionPipeline._load_threshold_sidecar), the one loader: when
    # the bins are left at their defaults and no scalar threshold is set; the GBM bins too once a re-ranker loads.
    # Build the pipeline once (model loads once, reused across files). User errors (partial-gene assets missing or
    # fitted under another configuration) exit with one line; anything else keeps its traceback.
    with display:
        try:
            pipeline = GenePredictionPipeline(**{**cfg_kwargs, "tqdm_bar": False})
        except (PartialGenesBundleNotFoundError, PartialGenesConfigError) as e:
            raise SystemExit(f"Error: {e}")
        except FileNotFoundError as e:
            if e.filename == cfg_kwargs["ckpt_path"]:
                raise SystemExit(f"Error: checkpoint not found: {e.filename}")
            if e.filename == cfg_kwargs.get("gbm_reranker_path"):
                raise SystemExit(f"Error: --reranker-model not found: {e.filename}")
            raise
        display.print(backend_line(pipeline))
        if choice.reason and not choice.quiet:
            display.print(f"C++ engine not used: {choice.reason}")
        display.print(f"Input: {len(fasta_files)} file{'s' * (len(fasta_files) != 1)}, {_human_bytes(sum(sizes))}")
        threshold = pipeline.threshold
        if pipeline.cfg.length_threshold_enabled:
            logger.info("Score gate: per-length-bin thresholds")
        else:
            logger.info(f"Score gate: scalar threshold {threshold:.4f}")

        # The config snapshot (with the run's own tqdm_bar, not the pipeline's forced-off copy) goes next to the
        # predictions: in the output directory, or in each genome's folder with --per-genome.
        snapshot = asdict(pipeline.cfg)
        snapshot["tqdm_bar"] = show_bar
        write = dict(args=args, out_formats=out_formats, want_faa=want_faa, want_ffn=want_ffn, pipeline=pipeline)

        # Sequence output needs the source nucleotides, and (unless genetic_code is pinned) the table(s)
        # the classifier picked for *that* file - so extract per file, right after its prediction.
        predict_seconds = 0.0
        try:
            if genome_dirs is not None:  # each genome's files as a run on it alone writes them, the model loaded once
                for fasta_path, size, genome_dir in zip(fasta_files, sizes, genome_dirs):
                    out_dir = os.path.join(args.output_dir, genome_dir)
                    os.makedirs(out_dir, exist_ok=True)
                    write_config(snapshot, out_dir)
                    t_predict = time.monotonic()
                    frames = predict_files(
                        pipeline, [fasta_path], want_faa, want_ffn, display=display, sizes=[size], stats=stats
                    )
                    predict_seconds += time.monotonic() - t_predict
                    write_outputs(frames, out_dir, fasta_path, pooled=False, **write)
            else:
                write_config(snapshot, args.output_dir)
                t_predict = time.monotonic()
                frames = predict_files(
                    pipeline, fasta_files, want_faa, want_ffn, display=display, sizes=sizes, stats=stats
                )
                predict_seconds = time.monotonic() - t_predict
        except FastaFormatError as e:
            raise SystemExit(f"Error: {e}")
    if genome_dirs is None:
        if not frames[0]:  # no input record at all
            logger.warning("No FASTA records in the input.")
            return predict_seconds, None
        write_outputs(frames, args.output_dir, args.fasta, pooled=len(fasta_files) > 1, **write)
    ckpt = getattr(pipeline.cfg, "ckpt_path", None)
    model = os.path.splitext(os.path.basename(ckpt))[0] if isinstance(ckpt, str) else None
    return predict_seconds, dict(backend="python", model=model, device=str(getattr(pipeline, "device", "")))


SUMMARY_COLUMNS = ("file", "contigs", "bp", "genes", "partial_genes", "genetic_code", "seconds", "contig_tables")


def file_stats(source_file: str, pipeline, df, seconds: float) -> dict:
    """One ``--run-summary`` row, from what the prediction already computed (no extra pass over the input):
    ``partial_genes`` is None for a run without partial genes, ``genetic_code`` None for a file without records,
    ``contig_tables`` (contigs per table, ``4:2,11:98``) None unless ``--genetic-code contig``."""

    import numpy as np

    def count(value):
        return value if isinstance(value, int) else 0  # a mocked pipeline has no counts

    contigs = count(getattr(pipeline, "last_input_contigs", 0))
    contig_tables = None
    if contigs and getattr(getattr(pipeline, "cfg", None), "genetic_code", None) == "contig":
        tables = getattr(pipeline, "contig_genetic_codes", None)
        n = {int(pipeline.resolved_genetic_code): contigs}
        if tables is not None:
            n = dict(zip(*(x.tolist() for x in np.unique(tables, return_counts=True))))
        contig_tables = ",".join(f"{t}:{k}" for t, k in sorted(n.items()))
    return {
        "file": source_file,
        "contigs": contigs,
        "bp": count(getattr(pipeline, "last_input_bp", 0)),
        "genes": len(df),
        "partial_genes": int((df["partial"] != "00").sum()) if "partial" in df.columns else None,
        "genetic_code": int(pipeline.resolved_genetic_code) if contigs else None,
        "seconds": round(seconds, 3),
        "contig_tables": contig_tables,
    }


def write_run_summary(
    rows: list[dict],
    output_dir: str,
    *,
    backend: str,
    model: str | None,
    device: str,
    elapsed: float,
    predict_seconds: float,
) -> list:
    """``run_summary.json`` (the run's totals and ``per_file``) and ``run_summary.tsv`` (one row per file) in
    ``output_dir``; returns their paths."""
    partial = [r["partial_genes"] for r in rows if r["partial_genes"] is not None]
    bp = sum(r["bp"] for r in rows)
    summary = {
        "deepgenefinder": __version__,
        "backend": backend,
        "model": model,
        "device": device,
        "files": len(rows),
        "contigs": sum(r["contigs"] for r in rows),
        "bp": bp,
        "genes": sum(r["genes"] for r in rows),
        "partial_genes": sum(partial) if partial else None,
        "seconds": round(elapsed, 3),
        "predict_seconds": round(predict_seconds, 3),
        "mbp_per_second": round(bp / 1e6 / predict_seconds, 3) if predict_seconds > 0 else None,
        "per_file": rows,
    }
    json_path = os.path.join(output_dir, "run_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    tsv_path = os.path.join(output_dir, "run_summary.tsv")
    with open(tsv_path, "w") as f:
        f.write("\t".join(SUMMARY_COLUMNS) + "\n")
        for r in rows:
            f.write("\t".join("" if r[c] is None else str(r[c]) for c in SUMMARY_COLUMNS) + "\n")
    return [json_path, tsv_path]


def per_genome_dirs(fasta_files: list[str]) -> list[str]:
    """``--per-genome`` folder of each input: its file name without the FASTA extension. Exits when two inputs would
    share one (``a.fa`` and ``a.fna``)."""
    dirs = [_fasta_stem(os.path.basename(f)) for f in fasta_files]
    seen = {}
    for f, d in zip(fasta_files, dirs):
        if d in seen:
            raise SystemExit(
                f"Error: --per-genome: {os.path.basename(seen[d])} and {os.path.basename(f)} would both write to "
                f"{d}/; rename one of them"
            )
        seen[d] = f
    return dirs


def write_config(snapshot: dict, output_dir: str) -> None:
    """``inference_config.json``: the run's settings, which ``-c`` reads back to repeat the calls."""
    cfg_path = os.path.join(output_dir, "inference_config.json")
    with open(cfg_path, "w") as f:
        json.dump(snapshot, f, indent=2, default=str)
    logger.info(f"Config:      {cfg_path}")


def write_outputs(frames, output_dir, fasta_label, *, args, out_formats, want_faa, want_ffn, pipeline, pooled):
    """Every requested file of one set of predictions (:func:`predict_files`' ``frames``) into ``output_dir``: the
    tables, the per-gene FASTA and the report."""
    import pandas as pd

    all_dfs, record_names, record_stems, row_records = frames
    df_all = pd.concat(all_dfs, ignore_index=True)
    if len(df_all) == 0:
        logger.warning(f"No predictions for {'any input file' if pooled else fasta_label}; writing empty output files.")
    coords = args.coords.replace("-", "_")  # "half-open" -> "half_open" (delimited/parquet only)
    n_files = len(all_dfs) if len(df_all) else 0
    write_tables(df_all, out_formats, output_dir, coords, n_files)
    write_gene_fasta(
        df_all, output_dir, fasta_label, want_faa, want_ffn, record_names, record_stems, row_records, pooled
    )

    if args.report:
        from .report import generate_inference_report

        report_path = os.path.join(output_dir, "report.html")
        generate_inference_report(
            df_all,
            report_path,
            fasta_path=fasta_label,
            threshold=pipeline.threshold,
            export_graphs=args.export_graphs,
            # in the length-bin regime the per-length bins selected the calls, not the scalar threshold
            threshold_label="per-length bins" if pipeline.cfg.length_threshold_enabled else None,
        )
        logger.info(f"Report:      {report_path}")


if __name__ == "__main__":
    main()
