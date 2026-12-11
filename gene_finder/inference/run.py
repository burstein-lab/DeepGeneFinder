"""CLI for running gene prediction inference on FASTA files or directories."""

import argparse
import json
import logging
import os
from dataclasses import asdict
from typing import List

from gene_finder.preprocess.fasta import FASTA_EXTS, with_gz

from .inference_config import InferenceConfig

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


def _resolve_fasta_paths(path: str) -> List[str]:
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


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder predict`` argument parser."""
    p = argparse.ArgumentParser(
        prog="gene-finder predict",
        description="Run gene prediction inference on a FASTA file or a directory of FASTA files.",
    )
    p.add_argument("fasta", help="Path to a FASTA file or directory of FASTA files.")

    # Config and overrides
    p.add_argument(
        "-c",
        "--config",
        dest="config_json",
        help="Path to JSON with InferenceConfig overrides (keys match dataclass fields).",
    )

    # ckpt may come from JSON OR CLI; ensure at least one is provided
    p.add_argument(
        "--ckpt",
        help="Path to the model checkpoint (.pt). The re-ranker next to it is auto-loaded (<ckpt stem>.reranker.bin; "
        "<ckpt stem>.reranker.pkl with --gbm-format pickle). The checkpoint is read with torch.load(weights_only=True) "
        "(tensors and plain containers only); a .pkl re-ranker is a full pickle that can execute code when loaded, so "
        "use .pkl files from a trusted source only.",
        default=argparse.SUPPRESS,
    )

    p.add_argument("--device", default=argparse.SUPPRESS, help="e.g., cuda:0 or cpu")

    # Output
    p.add_argument(
        "-o", "--output-dir", default="predictions", help="Directory to write outputs (default: predictions)."
    )
    p.add_argument(
        "--out-format",
        default="parquet",
        help="Output format(s) for predictions (default: parquet). One of "
        f"{', '.join(OUT_FORMATS)}, or a comma-separated list, or 'all' for every format. "
        "'faa' writes the translated proteins and 'ffn' the nucleotide CDSs instead of a "
        "coordinate table. Listing several writes them all from a single scoring pass, so the "
        "files are guaranteed to describe the same call set.",
    )
    p.add_argument(
        "--faa",
        action="store_true",
        help="Also write predictions.faa (protein FASTA of the predicted CDSs) next to the "
        "chosen --out-format. Implied by --out-format faa.",
    )
    p.add_argument(
        "--ffn",
        action="store_true",
        help="Also write predictions.ffn (nucleotide FASTA of the predicted CDSs). " "Implied by --out-format ffn.",
    )
    p.add_argument(
        "--coords",
        choices=["closed", "half-open"],
        default="closed",
        help="Coordinate convention for CSV/TSV/Parquet start/stop: 'closed' = 1-based inclusive "
        "(default, matches GFF3), 'half-open' = 0-based [start, stop). GFF3 is always 1-based "
        "closed and BED always 0-based half-open regardless of this flag.",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Single score threshold for calling a gene (0-1). Replaces the default per-length-bin thresholds "
        "(the model's tuned <ckpt stem>.thresholds.json), so it changes the call set; incompatible with "
        "--length-threshold. Default: the length-bin thresholds.",
    )
    p.add_argument("--no-report", action="store_true", help="Skip HTML report generation.")
    p.add_argument(
        "--export-graphs", action="store_true", help="Also save each report figure as a separate PNG under figures/."
    )
    # Common performance/config toggles (SUPPRESS defaults so we can detect presence)
    p.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default=argparse.SUPPRESS,
        help="Autocast precision for inference (default: fp16).",
    )
    p.add_argument(
        "--no-tensor-cores",
        dest="use_tensor_cores",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable TF32 tensor-core matmuls on the GPU (on by default).",
    )
    p.add_argument("--threads-per-block", type=int, default=argparse.SUPPRESS)

    # Batch sizing
    p.add_argument(
        "--batch-size", type=int, default=argparse.SUPPRESS, help="ORFs per start-tower forward pass (default 2048)."
    )

    # ORF filters
    _lo, _hi = InferenceConfig.orf_valid_length
    p.add_argument("--orf-min", type=int, default=argparse.SUPPRESS, help=f"Minimum ORF length in bp (default {_lo}).")
    p.add_argument("--orf-max", type=int, default=argparse.SUPPRESS, help=f"Maximum ORF length in bp (default {_hi}).")
    p.add_argument(
        "--genetic-code",
        choices=["auto", "11", "4", "25"],
        default=argparse.SUPPRESS,
        help=(
            "NCBI translation table to use for ORF extraction. "
            "'auto' (default) classifies the genome at runtime via "
            "gene_finder.codon_table; pin to 11/4/25 to skip classification."
        ),
    )
    p.add_argument(
        "--partial-genes",
        dest="partial_genes",
        action="store_true",
        default=argparse.SUPPRESS,
        help=(
            "Also call genes cut by a contig end (5'-open, 3'-open, both open) with the model's partial-gene "
            "assets (<ckpt stem>.partial/). Adds a 'partial' column and GFF3 partial=XY. Off by default."
        ),
    )
    p.add_argument(
        "--partial-genes-bundle",
        dest="partial_genes_bundle",
        default=argparse.SUPPRESS,
        help="Partial-gene assets for --partial-genes: a v3_bundle.json or its directory (default: <ckpt stem>.partial/)",
    )
    p.add_argument(
        "--top-k-per-stop-frame",
        type=int,
        default=argparse.SUPPRESS,
        help=(
            "Pre-scoring: keep only the K longest ORFs per "
            "(seq, strand, frame, biological_stop) group before neural scoring. "
            "0 = disabled (default)."
        ),
    )

    # Post-processing: length-conditional thresholds
    p.add_argument(
        "--length-threshold",
        dest="length_threshold_enabled",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Apply per-length-bucket score thresholds (on by default; the bins tuned for the checkpoint, from "
        "<ckpt stem>.thresholds.json).",
    )
    p.add_argument(
        "--no-length-threshold",
        dest="length_threshold_enabled",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable length-conditional thresholds.",
    )
    p.add_argument(
        "--length-bins",
        default=argparse.SUPPRESS,
        help=(
            "JSON list of [max_length, threshold] pairs, e.g. "
            "'[[150, 0.80], [300, 0.60], [null, 0.20]]'. "
            "Final bin's max_length should be null (catch-all)."
        ),
    )

    # Post-processing: genome-wide WIS
    p.add_argument(
        "--wis",
        dest="wis_enabled",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Genome-wide weighted interval scheduling de-overlap (on by default).",
    )
    p.add_argument(
        "--no-wis",
        dest="wis_enabled",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable genome-wide WIS de-overlap.",
    )
    p.add_argument(
        "--overlap-budget",
        type=int,
        default=argparse.SUPPRESS,
        help="Max permitted overlap (bp) between two kept WIS predictions (default 60).",
    )
    p.add_argument(
        "--wis-weight",
        choices=["score_x_length", "score", "length"],
        default=argparse.SUPPRESS,
        help="WIS weight function (default score_x_length).",
    )
    p.add_argument(
        "--wis-per-strand",
        dest="wis_cross_strand",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Run WIS per strand instead of cross-strand (the default; per-strand is kept for ablations).",
    )
    p.add_argument(
        "--keep-argmax-with-wis",
        dest="keep_argmax_with_wis",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Keep the per-stop argmax active even with WIS on (argmax -> WIS -> length-threshold; " "on by default).",
    )
    p.add_argument(
        "--no-keep-argmax-with-wis",
        dest="keep_argmax_with_wis",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Let WIS see every start of a stop instead of only the per-stop argmax. Ignored when a GBM "
        "re-ranker is loaded (it needs one row per stop).",
    )
    p.add_argument(
        "--no-gbm",
        dest="gbm_reranker_enabled",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Turn the re-ranker off on every contig (= dgf_infer --no-gbm). By default it runs on contigs >= "
        "--auto-gbm-min-len when a <ckpt stem>.reranker.bin / .pkl sidecar exists.",
    )
    p.add_argument(
        "--gbm-model",
        dest="gbm_reranker_path",
        default=argparse.SUPPRESS,
        help="Explicit path to a GBM re-ranker sidecar (else the --gbm-format one next to --ckpt). A .pkl is a Python pickle: "
        "loading it can execute code, so use trusted files only (as for --ckpt). A .bin path is read as the "
        "pickle-free flat-tree format.",
    )
    p.add_argument(
        "--gbm-format",
        dest="gbm_reranker_format",
        choices=["pickle", "binary"],
        default=argparse.SUPPRESS,
        help="Which re-ranker sidecar to auto-load: 'binary' (<ckpt stem>.reranker.bin, default: the C++ engine's flat "
        "trees, no pickle, no scikit-learn) or 'pickle' (<ckpt stem>.reranker.pkl). Identical scores; when the chosen "
        "file is missing the other is loaded.",
    )
    p.add_argument(
        "--no-auto-gbm",
        dest="auto_gbm",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable adaptive GBM (on by default): apply the coding-potential re-ranker to EVERY contig "
        "instead of only contigs >= --auto-gbm-min-len bp. Adaptive GBM skips short/fragmented contigs "
        "(where the re-ranker hurts) while keeping it for chromosome-scale contigs.",
    )
    p.add_argument(
        "--auto-gbm-min-len",
        dest="auto_gbm_min_len",
        type=int,
        default=argparse.SUPPRESS,
        help="Contig-length cutoff in bp for adaptive GBM (default 100000): shorter contigs skip "
        "the re-ranker, longer ones get it.",
    )

    # Progress bars
    p.add_argument(
        "--no-tqdm", dest="tqdm_bar", action="store_false", default=argparse.SUPPRESS, help="Hide progress bars."
    )

    return p


def resolve_cfg_kwargs(p: argparse.ArgumentParser, args: argparse.Namespace) -> dict:
    """``InferenceConfig`` keywords from ``--config`` JSON overridden by the CLI flags actually passed, with predict's
    threshold rule (a scalar ``--threshold`` selects the scalar regime; with ``--length-threshold`` it is an error)
    and lone-ORF-bound rule (the other bound keeps its default). Exits when no checkpoint is given."""
    args_dict = vars(args)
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
    set_if_present("device", "device")
    set_if_present("precision", "precision")
    set_if_present("use_tensor_cores", "use_tensor_cores")
    set_if_present("threads_per_block", "threads_per_block")
    set_if_present("batch_size", "batch_size")
    set_if_present("tqdm_bar", "tqdm_bar")
    set_if_present("top_k_per_stop_frame", "top_k_per_stop_frame")
    set_if_present("genetic_code", "genetic_code")
    set_if_present("partial_genes", "partial_genes")
    set_if_present("partial_genes_bundle", "partial_genes_bundle")

    # Post-processing flags
    set_if_present("length_threshold_enabled", "length_threshold_enabled")
    set_if_present("wis_enabled", "wis_enabled")
    set_if_present("wis_overlap_budget", "overlap_budget")
    set_if_present("wis_weight_fn", "wis_weight")
    set_if_present("wis_cross_strand", "wis_cross_strand")
    set_if_present("keep_argmax_with_wis", "keep_argmax_with_wis")
    set_if_present("gbm_reranker_enabled", "gbm_reranker_enabled")
    set_if_present("gbm_reranker_path", "gbm_reranker_path")
    set_if_present("gbm_reranker_format", "gbm_reranker_format")
    set_if_present("auto_gbm", "auto_gbm")
    set_if_present("auto_gbm_min_len", "auto_gbm_min_len")
    if "length_bins" in args_dict:
        try:
            cfg_kwargs["length_threshold_bins"] = [tuple(b) for b in json.loads(args_dict["length_bins"])]
            from gene_finder.inference.post_processing.length_threshold import validate_length_bins

            validate_length_bins(cfg_kwargs["length_threshold_bins"])
        except (ValueError, TypeError) as e:  # json.JSONDecodeError is a ValueError
            p.error(f"--length-bins: {e} (expected JSON like '[[300, 0.6], [null, 0.4]]')")

    # Threshold resolution: CLI --threshold > --config JSON; unset = pipeline.DEFAULT_SCORE_THRESHOLD.
    # Stored in cfg so the saved inference_config.json captures it.
    if args.threshold is not None:
        cfg_kwargs["threshold"] = float(args.threshold)
    # A null threshold (as in the inference_config.json predict itself writes) means "unset", not a scalar gate.
    if cfg_kwargs.get("threshold") is None:
        cfg_kwargs.pop("threshold", None)
    if "threshold" in cfg_kwargs:
        # A scalar threshold selects the scalar regime (length gate off). An error with an explicit
        # --length-threshold, or when the JSON alone sets both; a CLI --threshold over a JSON with the length gate
        # on (e.g. a predict snapshot) selects the scalar regime.
        if args_dict.get("length_threshold_enabled") is True or (
            args.threshold is None and cfg_kwargs.get("length_threshold_enabled")
        ):
            p.error("--threshold cannot be combined with --length-threshold (mutually exclusive regimes)")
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

    # Ensure ckpt is provided either via JSON or CLI
    if "ckpt_path" not in cfg_kwargs or not cfg_kwargs["ckpt_path"]:
        raise SystemExit("Error: you must provide a model checkpoint via --ckpt or in the JSON as 'ckpt_path'.")
    return cfg_kwargs


def check_device(device) -> None:
    """Exit with a one-line error when ``device`` names a CUDA device this machine does not have (or is not a
    device string at all); ``None`` (the default: ``cuda:0`` if a GPU is visible, else ``cpu``) passes."""
    if device is None:
        return
    import torch

    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as e:
        raise SystemExit(f"Error: --device {device!r} is not a valid device ({e})")
    if dev.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise SystemExit(f"Error: --device {device}: no CUDA GPU is available (use --device cpu)")
    n = torch.cuda.device_count()
    if dev.index is not None and dev.index >= n:
        raise SystemExit(f"Error: --device {device}: only {n} CUDA device(s) visible (cuda:0..cuda:{n - 1})")


def predict_files(pipeline, fasta_files: List[str], want_faa: bool, want_ffn: bool):
    """Predict every FASTA (one pipeline, model loaded once) -> ``(dataframes, record_names, record_stems,
    row_records)``. With ``want_faa`` / ``want_ffn`` each frame gains ``protein`` / ``table`` / ``cds`` columns,
    and the record bookkeeping feeds the per-gene FASTA ids (:func:`write_gene_fasta`)."""
    import numpy as np
    import pandas as pd

    # Per-gene FASTA ids: {contig}_{rank}, ranked per FASTA record. A directory of several inputs
    # pooled into one .faa/.ffn prefixes the input-file stem ({stem}|{contig}_{rank}); a repeated
    # contig name (within a file, or a repeated stem|name) gets {contig}#{k}_{rank}. The labels
    # are assigned over every record of every input in input order (protein.contig_labels).
    pooled = len(fasta_files) > 1
    record_names: List[str] = []  # every record, all inputs, in input order
    record_stems: List[str] = []
    row_records: List[np.ndarray] = []  # per kept file: global record index of each row

    # Run prediction on each file, collect DataFrames
    all_dfs = []
    empty_df = None  # the (empty) frame of a file without calls: the output schema when no file has any
    for fasta_path in fasta_files:
        source_file = os.path.basename(fasta_path)
        logger.info(f"Predicting: {source_file}")

        pred_output = pipeline.predict(fasta_path)
        if (want_faa or want_ffn) and (len(pred_output) or pooled):
            from .fasta_io import load_sequences_from_fasta

            seqs, names = load_sequences_from_fasta(fasta_path)
            first_record = len(record_names)
            record_names.extend(names)
            record_stems.extend([_fasta_stem(source_file)] * len(names))
        df = pred_output.to_dataframe()
        df.insert(0, "source_file", source_file)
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
                table = pipeline.resolved_genetic_code
                df["protein"] = translate_predictions(by_record, seq_of, table)
                df["table"] = table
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


def write_tables(df_all, out_formats: List[str], output_dir: str, coords: str, n_files: int) -> None:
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


def write_gene_fasta(df_all, args, want_faa, want_ffn, record_names, record_stems, row_records, pooled) -> None:
    """``predictions.faa`` / ``predictions.ffn`` with contig-qualified per-gene ids (:func:`protein.contig_labels`)."""
    import numpy as np

    # Per-gene FASTA - the primary output for --out-format faa/ffn, a side-car otherwise.
    gene_labels = None
    if want_faa or want_ffn:
        from .protein import contig_labels, warn_renamed

        labels, n_renamed = contig_labels(record_names, record_stems if pooled else None)
        warn_renamed(n_renamed, args.fasta)
        gene_labels = np.asarray(labels, dtype=object)[np.concatenate(row_records)]
    if want_faa:
        from .protein import write_faa

        faa_path = os.path.join(args.output_dir, "predictions.faa")
        n_faa = write_faa(df_all, faa_path, labels=gene_labels)
        logger.info(f"Proteins:    {faa_path} ({n_faa:,} sequences)")
    if want_ffn:
        from .protein import write_ffn

        ffn_path = os.path.join(args.output_dir, "predictions.ffn")
        n_ffn = write_ffn(df_all, ffn_path, labels=gene_labels)
        logger.info(f"CDS:         {ffn_path} ({n_ffn:,} sequences)")


def main(argv=None):
    """CLI entry point for inference."""
    p = build_parser()
    args = p.parse_args(argv)

    import pandas as pd

    from gene_finder.inference.post_processing.partial_genes.predict import (
        PartialGenesBundleNotFoundError,
        PartialGenesConfigError,
    )
    from gene_finder.preprocess.fasta import FastaFormatError

    # Logging
    from gene_finder.utils.runtime import configure_logging

    from .pipeline import GenePredictionPipeline

    configure_logging()
    logger.info("Starting inference CLI")
    cfg_kwargs = resolve_cfg_kwargs(p, args)
    check_device(cfg_kwargs.get("device"))

    # The model's tuned length thresholds (<ckpt stem>.thresholds.json, from `gene-finder tune-reranker`) are
    # auto-loaded by the pipeline itself (GenePredictionPipeline._load_threshold_sidecar), the one loader: when
    # the bins are left at their defaults and no scalar threshold is set; the GBM bins too once a re-ranker loads.

    # Build the pipeline once (model loads once, reused across files). User errors (partial-gene assets missing or
    # fitted under another configuration) exit with one line; anything else keeps its traceback.
    try:
        pipeline = GenePredictionPipeline(**cfg_kwargs)
    except (PartialGenesBundleNotFoundError, PartialGenesConfigError) as e:
        raise SystemExit(f"Error: {e}")
    threshold = pipeline.threshold
    if pipeline.cfg.length_threshold_enabled:
        logger.info("Score gate: per-length-bin thresholds")
    else:
        logger.info(f"Score gate: scalar threshold {threshold:.4f}")

    # Resolve input path to list of FASTA files
    fasta_files = _resolve_fasta_paths(args.fasta)
    logger.info(f"Processing {len(fasta_files)} FASTA file(s)")

    # Prepare output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Save config snapshot
    cfg_path = os.path.join(args.output_dir, "inference_config.json")
    with open(cfg_path, "w") as f:
        json.dump(asdict(pipeline.cfg), f, indent=2, default=str)

    # Sequence output needs the source nucleotides, and (in genetic_code="auto" mode) the table
    # the classifier picked for *that* file - so extract per file, right after its prediction.
    try:
        out_formats = parse_out_formats(args.out_format)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    want_faa = args.faa or "faa" in out_formats
    want_ffn = args.ffn or "ffn" in out_formats

    pooled = len(fasta_files) > 1
    try:
        all_dfs, record_names, record_stems, row_records = predict_files(pipeline, fasta_files, want_faa, want_ffn)
    except FastaFormatError as e:
        raise SystemExit(f"Error: {e}")
    if not all_dfs:  # no input record at all
        logger.warning("No FASTA records in the input.")
        return

    # Concatenate all results
    df_all = pd.concat(all_dfs, ignore_index=True)
    if len(df_all) == 0:
        logger.warning("No predictions produced for any input file; writing empty output files.")
    coords = args.coords.replace("-", "_")  # "half-open" -> "half_open" (delimited/parquet only)
    n_files = len(all_dfs) if len(df_all) else 0
    write_tables(df_all, out_formats, args.output_dir, coords, n_files)
    write_gene_fasta(df_all, args, want_faa, want_ffn, record_names, record_stems, row_records, pooled)

    # Generate HTML report
    if not args.no_report:
        from .report import generate_inference_report

        report_path = os.path.join(args.output_dir, "report.html")
        generate_inference_report(
            df_all,
            report_path,
            fasta_path=args.fasta,
            threshold=threshold,
            export_graphs=args.export_graphs,
            # in the length-bin regime the per-length bins selected the calls, not the scalar threshold
            threshold_label="per-length bins" if pipeline.cfg.length_threshold_enabled else None,
        )
        logger.info(f"Report:      {report_path}")

    logger.info("Done.")
    logger.info(f"Config:      {cfg_path}")


if __name__ == "__main__":
    main()
