"""``predict``'s C++ engine backend (``--backend auto|cpp``).

:func:`choose` decides which backend a ``predict`` run uses, and why: the C++ engine (``dgf_infer``) when it is
installed, an engine is deployed for this GPU, TensorRT and checkpoint (``gene-finder deploy``) and every setting of
the run has a ``dgf_infer`` flag (:func:`engine_flags`); else the Python backend.

:func:`run` scores every input in one ``dgf_infer --manifest`` call and writes the output folder the Python backend
writes.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from contextlib import contextmanager, suppress
from dataclasses import MISSING, dataclass, field, fields

logger = logging.getLogger(__name__)

TABLE_FORMATS = ("gff3", "tsv", "csv", "bed")  # the tables dgf_infer -f writes; Parquet is written in Python
INSTALL_HINT = 'pip install "deepgenefinder[cuda13]", or [cuda12] for NVIDIA drivers older than 580'

# The option that set a config key, for the line a run prints when it falls back to Python. Each must be
# something predict still takes (tests/test_cli_conventions.py keeps this honest).
_OPTION = {
    "precision": "--precision",
    "use_tensor_cores": "--no-tensor-cores",
    "batch_size": "--batch-size",
    "gbm_reranker_path": "--reranker-model",
    "auto_gbm_min_len": "--reranker-min-len",
}
# Where naming the option would not read as a sentence, because one value of it is meant.
_REASON = {
    "auto_gbm": "the C++ engine cannot re-rank every contig (--reranker all)",
}
# Settings that do not change what the engine computes.
_NOT_ENGINE = ("ckpt_path", "device", "model_name", "tqdm_bar", "mininterval")
# Engine sidecar fields that predict's own config holds too (the thresholds the engine was deployed with).
_SIDECAR_KEYS = ("length_threshold_bins", "length_threshold_bins_gbm", "gbm_tuning")
_RERANKER_ONLY = ("gbm_reranker_path", "auto_gbm", "auto_gbm_min_len")


@dataclass
class Choice:
    """The backend of a run. ``reason``: why not the C++ engine; ``quiet``: nothing to tell (the user's own choice,
    or no GPU)."""

    backend: str  # "cpp" | "python"
    reason: str = ""
    quiet: bool = False
    dgf_infer: str = ""
    sidecar: str = ""
    flags: list[str] = field(default_factory=list)  # the dgf_infer flags of the run's settings
    device: int = 0
    gpu: str = ""
    engine: dict = field(default_factory=dict)  # the engine sidecar

    @property
    def trt(self) -> str:
        """The engine's TensorRT version (from its directory, ``<gpu key>_trt<version>``)."""
        m = re.search(r"_trt([0-9.]+)$", os.path.basename(os.path.dirname(os.path.dirname(self.sidecar))))
        return m.group(1) if m else "?"


def _python(reason: str, quiet: bool = False) -> Choice:
    return Choice("python", reason=reason, quiet=quiet)


def _norm(value):
    """``value`` as JSON reads it back (tuples as lists), for comparing settings."""
    return json.loads(json.dumps(value))


def _deploy_hint(ckpt: str) -> str:
    """The deploy command for ``ckpt``: no flag for the default model, ``--model`` for a preset, else ``--ckpt``."""
    from gene_finder.utils.default_paths import DEFAULT_CKPT, DEFAULT_MODEL, MODEL_NAMES

    stem = os.path.splitext(os.path.basename(ckpt))[0]
    shipped = os.path.dirname(os.path.abspath(ckpt)) == os.path.dirname(os.path.abspath(DEFAULT_CKPT))
    if shipped and stem == DEFAULT_MODEL:
        return "gene-finder deploy"
    if shipped and stem in MODEL_NAMES:
        return f"gene-finder deploy --model {stem.replace(DEFAULT_MODEL + '_fast_', '')}"
    return f"gene-finder deploy --ckpt {ckpt}"


def engine_flags(cfg_kwargs: dict, engine: dict):
    """``(flags, reason)``: the ``dgf_infer`` flags of the run's settings (``cfg_kwargs``, as ``predict`` resolved
    them from ``--config`` and its options), or ``reason`` naming the first setting the engine has no flag for.
    Settings at their defaults need no flag; the length-threshold bins and the GBM tuning rule need none when they
    are the deployed engine's own (a ``--config`` snapshot of an earlier run)."""
    from .inference_config import DEFAULT_LENGTH_THRESHOLD_BINS, InferenceConfig

    defaults = {f.name: f.default for f in fields(InferenceConfig) if f.default is not MISSING}
    defaults["length_threshold_bins"] = list(DEFAULT_LENGTH_THRESHOLD_BINS)
    flags: list[str] = []
    for key, value in cfg_kwargs.items():
        if key == "partial_genes":  # always said: the engine's own default is on
            flags.append("--partial-genes" if value else "--no-partial-genes")
            continue
        if key in _NOT_ENGINE or (key in defaults and _norm(value) == _norm(defaults[key])):
            continue
        if key in _SIDECAR_KEYS and _norm(value) == _norm(engine.get(key)):
            continue
        if key in _RERANKER_ONLY and not cfg_kwargs.get("gbm_reranker_enabled", True):
            continue
        if key == "max_score_per_stop_frame":
            setting = {k: cfg_kwargs.get(k, defaults[k]) for k in ("wis_enabled", "keep_argmax_with_wis")}
            if value == (not (setting["wis_enabled"] and not setting["keep_argmax_with_wis"])):
                continue  # what InferenceConfig derives from the WIS settings, which map to flags
        if key == "genetic_code":
            flags += ["--genetic-code", str(value)]  # the same words dgf_infer takes: contig, file, or the table
        elif key == "two_table_scoring" and value:
            flags.append("--two-table-scoring")
        elif key == "orf_valid_length" and value is not None:
            flags += ["-m", str(int(value[0])), "-M", str(int(value[1]))]
        elif key == "threshold":
            flags += ["-t", repr(float(value))]
        elif key == "length_threshold_enabled":
            flags.append("--length-threshold" if value else "--no-length-threshold")
        elif key == "length_threshold_bins":
            if value:
                flags += ["--length-bins", json.dumps(_norm(value))]
        elif key == "wis_enabled":
            flags.append("--wis" if value else "--no-wis")
        elif key == "wis_overlap_budget":
            flags += ["--overlap-budget", str(int(value))]
        elif key == "wis_weight_fn":
            flags += ["--wis-weight", str(value)]
        elif key == "wis_cross_strand" and not value:
            flags.append("--wis-per-strand")
        elif key == "keep_argmax_with_wis":
            flags.append("--keep-argmax-with-wis" if value else "--no-keep-argmax-with-wis")
        elif key == "gbm_reranker_enabled" and not value:
            flags.append("--no-gbm")
        elif key == "top_k_per_stop_frame":
            flags += ["-K", str(int(value))]
        elif key == "partial_genes_bundle":
            path = str(value)
            if not cfg_kwargs.get("partial_genes"):
                continue
            if not os.path.exists(path):
                return [], f"--partial-genes-bundle {path} not found"
            if not os.path.isdir(path) and os.path.basename(path) != "v3_bundle.json":
                return [], "a --partial-genes-bundle file not named v3_bundle.json is not supported by the C++ engine"
            flags += ["--partial-assets", path if os.path.isdir(path) else os.path.dirname(path) or "."]
        else:
            if key in _REASON:
                return [], _REASON[key]
            return [], f"{_OPTION.get(key, key)} is not supported by the C++ engine"
    return flags, ""


def _partial_unavailable(cfg_kwargs: dict, engine: dict, sidecar: str) -> str:
    """Why a run that did not ask for partial genes or against them goes without; empty when it gets them."""
    from gene_finder.utils.hashing import sha256_file

    from .inference_config import InferenceConfig
    from .post_processing.partial_genes.predict import UNAVAILABLE, check_config, load_bundle, resolve_bundle_path

    block = engine.get("partial_genes") or {}
    if not block:
        return f"the deployed engine has no partial-gene assets (run '{_deploy_hint(cfg_kwargs['ckpt_path'])}')"
    folder = os.path.join(os.path.dirname(sidecar), block.get("dir") or ".")
    missing = [f for f in ("v3_bundle.json", "v3_hexamer.bin") if not os.path.isfile(os.path.join(folder, f))]
    if missing:
        return f"the deployed engine's {missing[0]} is missing (run '{_deploy_hint(cfg_kwargs['ckpt_path'])}')"
    for name, want in (block.get("files") or {}).items():
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or sha256_file(path) != want:
            hint = _deploy_hint(cfg_kwargs["ckpt_path"])
            return f"the deployed engine's {name} is not the file it was deployed with (run '{hint}')"
    if not set(cfg_kwargs) - {*_NOT_ENGINE, "partial_genes", "genetic_code", "two_table_scoring"}:
        return ""  # the defaults, which deploy checked the assets with
    try:
        path = resolve_bundle_path(folder, None)
        cfg = InferenceConfig(**config_snapshot(Choice("cpp", engine=engine), cfg_kwargs, False))
        check_config(cfg, load_bundle(path))
    except UNAVAILABLE as e:
        return str(e)
    return ""


def _knows_no_partial_genes(exe: str) -> bool:
    """False for a dgf_infer from before 0.3.0: without partial genes unless asked, and without a flag to say so."""
    try:
        text = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return True  # (the run itself reports what is wrong with it)
    return "--no-partial-genes" in text or "--partial-genes" not in text


def _utf8(path: str) -> bool:
    try:
        path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _same_checkpoint(sidecar: str, ckpt: str) -> bool:
    """Whether the engine of ``sidecar`` was deployed from ``ckpt`` (a retrained checkpoint keeps its name): by the
    checkpoint hash ``deploy`` records, not computed again while ``ckpt`` is the file ``deploy`` hashed, unchanged
    (:func:`deploy.checkpoint_stat`); for an engine deployed before that record, by the recorded checkpoint file's
    hash when it still exists, else by name alone. Without a readable ``deploy.json`` (a deploy that did not finish),
    never."""
    from gene_finder.utils.hashing import sha256_file

    from . import deploy

    try:
        with open(os.path.join(os.path.dirname(sidecar), "deploy.json")) as f:
            log = json.load(f)
    except (OSError, ValueError):
        return False
    want = log.get("checkpoint_sha256")
    if want and log.get("checkpoint_stat") == deploy.checkpoint_stat(ckpt):
        return True
    built = log.get("checkpoint")
    if not want and built and os.path.isfile(built):
        if os.path.realpath(built) == os.path.realpath(ckpt):
            return True
        want = sha256_file(built)
    return not want or sha256_file(ckpt) == want


def _stale_companions(engine: dict, sidecar: str, cfg_kwargs: dict) -> str:
    """Which of the checkpoint's files changed since ``deploy`` copied them into the engine: its length thresholds,
    and the re-ranker and partial-gene assets when the run uses the engine's own (those where deploy took them);
    empty when none did."""
    import filecmp

    from gene_finder.utils.hashing import sha256_file

    from . import deploy

    ckpt = cfg_kwargs["ckpt_path"]
    current = deploy._refresh_post_process({}, ckpt)
    if any(_norm(current.get(k)) != _norm(engine.get(k)) for k in _SIDECAR_KEYS):
        return "length thresholds"
    if cfg_kwargs.get("gbm_reranker_enabled", True) and not cfg_kwargs.get("gbm_reranker_path"):
        ours, deployed = current.get("reranker"), engine.get("reranker")
        if bool(ours) != bool(deployed):
            return "re-ranker"
        try:
            if ours and not filecmp.cmp(ours, os.path.join(os.path.dirname(sidecar), deployed), shallow=False):
                return "re-ranker"
        except OSError:
            return "re-ranker"
    block = engine.get("partial_genes") or {}
    if cfg_kwargs.get("partial_genes") and not cfg_kwargs.get("partial_genes_bundle") and block.get("files"):
        src = block.get("source") or os.path.splitext(ckpt)[0] + ".partial"
        for name, digest in block["files"].items():
            path = os.path.join(src, name)
            if os.path.isfile(path) and sha256_file(path) != digest:
                return "partial-gene assets"
    return ""


def choose(
    requested: str,
    cfg_kwargs: dict,
    fasta_files: Sequence[str],
    stems: Sequence[str] | None,
    output_dir: str | None = None,
) -> Choice:
    """The backend of a ``predict`` run: ``requested`` is ``--backend`` (auto, cpp or python); ``cfg_kwargs`` the
    resolved settings (``ckpt_path`` set); ``stems`` the inputs' file stems when their per-gene FASTA is pooled, else
    None; ``output_dir`` the run's output folder. ``--backend cpp`` exits with the reason when the C++ engine cannot
    run."""
    if requested == "python":
        return _python("--backend python", quiet=True)
    choice = _choose_cpp(cfg_kwargs, fasta_files, stems, output_dir)
    if choice.backend != "cpp" and requested == "cpp":
        raise SystemExit(f"Error: --backend cpp: {choice.reason}")
    return choice


def _choose_cpp(
    cfg_kwargs: dict, fasta_files: Sequence[str], stems: Sequence[str] | None, output_dir: str | None = None
) -> Choice:
    from gene_finder.utils.default_paths import default_dgf_infer

    from . import deploy

    device = str(cfg_kwargs.get("device") or "cuda")
    m = re.fullmatch(r"cuda(?::(\d+))?", device)
    if not m:
        return _python(f"it runs on a CUDA GPU, not --device {device}", quiet=True)
    index = int(m.group(1) or 0)
    ckpt = cfg_kwargs["ckpt_path"]
    if not os.path.isfile(ckpt):
        return _python(f"checkpoint not found: {ckpt}", quiet=True)
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    exe = default_dgf_infer()
    if not (os.path.isfile(exe) and os.access(exe, os.X_OK)):
        return _python(f"not installed ({INSTALL_HINT})", quiet=not deploy.gpu_listed(index))
    gpu = deploy.driver_gpu_name(index)
    found = deploy.deployed_by_name(gpu, stem) if gpu else None
    if found:
        sidecar = found[1]
    elif gpu and not deploy.deployed_anywhere(stem):
        sidecar = None
    else:
        ident = deploy.gpu_identity(index)
        if ident is None:
            return _python("no NVIDIA GPU found" if index == 0 else f"no NVIDIA GPU {index} found", quiet=True)
        gpu, key = ident
        sidecar = deploy.deployed_sidecar(stem=stem, device=index, key=key)
    if sidecar is None:
        trt = deploy.installed_trt_version()
        where = f"this GPU and TensorRT {trt}" if trt else "this GPU"
        return _python(f"not deployed for {stem} on {where} (run '{_deploy_hint(ckpt)}' once)")
    paths = [os.path.abspath(f) for f in fasta_files]
    odd = [f for f in paths if any(c in f for c in "\t\n\r") or f.endswith(" ") or not _utf8(f)]
    if odd:
        return _python(f"the input path {odd[0]!r} has a tab, a line break, a trailing space or a non-UTF-8 byte")
    out = os.path.abspath(output_dir) if output_dir else ""
    if any(c in out for c in "\t\n\r") or not _utf8(out):
        return _python(f"the output path {out!r} has a tab, a line break or a non-UTF-8 byte")
    if stems and len(set(stems)) < len(stems):
        twice = next(s for s in stems if stems.count(s) > 1)
        return _python(f"two inputs share the file name {twice} (the pooled per-gene FASTA ids need distinct ones)")
    if not _same_checkpoint(sidecar, ckpt):
        return _python(
            f"the deployed {stem} engine was built from another checkpoint or its deploy did not finish "
            f"(run '{_deploy_hint(ckpt)}')"
        )
    try:
        with open(sidecar) as f:
            engine = json.load(f)
    except (OSError, ValueError) as e:
        return _python(f"cannot read the engine sidecar {sidecar} ({e})")
    if cfg_kwargs.get("partial_genes", False) is None:
        off = _partial_unavailable(cfg_kwargs, engine, sidecar)
        cfg_kwargs = {**cfg_kwargs, "partial_genes": not off}
    else:
        off = ""
    flags, why = engine_flags(cfg_kwargs, engine)
    if why:
        return _python(why)
    if (
        cfg_kwargs.get("partial_genes")
        and not cfg_kwargs.get("partial_genes_bundle")
        and not engine.get("partial_genes")
    ):
        return _python(f"the deployed {stem} engine has no partial-gene assets (run '{_deploy_hint(ckpt)}')")
    stale = _stale_companions(engine, sidecar, cfg_kwargs)
    if stale:
        return _python(f"the {stem} {stale} changed since its engine was deployed (run '{_deploy_hint(ckpt)}')")
    if off:
        from .post_processing.partial_genes.predict import OFF_WARNING

        logger.warning(OFF_WARNING, off)
    if "--no-partial-genes" in flags and not _knows_no_partial_genes(exe):
        flags.remove("--no-partial-genes")
    return Choice("cpp", dgf_infer=exe, sidecar=sidecar, flags=flags, device=index, gpu=gpu, engine=engine)


def backend_line(choice: Choice, model: str) -> str:
    """``Backend: C++ engine (TensorRT 10.16.1.11, model lean_cl1_edge) on <GPU name>``."""
    return f"Backend: C++ engine (TensorRT {choice.trt}, model {model}) on {choice.gpu}"


def config_snapshot(choice: Choice, cfg_kwargs: dict, show_bar: bool) -> dict:
    """``inference_config.json`` of a C++ run: the settings as the Python backend records them (its pipeline loads
    the checkpoint's tuned thresholds and the re-ranker the same way), with the deployed engine's thresholds, so
    ``-c`` repeats the run on either backend."""
    from dataclasses import asdict

    from .inference_config import DEFAULT_LENGTH_THRESHOLD_BINS, InferenceConfig

    cfg = InferenceConfig(**{**cfg_kwargs, "device": f"cuda:{choice.device}"})
    engine = choice.engine
    reranker = cfg.gbm_reranker_enabled and bool(engine.get("reranker"))
    if reranker:  # as the Python pipeline does once a re-ranker loads: it needs one row per stop
        cfg.max_score_per_stop_frame = True
        cfg.keep_argmax_with_wis = True
    if (
        cfg.length_threshold_enabled
        and cfg.threshold is None
        and not cfg.length_threshold_bins_gbm
        and [tuple(b) for b in cfg.length_threshold_bins] == list(DEFAULT_LENGTH_THRESHOLD_BINS)
        and engine.get("length_threshold_bins")
    ):
        cfg.length_threshold_bins = [tuple(b) for b in engine["length_threshold_bins"]]
        if reranker and engine.get("length_threshold_bins_gbm"):
            cfg.length_threshold_bins_gbm = [tuple(b) for b in engine["length_threshold_bins_gbm"]]
            cfg.gbm_tuning = engine.get("gbm_tuning")
    snapshot = asdict(cfg)
    snapshot["tqdm_bar"] = show_bar
    return snapshot


def parse_stats(line: str) -> dict[str, object]:
    """A ``dgf_infer --stats`` line (``STATS\\tkey=value\\t...``) as a dict, the counts as numbers."""
    out: dict[str, object] = {}
    for item in line.rstrip("\n").split("\t")[1:]:
        k, _, v = item.partition("=")
        if k in ("contigs", "bp", "genetic_code", "genes", "partial_genes"):
            out[k] = int(v)
        elif k == "ms":
            out[k] = float(v)
        else:
            out[k] = v
    return out


def summary_row(source_file: str, rec: dict, partial_on: bool) -> dict:
    """A ``--run-summary`` row (``run.SUMMARY_COLUMNS``) from a ``--stats`` line, as the Python backend fills it:
    ``partial_genes`` None without ``--partial-genes``, ``genetic_code`` None for a file without records."""
    return {
        "file": source_file,
        "contigs": rec["contigs"],
        "bp": rec["bp"],
        "genes": rec["genes"],
        "partial_genes": rec["partial_genes"] if partial_on else None,
        "genetic_code": rec["genetic_code"] if rec["contigs"] else None,
        "seconds": round(float(rec["ms"]) / 1000, 3),
        "contig_tables": rec.get("contig_tables"),
    }


def renumber(data: bytes, marker: bytes, offset: int) -> bytes:
    """``data`` with ``offset`` added to the gene counter after each ``marker`` (``\\tID=gene_`` in GFF3): the
    engine numbers a file's genes 1, 2, ... in row order, a pooled file counts on across its inputs."""
    if offset == 0:
        return data
    parts = data.split(marker)
    for k in range(1, len(parts)):
        n = b"%d" % k
        if not parts[k].startswith(n):  # (the engine's numbering is the row order; anything else is a bug)
            raise RuntimeError(f"unexpected gene numbering near {parts[k][:40]!r}")
        parts[k] = b"%d" % (k + offset) + parts[k][len(n) :]
    return marker.join(parts)


def read_table(path: str, source_file: str, closed: bool):
    """The engine's TSV as ``predict``'s predictions frame (0-based starts, a ``source_file`` column): what Parquet
    and the report are written from."""
    import csv

    import pandas as pd

    df = pd.read_csv(
        path,
        sep="\t",
        dtype={"sequence_id": str, "strand": str, "partial": str},
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
    )
    if closed:
        df["start"] -= 1
    df.insert(0, "source_file", source_file)
    return df


class _Outputs:
    """Where finished genomes go: :meth:`add` takes genome ``i`` (in input order) from the work folder."""

    def __init__(self, work, produced, internal_tsv, *, args, out_formats, report):
        self.work, self.produced, self.internal_tsv = work, produced, internal_tsv
        self.args, self.out_formats, self.report = args, out_formats, report
        self.closed = args.coords == "closed"
        self.need_df = report is not None or "parquet" in out_formats

    def _src(self, i: int, ext: str) -> str:
        return os.path.join(self.work, str(i), f"predictions.{ext}")

    def _python_files(self, df, out_dir: str, fasta_label: str) -> None:
        """Parquet and report.html (from the engine's TSV) into ``out_dir``."""
        if "parquet" in self.out_formats:
            from .parquet_schema import save_predictions

            save_predictions(
                df, os.path.join(out_dir, "predictions.parquet"), coords=self.args.coords.replace("-", "_")
            )
        if self.report is not None:
            self.report(df, os.path.join(out_dir, "report.html"), fasta_label)


class _Moved(_Outputs):
    """One set of files per genome (``--per-genome``, or the single input of a run): the engine's files moved in."""

    def __init__(self, work, produced, internal_tsv, out_dirs, fasta_files, **kw):
        super().__init__(work, produced, internal_tsv, **kw)
        self.out_dirs, self.fasta_files = out_dirs, fasta_files

    def add(self, i: int, rec: dict) -> None:
        out_dir = self.out_dirs[i]
        for ext in self.produced:
            if not (ext == "tsv" and self.internal_tsv):
                os.replace(self._src(i, ext), os.path.join(out_dir, f"predictions.{ext}"))
        if self.need_df:
            tsv = self._src(i, "tsv") if self.internal_tsv else os.path.join(out_dir, "predictions.tsv")
            fasta = self.fasta_files[i]
            self._python_files(read_table(tsv, os.path.basename(fasta), self.closed), out_dir, fasta)
        shutil.rmtree(os.path.join(self.work, str(i)), ignore_errors=True)

    def close(self) -> None:
        pass

    def abort(self) -> None:
        pass  # (the genomes finished before a failure keep their folders, as on the Python backend)


class _Pooled(_Outputs):
    """All genomes in one set of files, as the Python backend pools them: one header, gene ids counted on across
    the inputs, per-gene FASTA ids ``{file stem}|{contig}_{rank}``."""

    MARKERS = {"gff3": b"\tID=gene_", "bed": b"\tgene_", "faa": b" gene_id=gene_", "ffn": b" gene_id=gene_"}

    def __init__(self, work, produced, internal_tsv, output_dir, fasta_label, stems, **kw):
        super().__init__(work, produced, internal_tsv, **kw)
        self.output_dir, self.fasta_label, self.stems = output_dir, fasta_label, stems
        self.files = {
            ext: open(os.path.join(output_dir, f"predictions.{ext}"), "wb")
            for ext in produced
            if not (ext == "tsv" and internal_tsv)
        }
        self.offset = 0
        self.frames = []

    def add(self, i: int, rec: dict) -> None:
        for ext, out in self.files.items():
            with open(self._src(i, ext), "rb") as f:
                data = f.read()
            if ext in ("tsv", "csv", "gff3") and i > 0:  # the header once (a GFF3's ##gff-version line)
                data = data[data.find(b"\n") + 1 :]
            if ext in ("faa", "ffn") and data:
                prefix = self.stems[i].encode() + b"|"
                data = b">" + prefix + data[1:].replace(b"\n>", b"\n>" + prefix)
            if ext in self.MARKERS:
                data = renumber(data, self.MARKERS[ext], self.offset)
            out.write(data)
        self.offset += int(rec["genes"])
        if self.need_df:
            self.frames.append(read_table(self._src(i, "tsv"), os.path.basename(rec["fasta"]), self.closed))
        shutil.rmtree(os.path.join(self.work, str(i)), ignore_errors=True)

    def abort(self) -> None:
        """A failed run: no partial pooled file left behind."""
        for out in self.files.values():
            out.close()
            os.remove(out.name)

    def close(self) -> None:
        for out in self.files.values():
            out.close()
        if self.need_df:
            import pandas as pd

            frames = [f for f in self.frames if len(f)] or self.frames[:1]  # (genomes without calls add nothing)
            self._python_files(pd.concat(frames, ignore_index=True), self.output_dir, self.fasta_label)


def _preload(out_formats: Sequence[str], report) -> None:
    """Import what the Parquet file and report.html are written with, while the engine starts; a failed import is
    left to where the module is used."""
    names = ["pandas"] + ["pyarrow.parquet"] * ("parquet" in out_formats) + [f"{__package__}.report"] * bool(report)
    for name in names:
        with suppress(Exception):
            importlib.import_module(name)


@contextmanager
def _abort_on_error(sink):
    try:
        yield
    except BaseException:
        sink.abort()
        raise


@contextmanager
def _stop_on_signals():
    """SIGTERM and SIGHUP stop the run as Ctrl-C does (the engine killed, the partial output removed), unless they
    are ignored (``nohup``)."""

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    old = {}
    if threading.current_thread() is threading.main_thread():
        for s in (signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(s) is signal.SIG_DFL:
                old[s] = signal.signal(s, stop)
    try:
        yield
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def run(
    choice: Choice,
    fasta_files: Sequence[str],
    sizes: Sequence[int],
    *,
    args,
    out_formats: Sequence[str],
    want_faa: bool,
    want_ffn: bool,
    new_display,
    header: Sequence[str],
    out_dirs: Sequence[str] | None,
    stems: Sequence[str],
    report,
    stats: list | None,
) -> tuple:
    """Score ``fasta_files`` with the engine and write the output folder: one set of files per input into
    ``out_dirs`` (``--per-genome``, or a single input), else pooled into ``args.output_dir``. ``report(df, path,
    fasta_label)`` writes a report.html (None: without ``--report``); ``stats`` (``--run-summary``) gets a row per input.
    ``new_display()`` makes the progress display once the engine is launched, which prints the ``header`` lines first.
    Returns the scoring time, from the first genome's start to the last one's files written (the engine load
    excluded, as on the Python backend), and the display."""
    need_df = report is not None or "parquet" in out_formats
    tables = [f for f in out_formats if f in TABLE_FORMATS]
    internal_tsv = need_df and "tsv" not in tables  # what Parquet / the report are written from
    engine_tables = tables + ["tsv"] * internal_tsv
    if engine_tables:
        main = engine_tables[0]
        fmt_flags = ["-f", ",".join(engine_tables)] + ["--faa"] * want_faa + ["--ffn"] * want_ffn
    else:  # per-gene FASTA alone
        main = "faa" if want_faa else "ffn"
        fmt_flags = ["-f", main] + ["--ffn"] * (want_faa and want_ffn)
    produced = engine_tables + ["faa"] * want_faa + ["ffn"] * want_ffn
    partial_on = "--partial-genes" in choice.flags

    work = os.path.abspath(tempfile.mkdtemp(prefix=".dgf_engine_", dir=args.output_dir))
    try:
        jobs = os.path.join(work, "jobs.tsv")
        index_of = {}
        with open(jobs, "w") as f:
            for i, fasta in enumerate(fasta_files):
                out = os.path.join(work, str(i), f"predictions.{main}")
                index_of[out] = i
                f.write(f"{os.path.abspath(fasta)}\t{out}\n")
        cmd = [
            choice.dgf_infer,
            *([] if args.verbose else ["-q"]),
            "--stats",
            *fmt_flags,
            "--coords",
            args.coords,
            "-d",
            str(choice.device),
            "--pipelines",
            "auto",
            *choice.flags,
            "--manifest",
            jobs,
            choice.sidecar,
        ]
        logger.info("Engine: " + " ".join(cmd))
        kw = dict(args=args, out_formats=out_formats, report=report)
        if out_dirs is not None:
            sink = _Moved(work, produced, internal_tsv, out_dirs, fasta_files, **kw)
        else:
            sink = _Pooled(work, produced, internal_tsv, args.output_dir, args.fasta, stems, **kw)
        done: dict[int, dict] = {}
        next_i = 0
        first_start = last_done = None
        per_contig = "--genetic-code" not in choice.flags  # the default (contig), which --stats reports
        with _stop_on_signals(), open(os.path.join(work, "stderr.txt"), "w+") as err, _abort_on_error(sink):
            env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"}  # nvidia-smi's order, as the engine was chosen
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1, env=env)
            try:
                display = new_display()
                with display:
                    for text in header:
                        display.print(text)
                    if need_df:
                        threading.Thread(target=_preload, args=(out_formats, report), daemon=True).start()
                    for line in proc.stdout:
                        if not line.startswith("STATS\t"):
                            if line.strip():
                                logger.info(line.rstrip())
                            continue
                        rec = parse_stats(line)
                        if per_contig and rec["contigs"] and "contig_tables" not in rec:
                            per_contig = False  # said once
                            logger.warning(
                                f"{choice.dgf_infer} is older than this gene_finder and used one genetic code per file "
                                "(--genetic-code file); rebuild it for one per contig"
                            )
                        i = index_of[rec["output"]]
                        now = time.monotonic()
                        start = now - float(rec["ms"]) / 1000
                        first_start = start if first_start is None else min(first_start, start)
                        last_done = now
                        display.file_done(sizes[i], rec["bp"], rec["genes"])
                        done[i] = rec
                        while next_i in done:  # in input order, while the engine scores the next genomes
                            rec = done.pop(next_i)
                            sink.add(next_i, rec)
                            if stats is not None:
                                stats.append(summary_row(os.path.basename(fasta_files[next_i]), rec, partial_on))
                            next_i += 1
                    rc = proc.wait()
                    err.seek(0)
                    messages = err.read().splitlines()
                    if rc != 0 or next_i != len(fasta_files):
                        errors = [m for m in messages if m.startswith("Error")] or messages[-20:]
                        detail = "\n".join(errors) or f"Error: dgf_infer exited with status {rc}"
                        raise SystemExit(f"{detail}\n(the C++ engine failed; --backend python runs on PyTorch)")
                    for m in messages:
                        (logger.warning if "warning" in m.lower() else logger.info)(m)
                    sink.close()
            except BaseException:
                proc.kill()
                proc.wait()
                raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return ((last_done - first_start) if first_start is not None else 0.0), display
