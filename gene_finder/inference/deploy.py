"""``gene-finder deploy``: build, tune and verify the C++/TensorRT engines of a checkpoint for this GPU.

TensorRT engines are specific to a GPU model and TensorRT version, and the fastest encoder tile, fusion batch and
number of concurrent pipelines depend on the GPU. One command, run once per (GPU, checkpoint):

  1. requires ``<ckpt stem>.thresholds.json`` (written by ``gene-finder tune-reranker``) - embedded in the sidecar
     together with ``<ckpt stem>.reranker.bin`` when present, as the exporter always does;
  2. builds candidate engines on this GPU (the exporter ``inference.export.export_tensorrt``: one fusion engine
     per batch size, one encoder engine per tile size);
  3. times them with ``dgf_infer`` on a size-stratified calibration set (``--genomes``; default ``$DGF_EVAL_DIR``,
     else synthetic random genomes) (model load excluded, best of N):
     tile sweep -> fusion-batch sweep -> pipelines 1..N (capped by measured VRAM; stops below --min-gain);
  4. checks that the winner reproduces the PyTorch model (per-candidate scores vs fp32) - fails otherwise;
  5. writes ``<out-root>/<gpu-key>/<ckpt-stem>/`` with the winning engines, ``<ckpt-stem>.singlepass.json`` (with a
     ``tuned`` block that ``dgf_infer --pipelines auto`` reads) and ``deploy.json`` (every measurement);
  6. ``--validate``: the genome benchmark protocol through the deployed engine (``benchmark-genome
     --cpp-sidecar``).

Partial-gene assets (``dgf_infer --partial-genes``): when ``<ckpt-stem>.partial/`` (``v3_bundle.json`` +
``v3_hexamer.bin``) sits next to the checkpoint, or ``--partial-assets DIR`` names one, they are validated (format,
hexamer-table sha256), copied to ``<out>/<ckpt-stem>.partial/`` and recorded in the sidecar's ``partial_genes``
block (method, dir, version, base model, sha256 per file), where ``dgf_infer --partial-genes`` finds them. They
must pass a fidelity check (``cpp_fidelity.check_partial_genes``: on short contigs cut from the median calibration
genome the engine's partial-gene calls equal the Python partial-gene module's on the same raw rows), recorded as
``partial_genes.cpp_fidelity``; otherwise the engine is deployed without them and deploy fails. With assets the
tuned config is also timed on the calibration set with and without ``--partial-genes`` (interleaved, best of 2)
into ``tuned.partial_genes_overhead`` (skipped on failure or with ``--no-partial-overhead``). Without assets
nothing changes.

    gene-finder deploy                                       # the default model, once per GPU
    gene-finder deploy --model c032 --genomes my_genomes/    # a speed preset, timed on your own genomes
    gene-finder predict genome.fasta                         # then runs on the deployed engine
"""

from __future__ import annotations

import argparse
import glob
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from gene_finder.cli_common import add_model_or_ckpt, checkpoint, finish, removed_option
from gene_finder.utils import default_paths
from gene_finder.utils.hashing import sha256_file

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXPORTER_MODULE = "gene_finder.inference.export.export_tensorrt"  # run as `python -m` (in the package: works installed)
DEFAULT_DGF_INFER = default_paths.default_dgf_infer()
DEFAULT_GENOMES = default_paths.EVAL_DIR  # benchmark-genome's default eval set ($DGF_EVAL_DIR)


PARTIAL_FORMAT = "dgf-v3-bundle"


def find_partial_assets(ckpt, explicit=None):
    """Partial-gene assets for ``ckpt``: ``explicit`` (a dir, or ``"none"`` to skip) else ``<ckpt-stem>.partial/``.

    Returns ``(dir, bundle_dict)`` or ``None`` when there are none. Exits on an explicit dir that is missing or on
    assets that fail validation (unknown format, hexamer table missing or not matching the sha256 in the bundle)."""
    if explicit and explicit.lower() == "none":
        return None
    d = os.path.abspath(explicit) if explicit else os.path.splitext(ckpt)[0] + ".partial"
    bpath = os.path.join(d, "v3_bundle.json")
    if not os.path.isfile(bpath):
        if explicit:
            sys.exit(f"--partial-assets {explicit}: no v3_bundle.json there")
        return None
    with open(bpath) as fh:
        bundle = json.load(fh)
    if bundle.get("format") != PARTIAL_FORMAT:
        sys.exit(f"{bpath}: not a {PARTIAL_FORMAT} (format={bundle.get('format')!r})")
    hexp = os.path.join(d, bundle.get("hexamer_table", "v3_hexamer.bin"))
    if not os.path.isfile(hexp):
        sys.exit(f"partial-gene assets {d}: missing {os.path.basename(hexp)}")
    if bundle.get("hexamer_table_sha256") and sha256_file(hexp) != bundle["hexamer_table_sha256"]:
        sys.exit(f"partial-gene assets {d}: {os.path.basename(hexp)} does not match the bundle's sha256")
    return d, bundle


def install_partial_assets(src, bundle, out, stem):
    """Copy the assets into ``<out>/<stem>.partial/`` and return the sidecar ``partial_genes`` block."""
    dst = os.path.join(out, f"{stem}.partial")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    names = ["v3_bundle.json", bundle.get("hexamer_table", "v3_hexamer.bin")]
    for n in names:
        shutil.copy(os.path.join(src, n), os.path.join(dst, n))
    files = {n: sha256_file(os.path.join(dst, n)) for n in names}
    return {
        "method": "v3",  # historical name of the partial-gene method: deployed engines read it
        "dir": f"{stem}.partial",  # relative to the sidecar
        "format": bundle.get("format"),
        "version": bundle.get("version"),
        "base_model": bundle.get("base_model"),
        "params": bundle.get("params"),
        "bundle_sha256": files["v3_bundle.json"],
        "files": files,
        "source": src,
    }


def _sh(cmd, env=None):
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}\n{r.stderr[-2500:]}")
    return r


_PROC_GPUS = "/proc/driver/nvidia/gpus"
_DEV_NVIDIA = "/dev/nvidia{}"
_TRT_DISTS = ("tensorrt-cu13-libs", "tensorrt-cu12-libs", "tensorrt", "tensorrt-cu13", "tensorrt-cu12")


def _gpu_name_part(name):
    """A GPU name as engine directory names spell it: non-alphanumeric runs as '_'."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def _gpu_key(name, compute_cap):
    """``<GPU name, non-alphanumeric runs as '_'>_sm<major><minor>``: the GPU part of an engine directory name."""
    return _gpu_name_part(name) + f"_sm{compute_cap.replace('.', '')}"


def _smi_id(device):
    """What ``nvidia-smi -i`` calls CUDA device ``device``: its CUDA_VISIBLE_DEVICES entry (an index or a UUID) when
    that is set, else ``device``; None when CUDA_VISIBLE_DEVICES hides it (empty, -1, too few entries: CUDA stops at
    the first entry that is not a device)."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return str(device)
    entries = []
    for entry in visible.split(","):
        entry = entry.strip()
        if not entry or entry.startswith("-"):
            break
        entries.append(entry)
    return entries[device] if 0 <= device < len(entries) else None


def gpu_info(device):
    import tensorrt as trt

    smi_id = _smi_id(device)
    if smi_id is None:
        raise RuntimeError(f"CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r} hides GPU {device}")
    q = "name,compute_cap,memory.total"
    out = _sh(["nvidia-smi", "-i", smi_id, f"--query-gpu={q}", "--format=csv,noheader,nounits"]).stdout
    name, cc, mem = [x.strip() for x in out.strip().split(",")]
    key = _gpu_key(name, cc) + f"_trt{trt.__version__}"
    return {"name": name, "compute_cap": cc, "memory_mb": int(float(mem)), "trt": trt.__version__, "key": key}


def gpu_identity(device=0):
    """``(name, key)`` of GPU ``device``: its name and the GPU part of :func:`gpu_info`'s ``key`` (without
    ``_trt<version>``), from ``nvidia-smi`` alone: no TensorRT import, no CUDA context. None when ``nvidia-smi`` is
    missing or fails, or CUDA_VISIBLE_DEVICES hides the GPU."""
    smi_id = _smi_id(device)
    if smi_id is None:
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "-i", smi_id, "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 or "," not in r.stdout:
        return None
    name, cc = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")[:2]]
    return name, _gpu_key(name, cc)


def gpu_key(device=0):
    """The GPU part of :func:`gpu_info`'s ``key`` (:func:`gpu_identity`), or None."""
    ident = gpu_identity(device)
    return ident[1] if ident else None


def driver_gpu_name(device=0):
    """The name of GPU ``device`` from the NVIDIA driver's /proc files, without ``nvidia-smi``; None unless certain:
    every GPU is the same model (engines go by model, so which one CUDA calls ``device`` does not matter), the driver
    excludes none, CUDA_VISIBLE_DEVICES leaves the device visible (an index below the GPU count, or a GPU's UUID) and
    its device file may be opened (checked without opening it, which can start the GPU)."""
    smi_id = _smi_id(device)
    try:
        entries = sorted(os.listdir(_PROC_GPUS))
    except OSError:
        return None
    if smi_id is None or not entries:
        return None
    infos = []
    for entry in entries:
        try:
            with open(os.path.join(_PROC_GPUS, entry, "information")) as f:
                infos.append({k.strip(): v.strip() for k, v in (line.split(":", 1) for line in f if ":" in line)})
        except OSError:
            return None
    names = {info.get("Model") for info in infos}
    if len(names) != 1 or None in names or any(info.get("GPU Excluded", "No") != "No" for info in infos):
        return None
    if smi_id.isdigit():
        picked = infos[int(smi_id) : int(smi_id) + 1]
    else:
        picked = [info for info in infos if info.get("GPU UUID", "").startswith(smi_id)]
    if len(picked) != 1 or not picked[0].get("Device Minor", "").isdigit():
        return None
    if not os.access(_DEV_NVIDIA.format(picked[0]["Device Minor"]), os.R_OK | os.W_OK):
        return None
    return names.pop()


def gpu_listed(device=0):
    """Whether the NVIDIA driver lists a GPU and CUDA_VISIBLE_DEVICES leaves CUDA device ``device`` visible, without
    ``nvidia-smi``."""
    try:
        return _smi_id(device) is not None and bool(os.listdir(_PROC_GPUS))
    except OSError:
        return False


def deployed_by_name(name, stem="lean_cl1_edge"):
    """``(key, sidecar)`` of the engine :func:`deployed_sidecar` finds, for a GPU known by its name alone: the one
    directory ``<name>_sm<compute capability>_trt<this TensorRT>``; else None, also without a TensorRT package."""
    trt = installed_trt_version()
    if not trt:
        return None
    root = default_out_root()
    want = re.compile(re.escape(_gpu_name_part(name)) + r"_sm\d+" + re.escape(f"_trt{trt}"))
    try:
        dirs = [d for d in os.listdir(root) if want.fullmatch(d)]
    except OSError:
        return None
    found = [(d, os.path.join(root, d, stem, f"{stem}.singlepass.json")) for d in dirs]
    found = [(d, path) for d, path in found if os.path.isfile(path)]
    if len(found) != 1:
        return None
    d, path = found[0]
    return d[: -len(f"_trt{trt}")], path


def checkpoint_stat(path) -> list:
    """``[device, inode, size, mtime_ns, ctime_ns]`` of a file: the same while nobody writes, replaces or copies it."""
    st = os.stat(path)
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def deployed_anywhere(stem="lean_cl1_edge"):
    """Whether :func:`default_out_root` holds an engine of ``stem`` for any GPU: for this environment's TensorRT
    (:func:`installed_trt_version`), else for any version."""
    trt = installed_trt_version() or "*"
    stem = glob.escape(stem)
    return bool(
        glob.glob(os.path.join(glob.escape(default_out_root()), f"*_trt{trt}", stem, f"{stem}.singlepass.json"))
    )


def installed_trt_version():
    """The TensorRT version of this environment's pip packages (the one a pip-installed ``dgf_infer`` loads and
    ``deploy`` builds with), from the ``<name>-<version>.dist-info`` folders of the site-packages directories on
    ``sys.path`` (not the others: the current directory can hold thousands of files), else from importlib.metadata;
    None when none is installed."""
    found = {}
    for d in sys.path:
        if os.path.basename(os.path.normpath(d)) not in ("site-packages", "dist-packages"):
            continue
        try:
            entries = os.listdir(d or ".")
        except OSError:
            continue
        for e in entries:
            if e.lower().startswith("tensorrt") and e.endswith(".dist-info") and "-" in e:
                if os.path.isfile(os.path.join(d or ".", e, "METADATA")):
                    name, version = e[: -len(".dist-info")].split("-", 1)
                    found.setdefault(re.sub(r"[-_.]+", "-", name).lower(), version)
    for dist in _TRT_DISTS:
        if dist in found:
            return found[dist]
    from importlib import metadata

    for dist in _TRT_DISTS:
        try:
            return metadata.version(dist)
        except metadata.PackageNotFoundError:
            continue
    return None


def _version_key(path):
    """Sort key of an engine directory by its ``_trt<version>`` suffix, numerically (10.16 after 10.8)."""
    m = re.search(r"_trt([0-9.]+)$", os.path.basename(os.path.dirname(os.path.dirname(path))))
    return [int(x) for x in m.group(1).split(".") if x] if m else []


def default_out_root():
    """``gene-finder deploy -o`` default: :func:`default_paths.default_engine_root` (``$DGF_ENGINE_ROOT``,
    else ``<repo>/outputs/rt_engines`` in a checkout, else the per-user folder of a pip install)."""
    return default_paths.default_engine_root()


def deployed_sidecar(repo=None, stem="lean_cl1_edge", device=0, key=None):
    """The ``<stem>.singlepass.json`` that ``gene-finder deploy`` installed for GPU ``device`` (``key``: its
    :func:`gpu_key`, when known) under ``<root>/<gpu key>_trt<version>/<stem>/``, or None: the one of this
    environment's TensorRT (:func:`installed_trt_version`; an engine loads only in the TensorRT that built it), else,
    with no TensorRT package installed, the last version. ``root`` is ``<repo>/outputs/rt_engines`` when ``repo`` is
    given, else :func:`default_out_root`."""
    key = key or gpu_key(device)
    if key is None:
        return None
    root = os.path.join(str(repo), "outputs", "rt_engines") if repo is not None else default_out_root()
    trt = installed_trt_version()
    if trt:
        path = os.path.join(root, f"{key}_trt{trt}", stem, f"{stem}.singlepass.json")
        return path if os.path.isfile(path) else None
    found = glob.glob(os.path.join(root, f"{key}_trt*", stem, f"{stem}.singlepass.json"))
    return max(found, key=_version_key) if found else None


def _build_stamp(ckpt, precision, info, timing_iterations=1):
    """What the candidate engines in build/ depend on. A retrained checkpoint keeps its name, so hash it."""
    stamp = {"ckpt_sha256": sha256_file(ckpt), "precision": precision, "trt": info["trt"], "gpu": info["key"]}
    if timing_iterations != 1:
        stamp["timing_iterations"] = timing_iterations
    return stamp


def _refresh_post_process(sc, ckpt):
    """Re-read the sidecar's post-processing fields from the checkpoint's CURRENT sidecars, exactly as the exporter
    writes them: length bins (plain + GBM), the GBM tuning rule and the re-ranker. Candidate sidecars in build/
    (kept by --keep-candidates, or resumed) carry the values of the export that built them, and
    ``tune-reranker`` may have rewritten ``<ckpt stem>.thresholds.json`` / ``.reranker.bin`` since; the engines do
    not depend on these fields, so they are refreshed instead of rebuilding."""
    from gene_finder.inference.thresholds_sidecar import (
        load_gbm_tuning_rule,
        load_length_threshold_bins,
        thresholds_sidecar_path,
    )

    for k in ("length_threshold_bins", "length_threshold_bins_gbm", "gbm_tuning", "reranker"):
        sc.pop(k, None)
    thr = thresholds_sidecar_path(ckpt)
    if os.path.exists(thr):
        sc["length_threshold_bins"] = [list(b) for b in load_length_threshold_bins(thr)]
        sc["length_threshold_bins_gbm"] = [list(b) for b in load_length_threshold_bins(thr, gbm=True)]
        rule = load_gbm_tuning_rule(thr)
        if rule:
            sc["gbm_tuning"] = rule
    rr = os.path.splitext(ckpt)[0] + ".reranker.bin"
    if os.path.exists(rr):
        sc["reranker"] = os.path.abspath(rr)
    return sc


def install_reranker(sc, out, stem):
    """Copy the sidecar's re-ranker next to the engine and name it relative to the sidecar (like the engines and
    ``partial_genes.dir``), so a moved or copied engine directory keeps its re-ranker. The C++ engine resolves a
    relative ``reranker`` against the sidecar's directory and reads an absolute one (a plain export writes it) as is."""
    rr = sc.get("reranker")
    if not rr:
        return sc
    name = f"{stem}.reranker.bin"
    dst = os.path.join(out, name)
    if os.path.abspath(rr) != os.path.abspath(dst):
        shutil.copy(rr, dst)
    sc["reranker"] = name
    return sc


def _fresh_build_dir(build, stamp):
    """Reuse build/ (resume an interrupted deploy) only if it was built for exactly ``stamp``; else wipe it."""
    path = os.path.join(build, "stamp.json")
    try:
        with open(path) as f:
            same = json.load(f) == stamp
    except (OSError, ValueError):
        same = False
    if not same and os.path.isdir(build):
        print(f"[deploy] discarding stale candidate engines in {build}", flush=True)
        shutil.rmtree(build)
    os.makedirs(build, exist_ok=True)
    with open(path, "w") as f:
        json.dump(stamp, f, indent=2)


class _VramPeak:
    """Peak device memory used (MiB) while a block runs (``nvidia-smi -i device``: a physical index or a GPU UUID)."""

    def __init__(self, device):
        self.device, self.peak, self._stop = device, 0, False

    def _used(self):
        r = subprocess.run(
            ["nvidia-smi", "-i", str(self.device), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        v = r.stdout.strip()
        return int(v) if v.isdigit() else 0

    def __enter__(self):
        self.base = self._used()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, self._used())
            time.sleep(0.05)

    def __exit__(self, *exc):
        self._stop = True
        self._t.join()


# FASTA extensions accepted in a --genomes directory (dgf_infer and the Python reader also take them gzipped)
FASTA_EXTS = (".fasta", ".fa", ".fna", ".fas", ".fsa")


def _list_fastas(genome_dir):
    """FASTA files directly in ``genome_dir`` (``*.fasta`` / ``.fa`` / ``.fna`` / ``.fas`` / ``.fsa``, each also
    ``.gz``), sorted by name; ``[]`` for a missing directory."""
    if not genome_dir or not os.path.isdir(genome_dir):
        return []
    exts = FASTA_EXTS + tuple(e + ".gz" for e in FASTA_EXTS)
    return sorted(
        os.path.join(genome_dir, f)
        for f in os.listdir(genome_dir)
        if f.lower().endswith(exts) and os.path.isfile(os.path.join(genome_dir, f))
    )


def _calibration_set(genome_dir, n):
    """``n`` size-stratified FASTAs of ``genome_dir`` (smallest .. largest by file size; ``n == 1``: the median)."""
    if n < 1:
        raise ValueError("--n-calib must be >= 1")
    fs = sorted(_list_fastas(genome_dir), key=os.path.getsize)
    if not fs:
        raise FileNotFoundError(
            f"no genome FASTA (*{', *'.join(FASTA_EXTS)}, optionally .gz) in {genome_dir} (--genomes)"
        )
    if len(fs) <= n:
        return fs
    if n == 1:
        return [fs[len(fs) // 2]]  # the median-size genome
    return [fs[round(i * (len(fs) - 1) / (n - 1))] for i in range(n)]


SYNTHETIC_MIN_BP, SYNTHETIC_MAX_BP = 500_000, 5_000_000


def synthetic_calibration_set(out_dir, n, seed=0):
    """Write ``n`` random genomes (one contig each, 0.5-5 Mbp, GC 30-70 %) to ``out_dir`` and return their paths.

    The fallback when no real genomes are available: engine timing and the fidelity checks need sequence of
    realistic size, not real genes (``--validate`` does, and refuses this set). Deterministic for a given seed;
    existing files of the right size are reused."""
    import numpy as np

    if n < 1:
        raise ValueError("--n-calib must be >= 1")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i in range(n):
        frac = i / (n - 1) if n > 1 else 0.5
        length = int(SYNTHETIC_MIN_BP + frac * (SYNTHETIC_MAX_BP - SYNTHETIC_MIN_BP))
        gc = 0.3 + 0.4 * frac
        path = os.path.join(out_dir, f"synthetic_{i:02d}_{length}.fasta")
        if not os.path.exists(path):
            rng = np.random.default_rng(seed + i)
            p = np.array([(1 - gc) / 2, gc / 2, gc / 2, (1 - gc) / 2])
            seq = np.frombuffer(b"ACGT", dtype=np.uint8)[rng.choice(4, size=length, p=p)].tobytes().decode()
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                f.write(f">synthetic_{i}\n")
                for j in range(0, length, 80):
                    f.write(seq[j : j + 80] + "\n")
            os.replace(tmp, path)
        paths.append(path)
    return paths


def resolve_calibration_set(genomes, n, scratch, validate=False):
    """The calibration FASTAs for ``deploy``: ``(paths, source)``.

    ``genomes`` given (``--genomes``): its FASTAs, an error when there are none. Not given: the genomes of
    ``$DGF_EVAL_DIR`` when that directory has any, else a synthetic set written under ``scratch``. ``validate``
    (the F1 check needs real genomes with a GFF each) refuses the synthetic fallback with a message naming
    ``--genomes``."""
    if genomes:
        return _calibration_set(genomes, n), genomes
    if _list_fastas(DEFAULT_GENOMES):
        return _calibration_set(DEFAULT_GENOMES, n), DEFAULT_GENOMES
    if validate:
        raise FileNotFoundError(
            f"--validate scores the engine against reference annotations: pass --genomes DIR with genome FASTAs "
            f"and a {{name}}.gff next to each (no genomes in the default {DEFAULT_GENOMES}, $DGF_EVAL_DIR)"
        )
    return synthetic_calibration_set(os.path.join(scratch, "synthetic_genomes"), n), "synthetic"


def _time_run(dgf_infer, sidecar, fastas, pipelines, workdir, extra=("--no-partial-genes",)):
    from gene_finder.inference.cpp_manifest import predictions_ms, run_manifest

    r, _ = run_manifest(dgf_infer, sidecar, fastas, workdir, ["--pipelines", pipelines, *extra])
    ms = predictions_ms(r.stdout)
    if ms is None:
        raise RuntimeError("could not parse dgf_infer timing:\n" + r.stdout[-1500:])
    return ms


def measure_partial_overhead(dgf_infer, sidecar, fastas, pipelines, workdir, reps=2):
    """Wall time of the tuned config on the timing genome set with and without ``--partial-genes``.

    One warm-up, then ``reps`` interleaved plain / ``--partial-genes`` runs (interleaving cancels clock and
    power-cap drift); the minimum of each. Returns the sidecar's ``tuned.partial_genes_overhead`` block."""
    flag = ("--partial-genes",)
    _time_run(dgf_infer, sidecar, fastas, pipelines, workdir, extra=flag)  # warm-up (clocks, assets, page cache)
    plain, part = [], []
    for _ in range(max(1, reps)):
        plain.append(_time_run(dgf_infer, sidecar, fastas, pipelines, workdir))
        part.append(_time_run(dgf_infer, sidecar, fastas, pipelines, workdir, extra=flag))
    ms0, ms1 = min(plain), min(part)
    return {
        "ms_complete": round(ms0, 1),
        "ms_partial_genes": round(ms1, 1),
        "overhead_pct": round(100.0 * (ms1 / ms0 - 1.0), 1),
        "genomes": len(fastas),
        "pipelines": pipelines,
        "reps": max(1, reps),
    }


def try_partial_overhead(dgf_infer, sidecar, fastas, pipelines, workdir, reps=2):
    """:func:`measure_partial_overhead`, or ``None`` (logged) if a run fails: the field is optional."""
    try:
        ov = measure_partial_overhead(dgf_infer, sidecar, fastas, pipelines, workdir, reps=reps)
    except Exception as e:  # engine refused --partial-genes, crash, unparsable timing
        print(f"[partial] overhead timing skipped: {str(e)[-500:]}", flush=True)
        return None
    print(
        f"[partial] overhead on {ov['genomes']} genomes: {ov['ms_complete']:.1f} -> {ov['ms_partial_genes']:.1f} ms "
        f"({ov['overhead_pct']:+.1f}%)",
        flush=True,
    )
    return ov


def _load_exporter():
    return importlib.import_module(EXPORTER_MODULE)


def _gpu_index(value: str) -> int:
    """``--device`` here is one GPU, not a torch device: cuda:0 and 0 both mean the same card."""
    text = str(value).strip().lower()
    text = text[5:] if text.startswith("cuda:") else ("0" if text == "cuda" else text)
    if not text.isdigit():
        raise argparse.ArgumentTypeError(f"not a GPU: {value} (an engine is built on a GPU; use 0, or cuda:0)")
    return int(text)


def build_parser() -> argparse.ArgumentParser:
    """The ``gene-finder deploy`` argument parser."""
    ap = argparse.ArgumentParser(
        prog="gene-finder deploy",
        description=(
            "Build, time and verify the C++/TensorRT engines of a checkpoint for this\n"
            "GPU.\n\n"
            "An engine is specific to a GPU model and a TensorRT version, and the fastest\n"
            "tile, batch and pipeline count depend on the GPU, so this is run once per\n"
            "(GPU, checkpoint). It builds the candidate engines, times them on a\n"
            "calibration set, checks the winner against the PyTorch model, and writes it\n"
            "with its sidecars where predict looks for them. Partial-gene assets beside\n"
            "the checkpoint are validated, copied and timed as well.\n\n"
            "The whole procedure, and what each file is: wiki/Cpp-Engine.md."
        ),
        epilog=(
            "examples:\n"
            "  gene-finder deploy                        the default model, once per GPU\n"
            "  gene-finder deploy --model c032           a speed preset\n"
            "  gene-finder deploy --genomes my_genomes/  timed on your own genomes\n"
            "  gene-finder predict genome.fasta          then runs on the deployed engine"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_model_or_ckpt(ap, ckpt_default=default_paths.DEFAULT_CKPT, ckpt_help="The checkpoint to build engines "
                      "for: a single-pass GeneModel .pt. Default: the bundled model.")  # fmt: skip
    ap.add_argument(
        "-o",
        "--output-dir",
        dest="out_root",
        metavar="DIR",
        default=default_out_root(),
        help="Directory the engines and their sidecars are written into. Default: $DGF_ENGINE_ROOT, else outputs/"
        "rt_engines in a clone, else ~/.local/share/deepgenefinder/engines.",
    )
    removed_option(ap, "--out-root", instead="-o/--output-dir")
    ap.add_argument(
        "--genomes",
        default=None,
        help="Directory of genome FASTAs (.fasta/.fa/.fna/.fas/.fsa, optionally .gz) the engines are timed and "
        "checked on; --validate also needs a {name}.gff per genome. Default: $DGF_EVAL_DIR when it holds genomes, "
        "else a synthetic random-sequence set (timing only; refused by --validate).",
    )
    ap.add_argument(
        "--n-calib", dest="calib_n", type=int, default=12, help="Genomes (size-stratified) used for timing."
    )
    removed_option(ap, "--calib-n", instead="--n-calib")
    ap.add_argument(
        "--tiles",
        metavar="LIST",
        default="32768,65536,131072,262144",
        help="Tile sizes (bp per chunk) tried when the engines are timed, comma-separated.",
    )
    ap.add_argument(
        "--batches",
        metavar="LIST",
        default="2048,4096,8192",
        help="Batch sizes tried when the engines are timed, comma-separated.",
    )
    ap.add_argument(
        "--max-pipelines", type=int, default=8, help="Upper bound on the concurrent pipelines the tuner may choose."
    )
    ap.add_argument("--reps", type=int, default=3, help="Timing repeats per (tile, batch) pair; the median is kept.")
    ap.add_argument("--min-gain", type=float, default=0.02, help="Stop adding pipelines below this gain.")
    ap.add_argument(
        "--precision", default="fp16", choices=["fp16", "bf16", "fp32"], help="Engine precision to build and time."
    )
    ap.add_argument(
        "--timing-iterations",
        type=int,
        default=1,
        help="Times TensorRT times each candidate kernel while building (default: 1, TensorRT's own). "
        "8 gives steadier, often faster engines at a longer deploy; the outputs are unchanged.",
    )
    ap.add_argument(
        "--device",
        type=_gpu_index,
        default=None,
        help="Which GPU to build for, spelled as elsewhere (cuda:0) or as a bare index; they are numbered as "
        "nvidia-smi numbers them. Default: the first GPU CUDA_VISIBLE_DEVICES lists, else 0.",
    )
    ap.add_argument(
        "--dgf-infer",
        default=DEFAULT_DGF_INFER,
        help="The dgf_infer binary to tune and verify (default: the installed one).",
    )
    ap.add_argument(
        "--validate",
        action="store_true",
        help="Run benchmark-genome --cpp-sidecar on --genomes ({name}.fasta + {name}.gff pairs).",
    )
    ap.add_argument(
        "--keep-candidates", action="store_true", help="Keep every built engine (default: the winner only)."
    )
    ap.add_argument(
        "--partial-assets",
        default=None,
        help="Partial-gene assets dir (v3_bundle.json + v3_hexamer.bin) to deploy with the engine. Default: "
        "<ckpt-stem>.partial/ next to the checkpoint when present; 'none' to skip.",
    )
    ap.add_argument(
        "--no-partial-overhead",
        action="store_true",
        help="Skip timing the tuned config with --partial-genes (sidecar tuned.partial_genes_overhead).",
    )
    return finish(ap)


def _build_fusion_engines(ckpt, build, tile, batches, precision, env):
    """Export one fusion engine per batch size into ``build/`` (the exporter also writes the pool constants and a
    sidecar); an engine already there is reused."""
    for b in batches:
        base = os.path.join(build, f"b{b}")
        if not os.path.exists(base + ".fusion.engine"):
            print(f"[build] fusion batch {b}", flush=True)
            _sh(
                [
                    sys.executable,
                    "-m",
                    EXPORTER_MODULE,
                    "--ckpt",
                    ckpt,
                    "-o",
                    base + ".engine",
                    "--tile",
                    str(tile),
                    "-b",
                    str(b),
                    "--precision",
                    precision,
                    "--no-verify-cpp",
                    "--no-masked-encoder",  # built once below, checked against the chosen tile's encoder
                ],
                env=env,
            )


def _build_encoder_engines(et, ckpt, build, tiles, precision):
    """Build one encoder engine per tile into ``build/`` (reusing those already there). Returns the BN-fused CPU
    model when one had to be loaded, else None."""
    model = None
    for t in tiles:
        enc = os.path.join(build, f"t{t}.encoder.engine")
        if os.path.exists(enc):
            continue
        if model is None:
            from gene_finder.inference.checkpoint_loader import load_model

            model = et.fuse_bn_recursively(load_model(ckpt, device="cpu"))
        _, fp16_out, hwc8 = et.encoder_io(model, precision)
        print(f"[build] encoder tile {t}", flush=True)
        onnx_path = os.path.join(build, f"t{t}.encoder.onnx")
        et.export_encoder_onnx(model, onnx_path, t, hwc8=hwc8)
        et.build_encoder_engine(onnx_path, enc, t, precision, 4, fp16_out=fp16_out, hwc8=hwc8)
        os.remove(onnx_path)
    return model


def _check_partial_genes(a, final, final_path, partial, fastas, best_p, scratch, log, out):
    """Partial-gene fidelity: the deployed engine must accept the assets (format, the thresholds / bins the bundle was
    fitted under) and its ``--partial-genes`` calls must equal the Python partial-gene module's on the same raw rows
    (short contigs cut from the median calibration genome). On failure the engine stays deployed without them and
    the run exits; otherwise the tuned config's ``--partial-genes`` overhead is timed (unless
    ``--no-partial-overhead``)."""
    from gene_finder.inference.export.cpp_fidelity import check_partial_genes

    pdir = os.path.join(out, final["partial_genes"]["dir"])
    try:
        pfid = check_partial_genes(final_path, a.dgf_infer, pdir, fasta=fastas[len(fastas) // 2])
    except Exception as e:  # engine refused the assets / crashed
        pfid = {"ok": False, "error": str(e)[-1500:]}
    final["partial_genes"]["cpp_fidelity"] = {
        k: (round(v, 6) if isinstance(v, float) and k != "max_abs_prob_diff" else v) for k, v in pfid.items()
    }
    log["partial_genes"] = final["partial_genes"]
    print(
        f"[partial] assets {partial[0]} -> {final['partial_genes']['dir']}; fidelity: "
        + (
            f"{pfid.get('n_contigs')} contigs, {pfid.get('n_calls')} calls ({pfid.get('n_partial')} partial), "
            f"{pfid.get('contigs_mismatch')} mismatching, max|dp| {pfid.get('max_abs_prob_diff', 0):.1e}"
            if "error" not in pfid
            else pfid["error"]
        )
        + f" -> {'OK' if pfid['ok'] else 'FAIL'}",
        flush=True,
    )
    if not pfid["ok"]:
        del final["partial_genes"]
        json.dump(final, open(final_path, "w"), indent=2)
        shutil.rmtree(pdir, ignore_errors=True)
        json.dump(log, open(os.path.join(out, "deploy.json"), "w"), indent=2)
        sys.exit(
            "the partial-gene assets failed the C++-vs-Python fidelity check - engine deployed without them "
            "(see deploy.json)"
        )
    if not a.no_partial_overhead:
        ov = try_partial_overhead(a.dgf_infer, final_path, fastas, best_p, scratch, reps=min(a.reps, 2))
        if ov is not None:
            final["tuned"]["partial_genes_overhead"] = ov
    json.dump(final, open(final_path, "w"), indent=2)


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.model is not None:
        try:
            a.ckpt = default_paths.model_ckpt(a.model)
        except (ValueError, FileNotFoundError) as e:
            sys.exit(f"--model: {e}")

    if a.timing_iterations < 1:
        raise SystemExit("Error: --timing-iterations must be >= 1")
    ckpt = os.path.abspath(checkpoint(a.ckpt))
    stem = os.path.splitext(os.path.basename(ckpt))[0]
    thr = os.path.splitext(ckpt)[0] + ".thresholds.json"
    if not os.path.exists(thr):
        sys.exit(f"Error: missing {thr}: run `gene-finder tune-reranker --ckpt {a.ckpt}` first")
    if not os.path.exists(a.dgf_infer):
        sys.exit(
            f'Error: dgf_infer not found: {a.dgf_infer} (the C++ engine: pip install "deepgenefinder[cuda13]", or [cuda12]; '
            "from a clone, build gene_finder_cpp or pass --dgf-infer)"
        )
    partial = find_partial_assets(ckpt, a.partial_assets)  # validated up front: fail before the long build
    device = str(a.device) if a.device is not None else _smi_id(0)
    if device is None:
        sys.exit(f"Error: CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']!r} hides every GPU (pass --device)")
    # engines are built and timed on this GPU; PCI order so CUDA's index matches nvidia-smi -i (gpu_info)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    # every dgf_infer run here is a measurement (wall time, peak VRAM, fidelity): keep the GPU context release
    # inside the process so the next run starts on a fully freed device
    os.environ["DGF_DEFERRED_TEARDOWN"] = "0"
    try:
        info = gpu_info(0)  # the one GPU CUDA_VISIBLE_DEVICES now shows
    except ImportError as e:
        sys.exit(f"Error: deploy builds TensorRT engines and cannot import tensorrt ({e}): see `gene-finder check-gpu`")
    except (OSError, RuntimeError) as e:  # no nvidia-smi, or it does not know the device
        sys.exit(f"Error: --device {device}: cannot read the GPU with nvidia-smi ({e})")
    import torch  # the engines are exported from the PyTorch model, and checked against it on the GPU

    if not torch.cuda.is_available():
        sys.exit(
            f"Error: this PyTorch has no CUDA (torch {torch.__version__}), which deploy needs to check the engines "
            "it builds against the model: install a CUDA build, and see `gene-finder check-gpu`"
        )
    out = os.path.join(a.out_root, info["key"], stem)
    build = os.path.join(out, "build")
    os.environ["DGF_TRT_TIMING_ITERATIONS"] = str(a.timing_iterations)  # in-process builds and exporter processes
    _fresh_build_dir(build, _build_stamp(ckpt, a.precision, info, a.timing_iterations))
    tiles = [int(x) for x in a.tiles.split(",")]
    batches = [int(x) for x in a.batches.split(",")]
    env = dict(os.environ, PYTHONPATH=REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    log = {
        "gpu": info,
        "checkpoint": ckpt,
        "checkpoint_stat": checkpoint_stat(ckpt),
        "checkpoint_sha256": sha256_file(ckpt),  # predict runs the engine only for this checkpoint
        "precision": a.precision,
        "measurements": [],
    }
    print(f"[deploy] {stem} on {info['name']} (sm {info['compute_cap']}, TRT {info['trt']}) -> {out}", flush=True)

    # ---- build: fusion engines per batch (the exporter also writes pool constants + a sidecar) ------------
    _build_fusion_engines(ckpt, build, tiles[0], batches, a.precision, env)
    template = json.load(open(os.path.join(build, f"b{batches[0]}.singlepass.json")))
    _refresh_post_process(template, ckpt)

    # ---- build: encoder engines per tile -----------------------------------------------------------------
    et = _load_exporter()
    model = _build_encoder_engines(et, ckpt, build, tiles, a.precision)

    # The fused kernels the C++ runs instead of engines (fused narrow encoder / fusion network) are part of the
    # timed configurations, so the sweeps measure what is deployed; the engines alone are kept for the fidelity
    # check (and installed: the fallback when a GPU cannot run a fused kernel).
    if model is None:
        from gene_finder.inference.checkpoint_loader import load_model

        model = load_model(ckpt, device="cpu")
    from gene_finder.inference.export import export_single_pass as esp

    fused_keys = {}
    if esp.fused_encoder_supported(model):
        fused_keys.update(esp.write_fused_encoder(model, os.path.join(build, "fused_encoder.bin")))
    if template.get("fused_up_pool") and esp.fused_head_supported(model):
        fused_keys.update(esp.write_fused_head(model, os.path.join(build, "fused_head.bin")))

    def sidecar(t, b, fused=True):
        d = json.loads(json.dumps(template))
        d["geometry"]["tile"], d["geometry"]["step"] = t, t - 2 * d["geometry"]["halo"]
        d["engines"] = {"encoder": f"t{t}.encoder.engine", "fusion": f"b{b}.fusion.engine"}
        if "pool_const" in d:
            d["pool_const"] = f"b{b}.pool.bin"
        d["fusion_batch"] = b
        if fused:
            d.update(fused_keys)
        p = os.path.join(build, f"cfg_t{t}_b{b}{'' if fused else '_engines'}.singlepass.json")
        json.dump(d, open(p, "w"), indent=2)
        return p

    scratch = os.path.join(build, "runs")
    try:
        fastas, calib_source = resolve_calibration_set(a.genomes, a.calib_n, build, validate=a.validate)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[deploy] {e}")
    log["calib_source"] = calib_source
    if calib_source == "synthetic":
        print(
            f"[deploy] no --genomes and no genomes in {DEFAULT_GENOMES}: timing on {len(fastas)} synthetic genomes "
            "(pass --genomes DIR with real genomes for tuning closer to your data)",
            flush=True,
        )

    def measure(t, b, p, stage):
        sc = sidecar(t, b)
        _time_run(a.dgf_infer, sc, fastas, p, scratch)  # warm-up (clocks, page cache)
        ms = min(_time_run(a.dgf_infer, sc, fastas, p, scratch) for _ in range(a.reps))
        log["measurements"].append({"stage": stage, "tile": t, "batch": b, "pipelines": p, "ms": ms})
        print(f"  {stage:6s} tile={t:<7d} batch={b:<5d} pipelines={p}  {ms:8.1f} ms", flush=True)
        return ms

    # ---- sweeps ---------------------------------------------------------------------------------------------
    b0 = 4096 if 4096 in batches else batches[len(batches) // 2]
    print("[tune] encoder tile", flush=True)
    best_t = min(tiles, key=lambda t: measure(t, b0, 2, "tile"))
    if "head_fused" in fused_keys:  # the fused fusion network sets its own batch
        best_b = b0
        print(f"[tune] fusion batch: {b0} (not swept: the fused fusion network replaces the engine)", flush=True)
    else:
        print("[tune] fusion batch", flush=True)
        best_b = min(batches, key=lambda b: measure(best_t, b, 2, "batch"))
    print("[tune] pipelines", flush=True)
    with _VramPeak(device) as vram:
        best_ms = measure(best_t, best_b, 1, "pipes")
        if partial is not None:  # the default run's peak: partial genes on
            try:
                _time_run(a.dgf_infer, sidecar(best_t, best_b), fastas, 1, scratch, ("--partial-assets", partial[0]))
            except RuntimeError as e:
                print(f"[tune] peak VRAM with partial genes not measured: {str(e)[-500:]}", flush=True)
    peak_mb = max(256, vram.peak - vram.base)
    cap = max(1, min(a.max_pipelines, int((info["memory_mb"] - vram.base - 512) // peak_mb)))
    best_p = 1
    for p in range(2, cap + 1):
        ms = measure(best_t, best_b, p, "pipes")
        if ms >= best_ms * (1 - a.min_gain):
            break
        best_p, best_ms = p, ms

    # ---- fidelity: the deployed engines must reproduce the PyTorch model ------------------------------------
    from gene_finder.inference.export.cpp_fidelity import check_engine

    fid = check_engine(sidecar(best_t, best_b, fused=False), model.to("cuda"), a.dgf_infer, precision=a.precision)
    print(
        f"[fidelity] corr {fid['corr']:.6f}, mean|d| {fid['mean_abs']:.2e}, max|d| {fid['max_abs']:.2e}, flips@0.5 {fid['flips_at_0.5']} / "
        f"{fid['n']} -> {'OK' if fid['ok'] else 'FAIL'}",
        flush=True,
    )
    if not fid["ok"]:
        json.dump(log | {"fidelity": fid}, open(os.path.join(out, "deploy.failed.json"), "w"), indent=2)
        sys.exit("the tuned engine does not reproduce the PyTorch model - not deployed (see deploy.failed.json)")

    # ---- install the winner ---------------------------------------------------------------------------------
    final = json.load(open(sidecar(best_t, best_b, fused=False)))
    if os.path.exists(os.path.join(out, "deploy.json")):
        os.remove(os.path.join(out, "deploy.json"))
    shutil.copy(os.path.join(build, f"t{best_t}.encoder.engine"), os.path.join(out, f"{stem}.encoder.engine"))
    shutil.copy(os.path.join(build, f"b{best_b}.fusion.engine"), os.path.join(out, f"{stem}.fusion.engine"))
    final["engines"] = {"encoder": f"{stem}.encoder.engine", "fusion": f"{stem}.fusion.engine"}
    if "pool_const" in final:
        shutil.copy(os.path.join(build, f"b{best_b}.pool.bin"), os.path.join(out, f"{stem}.pool.bin"))
        final["pool_const"] = f"{stem}.pool.bin"
    install_reranker(final, out, stem)
    # Segment-masked encoder (packs small contig windows into one enqueue in the C++ backend): kept only when
    # bit-identical to the installed encoder, so outputs never change; otherwise the sidecar omits it.
    final.pop("encoder_masked", None)
    _, fp16_out, hwc8 = et.encoder_io(model, a.precision)
    if et.masked_encoder_supported(model, fp16_out, hwc8):
        final.update(
            et.build_masked_encoder(
                model.cpu(),
                os.path.join(out, f"{stem}.encoder_masked.engine"),
                os.path.join(out, f"{stem}.encoder.engine"),
                a.precision,
                4,
            )
        )
    # Fused narrow encoder (C = 4 / 8 towers of the standard geometry): the C++ runs its own fp32 kernel instead of
    # the encoder engines; not bit-identical to them, so the fidelity check below is repeated on the final sidecar.
    final.pop("encoder_fused", None)
    final.pop("head_fused", None)
    fused_bin = os.path.join(out, f"{stem}.encoder_fused.bin")
    head_bin = os.path.join(out, f"{stem}.head_fused.bin")
    if esp.fused_encoder_supported(model):
        final.update(esp.write_fused_encoder(model, fused_bin))
    # Fused fusion network (concat-head up + start models; needs the fused up pool): one fp32 kernel per candidate
    # instead of the fusion engine.
    if final.get("fused_up_pool") and esp.fused_head_supported(model):
        final.update(esp.write_fused_head(model, head_bin))
    final["cpp_fidelity"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in fid.items()}
    final["tuned"] = {
        "gpu": info["name"],
        "key": info["key"],
        "checkpoint": stem,
        "tile": best_t,
        "batch": best_b,
        "pipelines": best_p,
        "peak_vram_mb": int(peak_mb),
        "calib_ms": round(best_ms, 1),
        "calib_genomes": len(fastas),
        "date": time.strftime("%Y-%m-%d %H:%M"),
    }
    final_path = os.path.join(out, f"{stem}.singlepass.json")
    if partial is not None:
        final["partial_genes"] = install_partial_assets(*partial, out, stem)
    json.dump(final, open(final_path, "w"), indent=2)
    if os.path.exists(os.path.join(out, "deploy.failed.json")):
        os.remove(os.path.join(out, "deploy.failed.json"))
    if "encoder_fused" in final or "head_fused" in final:
        ffid = check_engine(final_path, model.to("cuda"), a.dgf_infer, precision=a.precision)
        log["fidelity_fused_kernels"] = ffid
        print(f"[fidelity] fused encoder / head: {ffid}", flush=True)
        if ffid["ok"]:
            final["cpp_fidelity"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in ffid.items()}
        else:  # keep the engines
            for key, path in (("encoder_fused", fused_bin), ("head_fused", head_bin)):
                if final.pop(key, None) is not None:
                    os.remove(path)
        json.dump(final, open(final_path, "w"), indent=2)
    if partial is not None:
        _check_partial_genes(a, final, final_path, partial, fastas, best_p, scratch, log, out)
    log["best"] = final["tuned"]
    log["fidelity"] = fid
    json.dump(log, open(os.path.join(out, "deploy.json"), "w"), indent=2)
    if not a.keep_candidates:
        shutil.rmtree(build, ignore_errors=True)
    print(
        f"[deploy] tile={best_t} batch={best_b} pipelines={best_p} ({best_ms:.1f} ms on {len(fastas)} genomes, "
        f"{peak_mb} MiB/pipeline)\n         -> {final_path}",
        flush=True,
    )

    if a.validate:
        from gene_finder.evaluation.genome_eval import evaluate_cpp

        res = evaluate_cpp(final_path, a.dgf_infer, calib_source, n_eval=10**9)
        log["validate"] = {"micro": res["micro"], "macro": res["macro"], "n_eval": res["n_eval"]}
        print(
            f"[validate] {res['n_eval']} genomes: micro F1 {res['micro'][2]:.4f}  macro F1 {res['macro'][2]:.4f}",
            flush=True,
        )
    json.dump(log, open(os.path.join(out, "deploy.json"), "w"), indent=2)
    return final_path


if __name__ == "__main__":
    main()
