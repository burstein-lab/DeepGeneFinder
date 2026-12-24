"""Regression-suite plumbing: data paths, baselines + tolerances, provenance, the GPU lock, the ``dgf_infer`` runner.

A check measures metrics; each metric carries its default tolerance and comparison mode:

* ``abs``       ``|measured - baseline| <= tol``                     (F1 values)
* ``exact``     ``measured == baseline``                             (sha256s, genetic-code picks, counts)
* ``slowdown``  ``measured <= baseline * (1 + tol)``; faster passes  (runtime, ms; a speed-up only prints a note)

Baselines live in one JSON (``tests/regression/baselines.json``)::

    {"schema": 1,
     "quick":   {"provenance": {...}, "checks": {"<check>": {"<metric>": {"value", "tol", "mode"}}}},
     "full":    {...},
     "runtime": {"<platform_profile>": {"provenance": {...}, "checks": {...}}}}

``--record`` rewrites the measured values and keeps a metric's committed tolerance / mode when it already has one.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import fcntl
import gzip
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from gene_finder.utils import default_paths
from gene_finder.utils.hashing import sha256_file

REPO = Path(default_paths.REPO_ROOT)
DEFAULT_BASELINES = REPO / "tests" / "regression" / "baselines.json"
SCHEMA = 1

# The shipped models (models/genemodel/, wiki/Model-Card.md#provenance): the production default + the six speed presets.
DEFAULT_MODEL = "lean_cl1_edge"
SHIPPED_MODELS = [
    "lean_cl1_edge",
    "lean_cl1_edge_fast_c048",
    "lean_cl1_edge_fast_c032",
    "lean_cl1_edge_fast_c016w24",
    "lean_cl1_edge_fast_c008w24",
    "lean_cl1_edge_fast_c008w12",
    "lean_cl1_edge_fast_c004w16",
]


class Skip(Exception):
    """A check cannot run here (missing data / engine / power profile); reported as SKIP, never as a failure."""


def _repo_rel(path) -> str:
    """``path`` relative to the repository when it lies inside it (baselines then hold no machine-specific prefix)."""
    p = str(path)
    return os.path.relpath(p, REPO) if p.startswith(str(REPO) + os.sep) else p


def _env_path(var: str, default=None) -> Optional[Path]:
    v = os.environ.get(var)
    return Path(v) if v else (None if default is None else Path(default))


@dataclasses.dataclass
class Paths:
    """Every input the suite reads; all but ``golden_fasta`` are overridable by an environment variable
    (wiki/Code-and-Tests.md#data-it-reads)."""

    dgf_infer: Path = dataclasses.field(default_factory=lambda: Path(default_paths.default_dgf_infer()))
    cpp_pydir: Optional[Path] = dataclasses.field(
        default_factory=lambda: Path(os.environ["DGF_CPP_PYDIR"]) if os.environ.get("DGF_CPP_PYDIR") else None
    )
    engine_root: Optional[Path] = dataclasses.field(
        default_factory=lambda: Path(os.environ["DGF_ENGINE_ROOT"]) if os.environ.get("DGF_ENGINE_ROOT") else None
    )
    models_dir: Path = dataclasses.field(
        default_factory=lambda: _env_path("DGF_MODELS_DIR", REPO / "models" / "genemodel")
    )
    eval_dir: Path = dataclasses.field(default_factory=lambda: Path(default_paths.EVAL_DIR))
    # Benchmark data with no public default location: unset = the checks that need it are skipped (the message names the
    # variable). Layout and sources: wiki/Code-and-Tests.md#data-it-reads.
    altcode_dir: Optional[Path] = dataclasses.field(default_factory=lambda: _env_path("DGF_ALTCODE_DIR"))
    frags_dir: Optional[Path] = dataclasses.field(default_factory=lambda: _env_path("DGF_REGRESSION_FRAGS"))
    species_dir: Optional[Path] = dataclasses.field(default_factory=lambda: _env_path("DGF_SPECIES_DIR"))
    phage_dir: Optional[Path] = dataclasses.field(default_factory=lambda: _env_path("DGF_PHAGE_DIR"))
    megahit: Optional[Path] = dataclasses.field(default_factory=lambda: _env_path("DGF_REGRESSION_MEGAHIT"))
    runtime_genome: Optional[Path] = dataclasses.field(default_factory=lambda: _env_path("DGF_RUNTIME_GENOME"))
    golden_fasta: Path = dataclasses.field(
        default_factory=lambda: REPO / "gene_finder_cpp" / "tests" / "data" / "v3_golden.fa"
    )
    gpu_lock: Optional[Path] = dataclasses.field(
        default_factory=lambda: Path(os.environ["DGF_GPU_LOCK"]) if os.environ.get("DGF_GPU_LOCK") else None
    )
    min_free_mib: int = dataclasses.field(default_factory=lambda: int(os.environ.get("DGF_GPU_MIN_FREE_MIB", "6000")))


# --------------------------------------------------------------------------------------------- hashing / shell
def _sh(cmd: List[str], timeout: float = 30) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def platform_profile() -> str:
    """ACPI platform profile (``performance`` / ``balanced`` / ``low-power``), ``unknown`` when not exposed."""
    try:
        return Path("/sys/firmware/acpi/platform_profile").read_text().strip() or "unknown"
    except OSError:
        return "unknown"


def gpu_state() -> Dict[str, Any]:
    q = "name,driver_version,power.limit,enforced.power.limit,clocks.max.sm,memory.total"
    out = _sh(["nvidia-smi", "-i", "0", f"--query-gpu={q}", "--format=csv,noheader"])
    keys = ["name", "driver", "power_limit", "enforced_power_limit", "clocks_max_sm", "memory_total"]
    vals = [x.strip() for x in out.split(",")] if out else []
    d = dict(zip(keys, vals)) if len(vals) == len(keys) else {"nvidia_smi": out or "n/a"}
    d["platform_profile"] = platform_profile()
    return d


def gpu_compute_apps() -> int:
    out = _sh(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"])
    return len([x for x in out.splitlines() if x.strip()])


def free_vram_mib() -> Optional[int]:
    """Free VRAM (MiB) of the first GPU, or None when ``nvidia-smi`` is missing / fails (the VRAM gate is then
    skipped rather than waiting ``wait_s`` for a reading that never comes)."""
    try:
        return int(_sh(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).split()[0])
    except (IndexError, ValueError):
        return None


@contextlib.contextmanager
def gpu_lock(paths: Paths, log=print, wait_s: float = 1800):
    """Hold the shared GPU flock (if configured) and wait for ``min_free_mib`` of free VRAM."""
    fh = None
    if paths.gpu_lock is not None:
        fh = open(paths.gpu_lock, "a")
        t0 = time.time()
        fcntl.flock(fh, fcntl.LOCK_EX)
        if time.time() - t0 > 1:
            log(f"  [gpu] waited {time.time() - t0:.0f}s for {paths.gpu_lock}")
    try:
        t0 = time.time()
        while paths.min_free_mib > 0:
            free = free_vram_mib()
            if free is None:
                log("  [gpu] nvidia-smi gives no free-VRAM reading; VRAM gate skipped")
                break
            if free >= paths.min_free_mib:
                break
            if time.time() - t0 > wait_s:
                raise RuntimeError(f"free VRAM stayed below {paths.min_free_mib} MiB for {wait_s:.0f}s")
            log(f"  [gpu] free VRAM {free} MiB < {paths.min_free_mib}, waiting")
            time.sleep(15)
        yield
    finally:
        if fh is not None:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()


def git_state() -> Dict[str, Any]:
    head = _sh(["git", "-C", str(REPO), "rev-parse", "HEAD"])
    dirty = _sh(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])
    return {"commit": head or "n/a", "dirty": bool(dirty)}


# --------------------------------------------------------------------------------------------- engines / models
class Context:
    """Shared state of one regression run: paths, scratch dir, baselines dir, logging, provenance cache."""

    def __init__(self, paths: Paths, work_dir: Path, baselines_path: Path, log=print, record: bool = False):
        self.paths = paths
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.baselines_path = Path(baselines_path)
        self.golden_dir = self.baselines_path.parent / "golden"
        self.log = log
        self.record = record
        self._engine_root: Optional[Path] = None
        self.used_models: set = set()
        self.used_sidecars: set = set()

    # ---- engines
    def engine_root(self) -> Path:
        if self._engine_root is not None:
            return self._engine_root
        root = self.paths.engine_root
        # DGF_ENGINE_ROOT: the per-GPU directory, or deploy's --out-root above it (Docker: /engines)
        if root is not None:
            try:
                from gene_finder.inference.deploy import gpu_info

                if (root / gpu_info(0)["key"]).is_dir():
                    root = root / gpu_info(0)["key"]
            except Exception:  # noqa: BLE001 - no TensorRT / nvidia-smi: take the directory as given
                pass
        if root is None:
            base = Path(default_paths.default_engine_root())
            try:
                from gene_finder.inference.deploy import gpu_info

                root = base / gpu_info(0)["key"]
            except Exception:  # noqa: BLE001 - no TensorRT / nvidia-smi: fall back to the single deployed key
                keys = sorted(p for p in base.glob("*") if p.is_dir()) if base.is_dir() else []
                if len(keys) != 1:
                    raise Skip(f"cannot resolve the engine directory under {base}; set DGF_ENGINE_ROOT")
                root = keys[0]
        if not root.is_dir():
            raise Skip(f"no deployed engines at {root} (run `gene-finder deploy --ckpt <model>.pt`)")
        self._engine_root = root
        return root

    def sidecar(self, model: str, norr: bool = False) -> Path:
        p = self.engine_root() / model / f"{model}.{'norr.' if norr else ''}singlepass.json"
        if not p.is_file():
            raise Skip(f"no engine sidecar {p}")
        self.used_models.add(model)
        self.used_sidecars.add(str(p))
        return p

    def ckpt(self, model: str) -> Path:
        p = self.paths.models_dir / f"{model}.pt"
        if p.parent == REPO / "models" / "genemodel":
            with contextlib.suppress(ValueError, OSError):
                default_paths.model_ckpt(model)
        if not p.is_file():
            raise Skip(f"no checkpoint {p}")
        self.used_models.add(model)
        return p

    def dgf_infer(self) -> Path:
        p = self.paths.dgf_infer
        if not (p.is_file() and os.access(p, os.X_OK)):
            raise Skip(f"dgf_infer not found at {p} (build gene_finder_cpp or set DGF_INFER)")
        return p

    def run_dgf_infer(self, args: List[str], timeout: float = 3600) -> subprocess.CompletedProcess:
        cmd = [str(self.dgf_infer()), *map(str, args)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            raise RuntimeError(f"dgf_infer failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")
        return r

    def import_dgf_cpp(self):
        """The pybind11 module next to dgf_infer (or ``DGF_CPP_PYDIR``)."""
        d = self.paths.cpp_pydir or self.dgf_infer().parent
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        try:
            import dgf_cpp  # noqa: F401

            return dgf_cpp
        except ImportError as e:
            raise Skip(f"dgf_cpp Python module not importable from {d}: {e}")

    # ---- provenance
    def provenance(self, tier: str) -> Dict[str, Any]:
        models = {}
        for m in sorted(self.used_models):
            pt = self.paths.models_dir / f"{m}.pt"
            if pt.is_file():
                models[m] = sha256_file(pt)
        sidecars = {}
        for sc in sorted(self.used_sidecars):
            sidecars[_repo_rel(sc)] = engine_bundle_sha(Path(sc))
        dgf = self.paths.dgf_infer
        return {
            "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "tier": tier,
            "git": git_state(),
            # a label, not the machine name (baselines are committed): $DGF_REGRESSION_HOST, default "local"
            "host": os.environ.get("DGF_REGRESSION_HOST") or "local",
            "python": platform.python_version(),
            "gpu": gpu_state(),
            "engine_root": _repo_rel(self._engine_root) if self._engine_root else None,
            "dgf_infer_sha256": sha256_file(dgf) if dgf.is_file() else None,
            "model_sha256": models,
            "engine_sidecar_sha256": sidecars,
        }


def engine_bundle_sha(sidecar: Path) -> Dict[str, str]:
    """sha256 of an engine sidecar, and one combined sha256 over every file it loads (engines, pool constants,
    re-ranker, partial-gene assets), so a re-deploy or a re-tuned re-ranker shows up in the provenance."""
    d = json.loads(sidecar.read_text())
    files = [sidecar]
    for v in (d.get("engines") or {}).values():
        files.append(sidecar.parent / v)
    if isinstance(d.get("encoder_masked"), dict) and d["encoder_masked"].get("engine"):
        files.append(sidecar.parent / d["encoder_masked"]["engine"])
    if d.get("pool_const"):
        files.append(sidecar.parent / d["pool_const"])
    if d.get("reranker"):
        files.append(Path(d["reranker"]) if os.path.isabs(d["reranker"]) else sidecar.parent / d["reranker"])
    pg = d.get("partial_genes") or {}
    if pg.get("dir"):
        pdir = sidecar.parent / pg["dir"]
        if pdir.is_dir():
            files.extend(sorted(pdir.iterdir()))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(sha256_file(f).encode() if f.is_file() else b"missing")
    return {"sidecar": sha256_file(sidecar), "bundle": h.hexdigest()}


# --------------------------------------------------------------------------------------------- results
@dataclasses.dataclass
class Metric:
    value: Any
    tol: float = 0.0
    mode: str = "abs"  # abs | exact | slowdown


@dataclasses.dataclass
class Row:
    check: str
    metric: str
    measured: Any
    expected: Any
    tol: Any
    mode: str
    status: str  # PASS | FAIL | NEW | MISSING
    note: str = ""


@dataclasses.dataclass
class CheckResult:
    name: str
    status: str = "PASS"  # PASS | FAIL | SKIP | ERROR
    seconds: float = 0.0
    metrics: Dict[str, Metric] = dataclasses.field(default_factory=dict)
    rows: List[Row] = dataclasses.field(default_factory=list)
    notes: List[str] = dataclasses.field(default_factory=list)
    info: Dict[str, Any] = dataclasses.field(default_factory=dict)
    golden: Dict[str, Path] = dataclasses.field(default_factory=dict)  # files --record stores under golden/


def compare_metric(name: str, m: Metric, base: Optional[Dict[str, Any]]) -> Row:
    if base is None:
        return Row("", name, m.value, None, m.tol, m.mode, "NEW", "no baseline (run with --record)")
    exp, tol, mode = base.get("value"), base.get("tol", m.tol), base.get("mode", m.mode)
    if mode == "exact":
        ok = m.value == exp
        note = ""
        if not ok and isinstance(m.value, dict) and isinstance(exp, dict):
            diff = sorted(k for k in set(m.value) | set(exp) if m.value.get(k) != exp.get(k))
            note = f"{len(diff)} differ: " + ", ".join(f"{k} {exp.get(k)}->{m.value.get(k)}" for k in diff[:4])
        return Row("", name, m.value, exp, None, mode, "PASS" if ok else "FAIL", note)
    if not isinstance(m.value, (int, float)) or not isinstance(exp, (int, float)):
        return Row("", name, m.value, exp, tol, mode, "FAIL", "non-numeric value")
    if mode == "slowdown":
        lim = exp * (1.0 + tol)
        rel = m.value / exp - 1.0 if exp else 0.0
        if m.value > lim:
            return Row("", name, m.value, exp, tol, mode, "FAIL", f"{rel * 100:+.1f}% slower (limit +{tol * 100:.0f}%)")
        note = f"{rel * 100:+.1f}%" + (" (faster: consider --record)" if rel < -tol else "")
        return Row("", name, m.value, exp, tol, mode, "PASS", note)
    d = m.value - exp
    ok = abs(d) <= tol + 1e-12
    return Row("", name, m.value, exp, tol, mode, "PASS" if ok else "FAIL", f"{d:+.4f}" if d else "")


def compare_check(res: CheckResult, base_checks: Dict[str, Any]) -> None:
    """Fill ``res.rows`` / ``res.status`` from the measured metrics vs ``base_checks[res.name]``."""
    base = base_checks.get(res.name)
    rows = []
    for name, m in res.metrics.items():
        r = compare_metric(name, m, None if base is None else base.get(name))
        r.check = res.name
        rows.append(r)
    if base:
        for name, spec in base.items():
            if name not in res.metrics:
                rows.append(
                    Row(res.name, name, None, spec.get("value"), spec.get("tol"), spec.get("mode", ""), "MISSING")
                )
    res.rows = rows
    if res.status in ("SKIP", "ERROR"):
        return
    if any(r.status in ("FAIL", "MISSING") for r in rows):
        res.status = "FAIL"
    elif rows and all(r.status == "NEW" for r in rows):
        res.status = "NEW"
    else:
        res.status = "PASS" if not any(r.status == "NEW" for r in rows) else "PASS+NEW"


# --------------------------------------------------------------------------------------------- baselines file
def load_baselines(path: Path) -> Dict[str, Any]:
    if not Path(path).is_file():
        return {"schema": SCHEMA}
    d = json.loads(Path(path).read_text())
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')} != {SCHEMA}")
    return d


def section(baselines: Dict[str, Any], tier: str, profile: Optional[str] = None) -> Dict[str, Any]:
    """The ``{"provenance", "checks"}`` block of a tier (runtime: keyed by power profile); {} when absent."""
    if tier == "runtime":
        return (baselines.get("runtime") or {}).get(profile or "", {})
    return baselines.get(tier, {})


def record(
    baselines: Dict[str, Any],
    tier: str,
    results: List[CheckResult],
    provenance: Dict[str, Any],
    golden_dir: Path,
    profile: Optional[str] = None,
) -> int:
    """Write the measured metrics of every check that ran into the tier's block (other checks are kept)."""
    if tier == "runtime":
        sec = baselines.setdefault("runtime", {}).setdefault(profile, {})
    else:
        sec = baselines.setdefault(tier, {})
    checks = sec.setdefault("checks", {})
    n = 0
    for res in results:
        if res.status in ("SKIP", "ERROR") or not res.metrics:
            continue
        old = checks.get(res.name, {})
        checks[res.name] = {
            k: {
                "value": m.value,
                "tol": old.get(k, {}).get("tol", m.tol),
                "mode": old.get(k, {}).get("mode", m.mode),
            }
            for k, m in res.metrics.items()
        }
        for case, src in res.golden.items():
            golden_dir.mkdir(parents=True, exist_ok=True)
            with open(src, "rb") as fi, gzip.GzipFile(golden_dir / f"{case}.gz", "wb", 9, mtime=0) as fo:
                shutil.copyfileobj(fi, fo)
        n += 1
    sec["provenance"] = provenance
    return n


def save_baselines(path: Path, baselines: Dict[str, Any]) -> None:
    baselines["schema"] = SCHEMA
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(baselines, indent=1, sort_keys=False) + "\n")
    tmp.replace(path)


def provenance_diff(base: Dict[str, Any], cur: Dict[str, Any]) -> List[str]:
    """Human-readable notes on what differs from the run the baselines were recorded with."""
    if not base:
        return []
    out = []
    if base.get("git", {}).get("commit") != cur.get("git", {}).get("commit"):
        out.append(f"git commit {base.get('git', {}).get('commit', '?')[:10]} -> {cur['git']['commit'][:10]}")
    if base.get("dgf_infer_sha256") != cur.get("dgf_infer_sha256"):
        out.append("dgf_infer binary differs from the baseline run")
    for m, s in cur.get("model_sha256", {}).items():
        b = base.get("model_sha256", {}).get(m)
        if b and b != s:
            out.append(f"checkpoint {m}.pt differs from the baseline run")
    for sc, s in cur.get("engine_sidecar_sha256", {}).items():
        b = base.get("engine_sidecar_sha256", {}).get(sc)
        if b and b != s:
            out.append(f"engine bundle {sc} differs from the baseline run (re-deployed / re-tuned)")
    bg, cg = base.get("gpu", {}), cur.get("gpu", {})
    for k in ("name", "driver", "platform_profile"):
        if bg.get(k) and bg.get(k) != cg.get(k):
            out.append(f"gpu {k}: {bg.get(k)} -> {cg.get(k)}")
    return out


# --------------------------------------------------------------------------------------------- summary table
def _fmt(v, mode: str = "") -> str:
    if v is None:
        return "-"
    if isinstance(v, dict):
        return f"{{{len(v)} items}}"
    if isinstance(v, float):
        return f"{v:.1f}" if mode == "slowdown" else f"{v:.4f}"
    s = str(v)
    return s[:12] + "\N{HORIZONTAL ELLIPSIS}" if len(s) > 13 else s


def summary_table(results: List[CheckResult]) -> str:
    hdr = ["check", "metric", "measured", "baseline", "tol", "status", "note"]
    lines = []
    for res in results:
        if res.status in ("SKIP", "ERROR"):
            lines.append([res.name, "-", "-", "-", "-", res.status, (res.notes or [""])[0][:90]])
            continue
        for r in res.rows:
            tol = (
                "-"
                if r.tol is None or r.mode == "exact"
                else (f"+{r.tol * 100:.0f}%" if r.mode == "slowdown" else f"\N{PLUS-MINUS SIGN}{r.tol:g}")
            )
            lines.append(
                [res.name, r.metric, _fmt(r.measured, r.mode), _fmt(r.expected, r.mode), tol, r.status, r.note]
            )
    w = [max(len(h), *(len(str(row[i])) for row in lines)) if lines else len(h) for i, h in enumerate(hdr)]
    out = [" | ".join(h.ljust(w[i]) for i, h in enumerate(hdr)), "-+-".join("-" * x for x in w)]
    out += [" | ".join(str(c).ljust(w[i]) for i, c in enumerate(row)) for row in lines]
    return "\n".join(out)
