"""Default locations: the shipped models, the ``dgf_infer`` binary, the engine root, and the data directories of the
benchmark / tuning / training CLIs (overridable by environment variables).

Every CLI that needs a genome directory takes it as an argument; these constants are only the *defaults* for those
arguments, so a clean checkout works by either setting the env var once or passing the flag.

=================  ==========================================  =================================================
Env var            Default                                     Used by
=================  ==========================================  =================================================
``DGF_WORK_DIR``   ``<repo>/work``                             base of the two defaults below
``DGF_EVAL_DIR``   ``$DGF_WORK_DIR/ncbi_eval_v3``              benchmark-genome ``--eval-dir``, deploy,
                                                               train-two-phase ``--eval-dir`` (98 held-out
                                                               genomes, ``{name}.fasta`` + ``{name}.gff``)
``DGF_TUNE_DIR``   ``$DGF_WORK_DIR/ncbi_train_v3``             benchmark-genome / tune-reranker /
                                                               train-two-phase ``--tune-dir`` (train genomes)
``DGF_TRAIN_DIR``  ``$DGF_TUNE_DIR``                           build-halo-cache ``--train-dir``
=================  ==========================================  =================================================

``<repo>`` is the directory that contains the ``gene_finder`` package (a source checkout). The data directories are
read once, at import time.
"""

import os
import shutil
import sys
import sysconfig

__all__ = [
    "REPO_ROOT",
    "WORK_DIR",
    "EVAL_DIR",
    "TUNE_DIR",
    "TRAIN_DIR",
    "DEFAULT_CKPT",
    "DEFAULT_MODEL",
    "PRESETS",
    "MODEL_NAMES",
    "model_ckpt",
    "N_TRAIN_GENOMES",
]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
WORK_DIR = os.environ.get("DGF_WORK_DIR") or os.path.join(REPO_ROOT, "work")
EVAL_DIR = os.environ.get("DGF_EVAL_DIR") or os.path.join(WORK_DIR, "ncbi_eval_v3")
TUNE_DIR = os.environ.get("DGF_TUNE_DIR") or os.path.join(WORK_DIR, "ncbi_train_v3")
TRAIN_DIR = os.environ.get("DGF_TRAIN_DIR") or TUNE_DIR

# The production checkpoint: models/genemodel/ of a source checkout (anchored at the repo root, so the default works
# from any working directory), else the copy bundled in an installed package (gene_finder/_model/, see setup.py).
_CKPT_NAME = "lean_cl1_edge.pt"
_REPO_CKPT = os.path.join(REPO_ROOT, "models", "genemodel", _CKPT_NAME)
_PACKAGED_CKPT = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), "_model", _CKPT_NAME)
DEFAULT_CKPT = _REPO_CKPT if os.path.isfile(_REPO_CKPT) or not os.path.isfile(_PACKAGED_CKPT) else _PACKAGED_CKPT

# The shipped models (`predict --model`, `deploy --model`): the default and the six speed presets, which sit next to it
# (models/genemodel/ of a checkout, gene_finder/_model/ of an install) as lean_cl1_edge_fast_<preset>.*. Presets in the
# model card's order: fastest last.
DEFAULT_MODEL = "lean_cl1_edge"
PRESETS = ("c048", "c032", "c016w24", "c008w24", "c008w12", "c004w16")
MODEL_NAMES = (DEFAULT_MODEL, *(f"{DEFAULT_MODEL}_fast_{p}" for p in PRESETS))
MODELS_URL = "https://zenodo.org/records/25100477/files/models.zip?download=1"


def _sha256(path) -> str:
    import hashlib

    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _manifest() -> dict:
    """``models/MANIFEST.sha256`` of a source checkout: file (relative to ``models/``) -> sha256; empty without one."""
    path = os.path.join(REPO_ROOT, "models", "MANIFEST.sha256")
    out = {}
    if os.path.isfile(path):
        with open(path) as f:
            text = f.read()
        for line in text.splitlines():
            if line.strip() and not line.startswith("#"):
                digest, name = line.split(maxsplit=1)
                out[name.removeprefix("./")] = digest
    return out


def _differ(stem: str) -> tuple:
    """``(missing, differ)``: the files of model ``stem`` that ``models/MANIFEST.sha256`` lists and a checkout lacks,
    and, for a speed preset, those it holds in another version."""
    models = os.path.join(REPO_ROOT, "models")
    want = {name: digest for name, digest in _manifest().items() if name.startswith(f"genemodel/{stem}.")}
    missing = [name for name in want if not os.path.isfile(os.path.join(models, name))]
    if stem == DEFAULT_MODEL:
        return missing, []
    return missing, [
        name for name, digest in want.items() if name not in missing and _sha256(os.path.join(models, name)) != digest
    ]


def _stale(stem: str, missing: list, differ: list) -> list:
    """The files of model ``stem`` to fetch: the missing ones and, when its checkpoint is missing or another version
    (fetched for an older release), every one that differs. Other files that differ were tuned here: kept."""
    return missing + differ if f"genemodel/{stem}.pt" in missing + differ else missing


def fetch_models(url: str = MODELS_URL) -> list:
    """Bring a source checkout's ``models/`` in line with ``models/MANIFEST.sha256`` from Zenodo's ``models.zip``:
    the missing files, and every file that differs of a speed preset whose checkpoint is another version (git's
    default model is never overwritten). Every file is checked against the manifest before any is written. Returns
    the paths written."""
    import hashlib
    import tempfile
    import urllib.request
    import zipfile

    models = os.path.join(REPO_ROOT, "models")
    want = _manifest()
    if not want:
        raise FileNotFoundError(
            f"{os.path.join(models, 'MANIFEST.sha256')} not found: fetching models needs a source checkout"
        )
    missing = {name: digest for name, digest in want.items() if not os.path.isfile(os.path.join(models, name))}
    for stem in MODEL_NAMES[1:]:
        missing.update((name, want[name]) for name in _stale(stem, *_differ(stem)))
    if not missing:
        return []
    files = "file" if len(missing) == 1 else "files"
    print(f"Fetching {len(missing)} model {files} from Zenodo: {url}", file=sys.stderr, flush=True)
    files = {}
    with tempfile.TemporaryDirectory(dir=models) as tmp:
        archive = os.path.join(tmp, "models.zip")
        with urllib.request.urlopen(url, timeout=60) as response, open(archive, "wb") as f:
            shutil.copyfileobj(response, f)
        try:
            with zipfile.ZipFile(archive) as z:
                for name, digest in missing.items():
                    data = z.read("models/" + name)
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise RuntimeError(f"{url}: models/{name} does not match models/MANIFEST.sha256")
                    files[name] = data
        except (zipfile.BadZipFile, KeyError) as e:
            raise RuntimeError(f"{url}: not the expected models.zip ({e})") from None
        for name, data in files.items():
            part = os.path.join(tmp, "part")
            with open(part, "wb") as f:
                f.write(data)
            os.makedirs(os.path.dirname(os.path.join(models, name)), exist_ok=True)
            os.replace(part, os.path.join(models, name))
    return [os.path.join(models, name) for name in files]


def model_ckpt(name: str) -> str:
    """The checkpoint of a shipped model, by its name (``lean_cl1_edge``, ``lean_cl1_edge_fast_c032``) or a preset's
    short name (``c032``); a trailing ``.pt`` is accepted. Raises ValueError for any other name, FileNotFoundError when
    the model's file is missing. In a source checkout a missing or outdated model is fetched first
    (:func:`fetch_models`); a preset's files that differ from the manifest next to a current checkpoint are used
    as they are, with a note."""
    stem = name[:-3] if name.endswith(".pt") else name
    if stem in PRESETS:
        stem = f"{DEFAULT_MODEL}_fast_{stem}"
    if stem not in MODEL_NAMES:
        raise ValueError(
            f"unknown model {name!r}: choose {DEFAULT_MODEL} (the default) or a speed preset, "
            f"{', '.join(PRESETS)} (fastest last; also as {DEFAULT_MODEL}_fast_<preset>); any other checkpoint: --ckpt"
        )
    path = os.path.join(os.path.dirname(DEFAULT_CKPT), stem + ".pt")
    in_checkout = os.path.dirname(path) == os.path.dirname(_REPO_CKPT)
    missing, differ = _differ(stem) if in_checkout else ([], [])
    stale = _stale(stem, missing, differ)
    if stale or (in_checkout and not os.path.isfile(path)):
        try:
            fetch_models()
        except (OSError, RuntimeError) as e:
            what = "is missing" if not os.path.isfile(path) else f"is outdated or incomplete ({', '.join(stale)})"
            raise FileNotFoundError(
                f"model {stem} {what}: {path}, and fetching it failed: {e}. By hand: Getting the models in "
                "wiki/Installation.md"
            ) from e
    if not os.path.isfile(path):
        raise FileNotFoundError(f"model {stem} is missing: {path}")
    kept = [name for name in differ if name not in stale]
    if kept:
        print(
            f"Note: {stem}: using {', '.join(kept)} as they are (they differ from models/MANIFEST.sha256: tuned "
            "here?); delete them to fetch the shipped ones",
            file=sys.stderr,
            flush=True,
        )
    return path


# The training split of TUNE_DIR: the first N sorted genomes (build-halo-cache --n-genomes default). The tuning
# tools (tune-reranker, tune-partial, train-two-phase's held-out check) take the genomes after them.
N_TRAIN_GENOMES = 668


def default_dgf_infer() -> str:
    """The ``dgf_infer`` engine binary: ``$DGF_INFER``, else the one ``pip install "deepgenefinder[cuda12|cuda13]"``
    installed in site-packages (``deploy`` builds the engines with that package's TensorRT), else a source build in
    this checkout (``gene_finder_cpp/build/dgf_infer``), else this environment's scripts folder, then ``PATH``. Falls
    back to the source-build path, so error messages name where it was expected."""
    env = os.environ.get("DGF_INFER")
    if env:
        return env
    # The engine package keeps the binary in site-packages (next to gene_finder, also for pip install --user) and
    # puts a launcher in the scripts folder.
    for cuda in ("cu13", "cu12"):
        for site in (REPO_ROOT, sysconfig.get_path("platlib")):
            binary = os.path.join(site, f"deepgenefinder_cpp_{cuda}.scripts", "dgf_infer")
            if os.path.isfile(binary):
                return binary
    source_build = os.path.join(REPO_ROOT, "gene_finder_cpp", "build", "dgf_infer")
    if os.path.isfile(source_build):
        return source_build
    scripts = os.path.join(sysconfig.get_path("scripts"), "dgf_infer")
    if os.path.isfile(scripts):
        return scripts
    return shutil.which("dgf_infer") or source_build


def default_engine_root() -> str:
    """Where ``gene-finder deploy`` installs engines and ``predict`` looks for them: ``$DGF_ENGINE_ROOT`` (the Docker
    image sets ``/engines``), else ``outputs/rt_engines`` in a source checkout, else the per-user
    ``$XDG_DATA_HOME/deepgenefinder/engines`` (``~/.local/share/deepgenefinder/engines``) of a pip install."""
    env = os.environ.get("DGF_ENGINE_ROOT")
    if env:
        return env
    if os.path.exists(os.path.join(REPO_ROOT, ".git")):
        return os.path.join(REPO_ROOT, "outputs", "rt_engines")
    data = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(data, "deepgenefinder", "engines")
