"""Shared helpers for end-to-end tests.

Not itself a test module. Provides subprocess runners, tiny-fixture
factories, and capability gates that let each test skip cleanly when
GPU / TensorRT / dgf_cpp are unavailable.
"""

from __future__ import annotations

import functools
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_cli(
    args: List[str],
    *,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
    check: bool = True,
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    """Run ``python -m gene_finder <args...>`` as a subprocess.

    Uses ``python -m`` rather than the ``gene-finder`` console script so
    tests work in editable installs and non-installed layouts alike.
    """
    full = [sys.executable, "-m", "gene_finder", *args]
    proc = subprocess.run(
        full,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"CLI failed: {' '.join(full)}\n"
            f"exit={proc.returncode}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    return proc


# ---------------------------------------------------------------------------
# Synthetic FASTA
# ---------------------------------------------------------------------------


def _random_seq(length: int, rng: random.Random) -> str:
    return "".join(rng.choice("ACGT") for _ in range(length))


# Canned organism names for NCBI-style FASTA headers (parseable by
# gene_finder/data/taxonomy.py::parse_fasta_header).
_TINY_ORGANISMS = ("Escherichia coli", "Bacillus subtilis", "Staphylococcus aureus")


def make_tiny_fasta(
    path: str,
    *,
    n_seqs: int = 2,
    seq_len: int = 3000,
    seed: int = 0,
) -> List[str]:
    """Write a FASTA of seeded uniform-random ACGT sequences.

    Random seeded sequences of the default length routinely contain dozens
    of ORFs across frames and strands, which is enough for downstream
    tests that just need non-empty predictions.

    Headers use NCBI-style bracketed organism names (``>seq0 [Escherichia coli]``).

    Returns the list of generated sequence bodies (useful for reference
    ORF assertions).
    """
    rng = random.Random(seed)
    bodies: List[str] = []
    with open(path, "w") as f:
        for i in range(n_seqs):
            body = _random_seq(seq_len, rng)
            bodies.append(body)
            organism = _TINY_ORGANISMS[i % len(_TINY_ORGANISMS)]
            f.write(f">seq{i} [{organism}]\n{body}\n")
    return bodies


# ---------------------------------------------------------------------------
# Tiny checkpoint
# ---------------------------------------------------------------------------


# Tiny single-pass up + start GeneModel (the shipped architecture, scaled down).
_DEFAULT_MODEL_PARAMS = {
    "towers": ("up", "start"),
    "embedding_dim": 16,
    "tower_dim": 16,
    "classifier_hidden_dim": 32,
    "dropout": 0.0,
    "non_coding_dilations": (1, 2, 4),
    "coding_layers": 2,
    "non_coding_kernel": 7,
    "pool_heads": 2,
    "upstream_bp": 40,
    "orf_head_bp": 30,
    "n_features": 4,
    "norm_num_groups": 4,
}


def build_tiny_checkpoint(path: str, **param_overrides) -> Dict:
    """Save a tiny seeded GeneModel checkpoint in the format the pipeline expects (``model_state_dict`` +
    ``config.model.params``). Returns the params used."""
    from gene_finder.model import GeneModel

    params = {**_DEFAULT_MODEL_PARAMS, **param_overrides}
    torch.manual_seed(0)
    model = GeneModel(**params).eval()
    ckpt = {
        "model_state_dict": model.state_dict(),
        "config": {
            "model": {
                "name": "GeneModel",
                # Lists, as in a JSON-safe config; the loader forwards them to the constructor.
                "params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
            },
        },
    }
    torch.save(ckpt, path)
    return params


def build_tiny_singlepass_engines(
    ckpt_path: str,
    out_prefix: str,
    *,
    tile: int = 256,
    precision: str = "fp32",
    timeout: int = 300,
    dgf_infer: Optional[str] = None,
    extra_args: Sequence[str] = (),
):
    """Run ``gene-finder export-tensorrt``; returns (encoder, fusion, sidecar) paths.

    ``dgf_infer``: the binary of the exporter's C++-vs-PyTorch fidelity check (the export fails when the engine
    does not reproduce the model; the result lands in the sidecar's ``cpp_fidelity``). ``extra_args``: more exporter
    flags."""
    cmd = [
        sys.executable,
        "-m",
        "gene_finder",
        "export-tensorrt",
        "--ckpt",
        ckpt_path,
        "-o",
        out_prefix,
        "--tile",
        str(tile),
        "--precision",
        precision,
        "--batch-size",
        "256",
    ]
    if dgf_infer:
        cmd += ["--dgf-infer", dgf_infer]
    cmd += list(extra_args)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise AssertionError(
            f"single-pass export failed: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return f"{out_prefix}.encoder.engine", f"{out_prefix}.fusion.engine", f"{out_prefix}.singlepass.json"


# ---------------------------------------------------------------------------
# Capability gates (cached - the import side-effects are expensive)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def has_gpu() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def has_trt() -> bool:
    try:
        import tensorrt  # noqa: F401
    except Exception:
        return False
    return True


@functools.lru_cache(maxsize=1)
def has_dgf_cpp() -> bool:
    try:
        import dgf_cpp  # noqa: F401
    except Exception:
        return False
    return True
