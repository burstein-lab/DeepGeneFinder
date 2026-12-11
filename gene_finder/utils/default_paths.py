"""Default data locations for the benchmark / tuning / training CLIs, overridable by environment variables.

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

``<repo>`` is the directory that contains the ``gene_finder`` package (a source checkout). The values are read once,
at import time.
"""

import os
from pathlib import Path

__all__ = ["REPO_ROOT", "WORK_DIR", "EVAL_DIR", "TUNE_DIR", "TRAIN_DIR", "DEFAULT_CKPT", "N_TRAIN_GENOMES"]

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = os.environ.get("DGF_WORK_DIR") or str(REPO_ROOT / "work")
EVAL_DIR = os.environ.get("DGF_EVAL_DIR") or os.path.join(WORK_DIR, "ncbi_eval_v3")
TUNE_DIR = os.environ.get("DGF_TUNE_DIR") or os.path.join(WORK_DIR, "ncbi_train_v3")
TRAIN_DIR = os.environ.get("DGF_TRAIN_DIR") or TUNE_DIR

# The production checkpoint, anchored at the repo root (so the default works from any working directory).
DEFAULT_CKPT = str(REPO_ROOT / "models" / "genemodel" / "lean_cl1_edge.pt")
# The training split of TUNE_DIR: the first N sorted genomes (build-halo-cache --n-genomes default). The tuning
# tools (tune-reranker, tune-partial, train-two-phase's held-out check) take the genomes after them.
N_TRAIN_GENOMES = 668
