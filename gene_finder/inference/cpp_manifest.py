"""Many genomes through one ``dgf_infer --manifest`` call: the runner shared by ``benchmark-genome --cpp-sidecar``
(:func:`gene_finder.evaluation.genome_eval.evaluate_cpp`), the regression suite's C++ table-4/25 check and
``gene-finder deploy``'s timing runs.

:func:`run_manifest` writes ``<work_dir>/jobs.tsv`` (``<fasta>\\t<work_dir>/<i>.gff`` per genome, in order), runs
``dgf_infer [args] --manifest jobs.tsv <sidecar>`` and returns the process plus the per-genome output paths;
:func:`read_cds_calls` reads one of those GFF3 files back as exact-match tuples and :func:`predictions_ms` parses
the engine's timing line.
"""

from __future__ import annotations

import os
import re
import subprocess
from typing import Collection, List, Optional, Sequence, Set, Tuple

Call = Tuple[str, int, int, int]  # (seqid, start0, stop, strand), forward 0-based half-open


def run_manifest(
    dgf_infer,
    sidecar,
    fastas: Sequence[str],
    work_dir: str,
    args: Sequence = (),
    timeout: Optional[float] = None,
) -> Tuple[subprocess.CompletedProcess, List[str]]:
    """Run ``dgf_infer`` once over ``fastas`` (``args``: its flags, e.g. ``["-f", "gff3", "--no-gbm"]``). Raises
    ``RuntimeError`` with the command and the stderr tail on a non-zero exit. Returns ``(process, outputs)``, the
    outputs in ``fastas`` order."""
    os.makedirs(work_dir, exist_ok=True)
    man = os.path.join(work_dir, "jobs.tsv")
    outs = [os.path.join(work_dir, f"{i}.gff") for i in range(len(fastas))]
    with open(man, "w") as f:
        for fa, out in zip(fastas, outs):
            f.write(f"{fa}\t{out}\n")
    cmd = [str(dgf_infer), *map(str, args), "--manifest", man, str(sidecar)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"dgf_infer failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r, outs


def predictions_ms(stdout: str) -> Optional[float]:
    """The ``predictions in <ms> ms`` timing of a ``dgf_infer`` run (model load excluded), or None."""
    m = re.search(r"predictions in ([0-9.]+) ms", stdout)
    return float(m.group(1)) if m else None


def read_cds_calls(gff: str, keep: Optional[Collection[str]] = None) -> Set[Call]:
    """CDS lines of a ``dgf_infer`` GFF3 as ``{(seqid, start0, stop, strand)}``; ``keep``: only these seqids.
    Plain or ``.gz`` (the shared :func:`~gene_finder.data.ground_truth.read_gff_cds`)."""
    from gene_finder.data.ground_truth import read_gff_cds

    return set(read_gff_cds(gff, keep=keep))
