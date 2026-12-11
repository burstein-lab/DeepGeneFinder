"""Regenerate the golden records of ``tests/test_coding_reranker_parity.cpp`` (``reranker_parity.jsonl``).

The records pin the C++ coding-potential re-ranker (``src/coding_reranker*.cu``: ``rescore_batch``) to the Python
reference ``gene_finder.inference.reranker.Reranker.rescore`` (the sklearn GBM) on identical inputs. Per contig of
``v3_golden.fa`` (a fixed subset: the longest contigs, a short flat-table one and the N / IUPAC / lower-case
``_Nmix`` variant): the long ORFs (>= 900 bp of the reference's own enumeration -- what feeds the self-trained
coding table), a fixed random subset of the candidates as survivors with random float32 network scores, and the
reference's coding feature and re-ranked probability (``reranked: 1``).
The header records the re-ranker it was made with: the sha256 of the ``DGFRRNK2`` sidecar
``Reranker.save_binary`` writes from it. Run from ``gene_finder_cpp/`` with the project
interpreter::

    python tests/data/make_reranker_parity.py --pkl ../models/genemodel/lean_cl1_edge.reranker.pkl
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

import torch  # noqa: E402

from gene_finder.inference.reranker import ENUM_MINLEN, Reranker  # noqa: E402
from gene_finder.preprocess import coding_potential as CP  # noqa: E402
from gene_finder.preprocess.candidate_windows import enumerate_candidates  # noqa: E402

CONTIGS = ["S0C1005709", "S0C1000842", "S0C1001052", "S0C1006281", "S0C1000128", "S0C1000006_Nmix"]
N_SURV = 400


def read_fasta_raw(path):
    """FASTA as written (case kept, like the C++ reader)."""
    out, name = {}, None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                name = line[1:].split()[0]
                out[name] = []
            elif line:
                out[name].append(line)
    return {k: "".join(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkl", required=True, help="<ckpt>.reranker.pkl (the GBM the sidecar under test holds)")
    ap.add_argument("--fasta", default=os.path.join(HERE, "v3_golden.fa"))
    ap.add_argument("--out", default=os.path.join(HERE, "reranker_parity.jsonl"))
    a = ap.parse_args()

    rk = Reranker.load(a.pkl)
    with tempfile.TemporaryDirectory() as d:
        rk.save_binary(os.path.join(d, "rr.bin"))
        v2 = open(os.path.join(d, "rr.bin"), "rb").read()
    header = dict(
        format="dgf-reranker-parity",
        version=1,
        pkl=os.path.basename(a.pkl),
        bin_sha256_v2=hashlib.sha256(v2).hexdigest(),
    )
    seqs = read_fasta_raw(a.fasta)
    dev = torch.device("cpu")
    rng = np.random.default_rng(0)
    lines = [json.dumps(header)]
    for cid in CONTIGS:
        seq = seqs[cid]
        full = np.asarray(enumerate_candidates(seq, ENUM_MINLEN), np.int64).reshape(-1, 3)
        longs = full[(full[:, 1] - full[:, 0]) >= CP.MIN_CODING_LEN]
        k = min(len(full), N_SURV)
        surv = full[np.sort(rng.choice(len(full), k, replace=False))]
        cl1 = rng.random(k).astype(np.float32)
        cod = CP.score_candidates_adaptive(seq, surv, table_cands=full, device=dev).astype(np.float32)
        prob = rk.rescore(surv, cl1, seq, dev).astype(np.float32)
        lines.append(
            json.dumps(
                dict(
                    id=cid,
                    len=len(seq),
                    reranked=1,
                    longs=longs.tolist(),
                    surv=surv.tolist(),
                    cl1=[float(x) for x in cl1],
                    coding=[float(x) for x in cod],
                    prob=[float(x) for x in prob],
                )
            )
        )
        print(f"{cid}: {len(seq)} bp, {len(longs)} long ORFs, {k} survivors")
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} records (re-ranker {header['pkl']}, v2 {header['bin_sha256_v2'][:12]}) -> {a.out}")


if __name__ == "__main__":
    main()
