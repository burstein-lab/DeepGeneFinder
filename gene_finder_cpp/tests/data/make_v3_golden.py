"""Regenerate the golden records of ``tests/test_partial_genes.cpp`` (``v3_golden.jsonl``) for a partial-gene bundle.

The records pin the C++ partial-gene step (``src/partial_genes*.cpp``) to the Python reference
``gene_finder.inference.post_processing.partial_genes`` on IDENTICAL raw rows: per record the input rows (``C``,
``P3``), the reference's v0 keep-mask / complete calls, and its groups, frames, feature rows, probabilities and
calls. The contigs are the fixed set in ``v3_golden.fa`` (real metagenome-assembly contigs: 5'-open / 3'-open /
both-open / no-call / 20-60 kb lock-mode contigs, plus a synthetic N / IUPAC / lower-case variant); their raw rows
come from the C++ engine of the bundle's model (``dgf_infer --partial-dump``), which only supplies inputs -- every
expected value is computed here by the Python reference::

    dgf_infer -q --genetic-code 11 --partial-genes --partial-dump rows.jsonl --partial-dump-level 0 \\
        tests/data/v3_golden.fa <lean_cl1_edge.singlepass.json> /tmp/out.gff3
    python tests/data/make_v3_golden.py --rows rows.jsonl \\
        --assets ../models/genemodel/lean_cl1_edge.partial --out tests/data/v3_golden.jsonl

Besides one table-11 record per contig, some contigs are re-emitted under new ids (``<id>|t4`` table 4,
``<id>|rr`` re-rank lock forced, ``<id>|lock0`` lock_min_len 0, ``<id>|tp3dc`` tp3 0.3 + dc 0.05), picked by the
kinds of their table-11 calls. Run from ``gene_finder_cpp/`` with the project interpreter.
"""

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

from gene_finder.inference.post_processing.partial_genes.assets import PartialGeneBundle  # noqa: E402
from gene_finder.inference.post_processing.partial_genes.core import PartialGeneCaller, Prepared  # noqa: E402


def read_fasta(path):
    out, name = {}, None
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line[0] == ">":
                name = line[1:].split()[0]
                out[name] = []
            else:
                out[name].append(line)
    return {k: "".join(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="dgf_infer --partial-dump of v3_golden.fa (raw rows per contig)")
    ap.add_argument("--assets", required=True, help="partial-gene assets dir (v3_bundle.json + v3_hexamer.bin)")
    ap.add_argument("--fasta", default=os.path.join(HERE, "v3_golden.fa"))
    ap.add_argument("--out", default=os.path.join(HERE, "v3_golden.jsonl"))
    a = ap.parse_args()

    B = PartialGeneBundle.load(os.path.join(a.assets, "v3_bundle.json"))
    caller = PartialGeneCaller(B)
    seqs = read_fasta(a.fasta)
    with open(a.rows) as fh:
        header = json.loads(fh.readline())
        rows = {r["id"]: r for r in map(json.loads, filter(str.strip, fh))}
    if header.get("bundle_sha256") != B.sha256:
        sys.exit(f"--rows was dumped with bundle {header.get('bundle_sha256')}, --assets is {B.sha256}")
    missing = set(seqs) - set(rows)
    if missing:
        sys.exit(f"--rows lacks contigs of {a.fasta}: {sorted(missing)[:5]}")

    prm = dict(B.params)
    lines = []

    def emit(cid, table=11, reranked=False, params=None, tag=""):
        rec, seq = rows[cid], seqs[cid]
        C = np.asarray(rec["C"], np.float64).reshape(-1, 4)
        P3 = np.asarray(rec["P3"], np.float64).reshape(-1, 4)
        q = Prepared(len(seq), C, P3, B.thr_bins, length_edges=B.length_edges)
        v0 = [[int(r[0]), int(r[1]), int(r[2])] for r, m in zip(q.C, q.v0_mask()) if m]
        p = params or prm
        calls, det = caller.run_contig(
            seq, C, P3, table=table, keep0=q.keep0, prm=p, engine_complete=[tuple(x) for x in v0], reranked=reranked
        )
        lines.append(
            json.dumps(
                dict(
                    id=cid + tag,
                    src=cid,
                    len=len(seq),
                    table=table,
                    reranked=reranked,
                    params={k: p[k] for k in ("tp5", "s5", "dc", "tp3", "use_p3", "s53", "t53", "lock_min_len")},
                    C=rec["C"],
                    P3=rec["P3"],
                    complete=v0,
                    keep0=[int(i) for i in np.flatnonzero(q.keep0)],
                    calls=[[c[0], c[1], c[2], c[3]] for c in calls],
                    groups=[list(map(int, g)) for g in det["groups"]],
                    p5=[float(x) for x in det["p5"]],
                    p3=[float(x) for x in det["p3"]],
                    full=[list(map(int, f)) for f in det["full"]],
                    pfull=[float(x) for x in det["pfull"]],
                    lock=bool(det["lock"]),
                    changed=bool(det["changed"]),
                    X5=np.asarray(det["X5"]).tolist(),
                    X3=np.asarray(det["X3"]).tolist(),
                    XF=np.asarray(det["XF"]).tolist(),
                )
            )
        )
        return {c[3] for c in calls}

    # one table-11 record per contig (FASTA order), categorised by its calls
    cat = {"p5": [], "p3": [], "p53": []}
    for cid in seqs:
        kinds = emit(cid)
        if len(seqs[cid]) < 20000 and not cid.endswith("_Nmix"):
            for k in ("p53", "p5", "p3"):
                if k in kinds:
                    cat[k].append(cid)
                    break
    for cid in cat["p5"][:3] + cat["p3"][:3] + cat["p53"][:2]:
        emit(cid, table=4, tag="|t4")
    for cid in cat["p5"][:2] + cat["p3"][:2]:
        emit(cid, reranked=True, tag="|rr")
    for cid in cat["p53"][:2] + cat["p5"][2:4]:
        emit(cid, params=dict(prm, lock_min_len=0), tag="|lock0")
    for cid in cat["p3"][3:5]:
        emit(cid, params=dict(prm, tp3=0.3, dc=0.05), tag="|tp3dc")
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    kinds = {}
    for ln in lines:
        for c in json.loads(ln)["calls"]:
            kinds[c[3]] = kinds.get(c[3], 0) + 1
    print(f"{len(lines)} records ({len(seqs)} contigs, bundle {B.sha256[:12]}, base_model {B.base_model}) -> {a.out}")
    print("calls by kind:", kinds, "| categories:", {k: len(v) for k, v in cat.items()})


if __name__ == "__main__":
    main()
