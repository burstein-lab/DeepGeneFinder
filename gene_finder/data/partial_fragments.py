"""Genome fragments for partial-gene work: tiling annotated genomes into fixed-length pieces (``tune-partial``'s
tuning fragments).

The seeding is fixed, so the default call reproduces the fragments the production partial-gene bundle was tuned on:
each genome's contigs (FASTA order) are cut at ``0, L, 2L, ...``; pieces shorter than 90 bp are dropped; the list is
shuffled with ``random.Random(seed_base + L)`` and capped per length. A fragment is
``dict(name, gname, contig, f0, f1, gt)`` (``gt`` = contained genes in local coordinates).
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

from gene_finder.data.ground_truth import read_gff_genes
from gene_finder.preprocess.fasta import read_fasta

LENGTHS = (1000, 2000, 5000, 20000, 100000)
TUNE_CAP = {1000: 3000, 2000: 3000, 5000: 2000, 20000: 500, 100000: 200}
TUNE_SEED_BASE = 1000
MIN_FRAG = 90

Genome = Tuple[Dict[str, str], Dict[str, set]]  # ({contig: seq}, {contig: {(start0, stop, strand)}})


def load_genomes(triples: Sequence[Tuple[str, str, str]]) -> Dict[str, Genome]:
    """``{name: (contig seqs, CDS genes by contig)}`` for ``(name, fasta, gff)`` triples. Sequences keep their case
    (the tuning fragments must keep the bytes as they are)."""
    return {name: (read_fasta(fa, upper=False), read_gff_genes(gff)) for name, fa, gff in triples}


def tile(
    G: Dict[str, Genome], names: Sequence[str], L: int, rng: random.Random, keep_p: Optional[Sequence[float]] = None
) -> List[dict]:
    """All L-tiles of the named genomes (optionally subsampled per genome with probability ``keep_p[i]``), shuffled
    with ``rng``. The rng draw order is part of the definition (one ``random()`` per tile >= 90 bp)."""
    frags = []
    for i, name in enumerate(names):
        seqs, genes = G[name]
        keep = 1.0 if keep_p is None else keep_p[i]
        for contig, seq in seqs.items():
            cg = genes.get(contig, ())
            for f0 in range(0, len(seq), L):
                f1 = min(f0 + L, len(seq))
                if f1 - f0 < MIN_FRAG or rng.random() > keep:
                    continue
                gt = {(s - f0, e - f0, st) for (s, e, st) in cg if s >= f0 and e <= f1}
                frags.append(dict(name=f"{name}|{contig}|{f0}", gname=name, contig=contig, f0=f0, f1=f1, gt=gt))
    rng.shuffle(frags)
    return frags


def tune_fragments(
    G: Dict[str, Genome],
    names: Sequence[str],
    lengths: Sequence[int] = LENGTHS,
    caps: Optional[Dict[int, int]] = None,
    seed_base: int = TUNE_SEED_BASE,
) -> Dict[int, List[dict]]:
    """``{L: fragments}``: per length a fresh ``random.Random(seed_base + L)``, capped at ``caps[L]``."""
    caps = TUNE_CAP if caps is None else caps
    return {L: tile(G, names, L, random.Random(seed_base + L))[: caps[L]] for L in lengths}


def frag_seq(G: Dict[str, Genome], f: dict) -> str:
    return G[f["gname"]][0][f["contig"]][f["f0"] : f["f1"]]
