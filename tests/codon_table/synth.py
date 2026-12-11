"""Synthetic prokaryotic genome generation for the codon-table and ORF tests.

A synthetic genome is a sequence of intergenic + ORF blocks where:

  * intergenic regions are uniformly random ACGT
  * each ORF starts with a start codon, has internal sense codons drawn
    according to a per-table codon distribution, and ends with a stop
    codon picked from the table's stop set

The point is that, by construction, internal codons of an ORF are
*sense* codons under the chosen table.  When we later scan such a
synthetic genome with the *wrong* stop set, real ORFs are shattered at
internal-codon positions matching that wrong set.

Codon distributions (each sense codon additionally carries a fixed
log-normal codon-usage bias, ``_CODON_BIAS``, shared by all tables - real
genes have skewed codon usage, and the classifier's TGA read-through test
recognises a gene's reading frame by it; perfectly uniform codons carry no
frame signal):

  Table 11  over the 61 sense codons {64} - {TAA, TAG, TGA}
  Table 4   over the 62 sense codons {64} - {TAA, TAG}
            (TGA is included; it represents Trp at ~0.8 %)
  Table 25  TGA fixed at ~7 % to mimic Gly frequency
"""

from __future__ import annotations

import random

from gene_finder.codon_table.classifier import PROKARYOTIC_TABLES

ALL_CODONS: list[str] = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"]

# Fixed codon-usage bias (log-normal, sigma 0.7; deterministic) applied to every non-TGA sense codon.
_bias_rng = random.Random(20261004)
_CODON_BIAS: dict[str, float] = {c: _bias_rng.lognormvariate(0.0, 0.7) for c in ALL_CODONS}


def _sense_codons(table_id: int) -> list[str]:
    stops = PROKARYOTIC_TABLES[table_id]["stops"]
    return [c for c in ALL_CODONS if c not in stops]


def _codon_weights(table_id: int) -> list[float]:
    sense = _sense_codons(table_id)
    if table_id == 25:
        gly_freq = 0.07
        bias_sum = sum(_CODON_BIAS[c] for c in sense if c != "TGA")
        return [gly_freq if c == "TGA" else (1.0 - gly_freq) * _CODON_BIAS[c] / bias_sum for c in sense]
    if table_id == 4:
        # TGA (Trp) at half the mean sense-codon weight (~0.8 %): rare, as in Mycoplasma, but above the
        # table-11 background (~0.3 %). The other codons carry the usage bias.
        mean_bias = sum(_CODON_BIAS[c] for c in sense if c != "TGA") / (len(sense) - 1)
        weights = [0.5 * mean_bias if c == "TGA" else _CODON_BIAS[c] for c in sense]
        total = sum(weights)
        return [w / total for w in weights]
    total = sum(_CODON_BIAS[c] for c in sense)
    return [_CODON_BIAS[c] / total for c in sense]


def _random_intergenic(rng: random.Random, length: int) -> str:
    return "".join(rng.choices("ACGT", k=length))


def synthesize_genome(
    table_id: int,
    n_orfs: int = 300,
    mean_codons: int = 300,
    sd_codons: int = 80,
    intergenic_min: int = 50,
    intergenic_max: int = 200,
    seed: int = 0,
) -> str:
    """Build a synthetic genome string consistent with `table_id`."""
    if table_id not in PROKARYOTIC_TABLES:
        raise ValueError(f"unsupported table {table_id}")
    rng = random.Random(seed)
    sense = _sense_codons(table_id)
    weights = _codon_weights(table_id)
    # sorted: frozenset order follows PYTHONHASHSEED; sorting keeps the genome identical across processes.
    starts = sorted(PROKARYOTIC_TABLES[table_id]["starts"])
    stops = sorted(PROKARYOTIC_TABLES[table_id]["stops"])

    pieces: list[str] = []
    pieces.append(_random_intergenic(rng, rng.randint(intergenic_min, intergenic_max)))
    for _ in range(n_orfs):
        L = max(50, int(rng.gauss(mean_codons, sd_codons)))
        codons = [rng.choice(starts)]
        codons.extend(rng.choices(sense, weights=weights, k=L - 2))
        codons.append(rng.choice(stops))
        pieces.append("".join(codons))
        pieces.append(_random_intergenic(rng, rng.randint(intergenic_min, intergenic_max)))
    return "".join(pieces)


def synthesize_fasta_records(table_id: int, n_contigs: int = 1, seed: int = 0, **kwargs) -> list[tuple[str, str]]:
    return [
        (
            f"contig_{i}_t{table_id}",
            synthesize_genome(table_id, seed=seed + i, **kwargs),
        )
        for i in range(n_contigs)
    ]


def synthesize_runon_t11_records(seed: int = 0, n_genes: int = 40) -> list[tuple[str, str]]:
    """A compact, phage-like table-11 contig that trips the long-ORF decision tree.

    Every gene ends in TGA and is followed in frame by an open stretch (no TAA/TAG; uniform codons, TGA allowed)
    before a TAA/TAG - the run-on past a TGA stop that compact phage genomes produce. Under the set-B stop set
    each gene + run-on is one long ORF with internal TGAs, so the rule sees a table-4-like signal; the TGA
    read-through test sees that the sequence after each TGA does not continue the gene and calls table 11.
    """
    rng = random.Random(seed)
    sense = _sense_codons(11)
    weights = _codon_weights(11)
    open_codons = [c for c in ALL_CODONS if c not in ("TAA", "TAG")]
    parts: list[str] = []
    for _ in range(n_genes):
        parts.append("ATG" + "".join(rng.choices(sense, weights=weights, k=rng.randint(150, 450))) + "TGA")
        parts.append("".join(rng.choices(open_codons, k=rng.randint(60, 250))) + rng.choice(["TAA", "TAG"]))
        parts.append(_random_intergenic(rng, rng.randint(10, 40)))
    return [(f"runon_t11_{seed}", "".join(parts))]
