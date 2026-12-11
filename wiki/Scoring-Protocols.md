# Scoring gene callers on contigs: protocols P0, P1, P2

How gene calls on short contigs (metagenomes) are scored, and why the strict protocol (P0) misleads. In one line
each:

- **P0** = strict exact match on genes contained in the contig, partial calls count as false positives;
- **P1** = complete genes only, partial calls ignored;
- **P2** = partial-aware, complete and cut genes both scored.

The P2 F1 of the shipped default is on the [Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge);
the paper reports all three protocols and compares DGF with eight other gene callers.

> **Study data.** The fragment sets, the CAMI II inputs, the external callers' outputs and the analysis scripts
> that produced the paper's numbers are study data, not in this repository; [Reproduce](Reproduce.md) says where
> they are.

**Code in this repo**

| piece | where |
|---|---|
| P0 / P1 / P2 scoring (`score`, `score_contigs`); partial calls read from GFF `partial=XY` (`read_calls`) | [`gene_finder/evaluation/fragment_scoring.py`](../gene_finder/evaluation/fragment_scoring.py), tests `tests/evaluation/test_fragment_scoring.py` |
| fragment tiling of genomes (the tuning fragments) | [`gene_finder/data/partial_fragments.py`](../gene_finder/data/partial_fragments.py) |

## The problem

On a contig, every gene falls into one of four classes relative to the contig ends:

```text
contig:            |==========================================|
contained          |    [ATG.........TAA]                     |   both ends inside
5'-cut        [....|..........TAA]                            |   start outside, stop inside
3'-cut             |                          [ATG............|...]   start inside, stop outside
spanning      [....|..........................................|...]   both ends outside
```

A caller may emit complete calls (start..stop) and partial calls (one or both ends open at the contig edge,
GFF `partial=10/01/11`). On short contigs most genes are cut: at 1 kb only a minority are contained. How cut genes
and partial calls are counted therefore decides the result, more than the callers themselves.

## The datasets

### Synthetic community fragments

- **Source:** a 100-species panel of genomes held out from training (species-disjoint; not the paper's
  genus-disjoint 100-genome panel; [Reproduce](Reproduce.md)).
- **Construction:** each genome is cut into fixed-length pieces (1, 2, 5, 20, 50, 100 kb) at random positions, with
  fixed seeds.
- **Properties:** the sequence is perfect and the cut points are random.
- **Ground truth:** the genomes' annotation, cut with the same coordinates.

### CAMI II marine (semi-synthetic: real genomes, simulated reads)

- **What it is:** CAMI II (Critical Assessment of Metagenome Interpretation, round 2) is the community benchmark for
  metagenome tools (Meyer et al., *Nature Methods* 2022). Its marine dataset is a 777-genome community from which the
  organizers simulated Illumina short reads.
- **GSA (gold-standard assembly):** the organizers' ideal contigs, exact substrings of the true genomes: contig ends
  fall where assembly breaks, but there are no assembly errors.
- **MEGAHIT:** a real assembly of the same reads (contigs of 1 kb or more), with breaks at repeats and low coverage,
  base substitutions and strain mixing. Contigs are placed on the source genomes by alignment.
- **Ground truth:** the NCBI RefSeq CDS annotation of the source genomes. Genes broken by an assembly error (an indel,
  a new in-frame stop, a hit start or stop codon, a clipped end) are neutral (the `ign` genes of `fragment_scoring`):
  a call on the same strand that overlaps one is neither TP nor FP unless it matches a scoreable gene. Calls are
  matched first, so the exact call of a correct gene next to a broken one still counts.
- How the scored subsets were drawn: the paper's Methods ("Evaluation datasets").

## The three protocols

### P0 - strict exact match (contained genes only; partial calls are false positives)

- **Ground truth:** contained genes only.
- **Matching:** every call, complete or partial, must match (start, stop, strand) exactly. A partial call has no
  real start or stop, so it never matches and always counts as a false positive, even when its coordinates happen to
  equal a contained gene that touches the contig edge (only a complete call can be a TP).
- **Effect:** a caller that correctly reports cut genes is punished for every one of them, and on short contigs
  that is most of its output. Withholding partial calls scores higher, although the same genes are found.
- **Verdict:** a short-contig margin under P0 is a **protocol artifact**. Keep P0 only for continuity with
  earlier published comparisons.

### P1 - equal footing (complete genes only, no one punished for cut genes)

- **Ground truth:** contained genes, exact match.
- **Matching:**
  - partial calls are dropped for every caller, so they are neither TP nor FP;
  - a complete call whose strand + stop matches a 5'-cut gene is neutral. It found a real gene but with a start
    inside the contig, which cannot be exact.
- **What it measures:** how well each caller finds complete genes, ignoring how it handles cut ones. It does not
  depend on whether a caller outputs partials.
- **Use:** a robustness check that no one can win just by emitting or withholding partials.

### P2 - partial-aware (the realistic metagenome task)

- **Ground truth:** contained genes, plus cut genes with >= 90 bp inside the contig.
- **Matching:**
  - a contained gene needs an exact (start, stop, strand) match;
  - a 5'-cut gene is matched by a complete or 5'-partial call on the same strand + stop;
  - a 3'-cut gene is matched by a complete or 3'-partial call on the same strand + start;
  - calls open at both ends are neutral;
  - a cut gene with < 90 bp inside is not truth, and a call that would match it by the two rules above is neutral
    (neither TP nor FP; reported as `neutral_short_cut`). It found a real gene, so it is not an error;
  - each gene and each call match at most once.
- **What it measures:** what a metagenome user needs: every real coding sequence on the contig, cut or not,
  with exact boundaries wherever they exist. A cut gene's protein fragment is still a real, annotatable protein.
- **Use:** the headline protocol for metagenome results.
