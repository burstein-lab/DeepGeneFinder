# Genetic codes

A few bacterial lineages read the stop codon TGA as an amino acid. If a gene finder uses the standard bacterial
code on such a genome, it cuts most genes at their first TGA. DeepGeneFinder handles three NCBI translation tables:

| table | used by | TGA |
|---|---|---|
| 11 | almost all bacteria (default) | stop |
| 4 | Mycoplasma, Spiroplasma and other Mollicutes | tryptophan |
| 25 | Candidate Division SR1, Gracilibacteria | glycine |

Other prokaryotic tables are not supported.

## Automatic detection (the default)

Both backends detect the table before they look for genes (`predict --genetic-code auto`, `dgf_infer
--genetic-code 0`; both defaults). The detector uses only the sequence, needs no model, and takes well under a
second per genome. The table it picks is used for ORF extraction, for the re-ranker and for translation (`table=` in
the `.faa` headers). Python and C++ pick the same table.

In short, it compares long ORFs with and without TGA as a stop, and when that points to table 4 or 25, a TGA
read-through test checks whether the sequence on both sides of each internal TGA reads as one gene. The algorithm
and its thresholds: [Genetic-code detection](Genetic-Code-Detection.md).

Table 25 is the weak spot. Some GenBank MAGs labelled table 25 read TGA as a stop and get table 11, and a table-4
genome can get table 25 or the reverse: the two have the same stop codons, so the same genes, and differ only in TGA's
amino acid in the `.faa`. Pin `--genetic-code 25` for SR1 / Gracilibacteria.

## When to pin the table

Pin the table when you know the lineage:

```bash
gene-finder predict mag.fasta --ckpt models/genemodel/lean_cl1_edge.pt --genetic-code 25 -o results/
```

- **Gracilibacteria / SR1:** pin `--genetic-code 25` (the detector misses some MAGs, above).
- **Mycoplasma / Spiroplasma:** `auto` works; pin `--genetic-code 4` to be sure the `.faa` translates TGA as Trp.
- **Many genomes of a known table-11 lineage:** `--genetic-code 11` skips the detection pass.

The C++ engine takes the same values (`dgf_infer --genetic-code 11|4|25`; `0` = auto).

## Checking a genome: `identify-table`

```bash
gene-finder identify-table genome.fasta          # human-readable
gene-finder identify-table genome.fasta --json   # machine-readable
```

It prints the table `auto` would pick, the long-ORF statistics behind it and, when the read-through test ran, its
counts and log-likelihood ratio (`--json`: `method` is `rule` or `readthrough`). It needs no model and no GPU.
Options: [CLI reference](CLI-Reference.md#identify-table).

Sample output (a table-4 Mollicutes genome, RefSeq GCF_000008205.1):

```text
Genome:         GCF_000008205.1.fna
Predicted table: 4  (Mycoplasma / Spiroplasma (TGA = Trp))
Confidence:      1.000
Long-ORF ratio:  0.352  (T11/T4-25 long counts)
In-frame TGA:    0.0074  (in T4/25 long ORFs)
Long ORFs:       T11-set=122, T4/25-set=347
NT scanned:      897405
TGA read-through: 1103/1506 internal TGAs continue the gene; LLR 986.5 (decision tree alone: table 4)
```

## Multi-genome inputs

The detector picks **one table per input FASTA** (all records pooled). Do not mix genomes of different codes in one
FASTA: annotate them as separate files, or pin the table. `predict` on a directory detects each file separately.
