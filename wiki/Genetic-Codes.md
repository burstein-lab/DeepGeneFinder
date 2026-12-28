# Genetic codes

A few bacterial lineages read the stop codon TGA as an amino acid. If a gene finder uses the standard bacterial
code on such a genome, it cuts most genes at their first TGA. Some phages do the same with TAG. DeepGeneFinder handles
four NCBI translation tables:

| table | used by | recoded stop |
|---|---|---|
| 11 | almost all bacteria (default) | none |
| 4 | Mycoplasma, Spiroplasma and other Mollicutes | TGA = tryptophan |
| 25 | Candidate Division SR1, Gracilibacteria | TGA = glycine |
| 15 | some phages, mostly of the gut (crAss-like and others) | TAG = glutamine |

Other prokaryotic tables are not supported.

## Automatic detection (the default)

Both backends detect the table before they look for genes (`--genetic-code contig`, the default of `predict` and
`dgf_infer`): one table for the file, then a table of its own for each contig with strong evidence (below). The
detector uses only the sequence, needs no model, and takes well under a second per genome. The table it picks is used
for ORF extraction, for the re-ranker and for translation (`table=` in the `.faa` headers). Python and C++ pick the
same table.

It compares long ORFs with and without TGA as a stop, and when that points to table 4 or 25, a TGA read-through
test checks whether the sequence on both sides of each internal TGA reads as one gene. The table of a file is 11, 4 or
25; table 15 is given to single contigs (below), so also to a phage that is alone in its file.

Table 25 is the weak spot. Some GenBank MAGs labelled table 25 read TGA as a stop and get table 11, and a table-4
genome can get table 25 or the reverse: the two have the same stop codons, so the same genes, and differ only in TGA's
amino acid in the `.faa`. Pin `--genetic-code 25` for SR1 / Gracilibacteria.

## One table per contig

With one table per file, a recoded contig of a metagenome would be read with the table of the majority. So a contig
gets its own table when that contig alone gives strong evidence: at least 1,000 codons in ORFs of 300 codons or more,
and odds of 1000 to 1 in the TGA read-through test. The same test runs for TAG (table 15), and the
stronger of the two decides. All other contigs keep the file's table. `table=` in the `.faa` headers is the contig's own.

- **Short contigs** (under about 5 kb) mostly keep the file's table: they rarely hold enough evidence.
- **GC-rich contigs** (GC above 50 %) of a table-11 file always keep table 11: long GC-rich frames that are not genes
  imitate read-through. Pin the table for a GC-rich recoded genome.
- **Table 4 or 25:** a contig that switches gets table 4 (the genes are the same; only TGA's amino acid in the `.faa`
  differs).
- `--genetic-code file` keeps the file's table for every contig. A file where every contig uses the same table gives
  the same calls either way.

### Short recoded contigs: `--two-table-scoring`

Off by default. The contigs of a table-11 file whose read-through test leans towards table 4 without being conclusive
(GC up to 50 %, at least one ORF of 300 codons) are scored under both tables, and get table 4 when that raises the
summed score x length of their genes by at least half.

It finds more short recoded contigs, and also moves some table-11 contigs by mistake. Use it when you expect recoded
genomes (Mollicutes, SR1 / Gracilibacteria) in short contigs, not by default.

Every gene carries its table: `transl_table` in the GFF3 attributes and the last column of CSV / TSV / Parquet, `table=`
in the `.faa` headers. `--run-summary` (`contig_tables`) and `dgf_infer --stats` report the contigs per table.

## When to pin the table

Pin the table when you know the lineage:

```bash
gene-finder predict mag.fasta --genetic-code 25 -o results/
```

- **Gracilibacteria / SR1:** pin `--genetic-code 25` (the detector misses some MAGs, above).
- **Mycoplasma / Spiroplasma:** the detection works; pin `--genetic-code 4` to be sure the `.faa` translates TGA as Trp.
- **Phages with TAG = Gln:** the detection works on contigs from about 20 kb; pin `--genetic-code 15` for shorter ones.
- **Many genomes of a known table-11 lineage:** `--genetic-code 11` skips the detection pass.

The C++ engine takes the same values (`dgf_infer --genetic-code contig|file|11|4|15|25`; `0` = file).

## Checking a genome: `identify-table`

```bash
gene-finder identify-table genome.fasta          # human-readable
gene-finder identify-table genome.fasta --json   # machine-readable
```

It prints the table the detection picks for the file (11, 4 or 25; not the tables of single contigs, so never 15), the
long-ORF statistics behind it and, when the read-through test ran, its counts and log-likelihood ratio (`--json`:
`method` is `rule` or `readthrough`). It needs no model and no GPU.
Options: [CLI reference](CLI-Reference.md#identify-table).

Sample output (a table-4 Mollicutes genome, RefSeq GCF_000008205.1):

```text
Genome:         GCF_000008205.1.fna
Predicted table: 4  (Mycoplasma / Spiroplasma (TGA = Trp))
Confidence:      1.000
Long-ORF ratio:  0.346  (T11/T4-25 long counts)
In-frame TGA:    0.0075  (in T4/25 long ORFs)
Long ORFs:       T11-set=124, T4/25-set=358
NT scanned:      897405
TGA read-through: 1150/1574 internal TGAs continue the gene; LLR 1024.8 (decision tree alone: table 4)
```

## Multi-genome inputs

The detector starts from **one table per input FASTA** (all records pooled) and changes it for the contigs with strong
evidence. Short recoded contigs keep the file's table, so annotate genomes of different codes as separate files when
you can. `predict` on a directory detects each file separately.
