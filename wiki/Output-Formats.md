# Output formats

This page specifies every file DeepGeneFinder writes. The Python CLI (`gene-finder predict`) and the C++ engine
(`dgf_infer`) write the same formats; how their outputs compare:
[FAQ](FAQ.md#do-python-and-c-give-the-same-output).

## Files at a glance

| format | `predict` | `dgf_infer` | coordinates | content |
|---|---|---|---|---|
| GFF3 | `--out-format gff3` (default) -> `predictions.gff3` | `.gff3` output | always 1-based closed | one `CDS` line per gene |
| Parquet | `--out-format parquet` (needs the `[parquet]` extra: pyarrow) -> `predictions.parquet` | `-f parquet` or a `.parquet` output (needs a build with Arrow) | 1-based closed (default, `--coords`) | gene table |
| CSV / TSV | `--out-format csv` / `tsv` | `.csv` / `.tsv` output | 1-based closed (default, `--coords`) | gene table |
| BED | `--out-format bed` | `.bed` output | always 0-based half-open | BED6 (BED6+1 with partial genes) |
| FAA | `--out-format faa` (or in a list: `gff3,faa`) | a `.faa` output, or `--faa` | headers 1-based closed | protein per gene |
| FFN | `--out-format ffn` (or in a list) | a `.ffn` output, or `--ffn` | headers 1-based closed | CDS nucleotides per gene |
| HTML report | `report.html` (with `--report`) | - | - | summary plots of the run |
| run settings | `inference_config.json` | - | - | every setting the run used |
| run summary | `run_summary.json` / `.tsv` (with `--run-summary`) | - | - | per input file: contigs, bp, genes, table, seconds |

`predict -o DIR` writes `DIR/predictions.<ext>` for every format in `--out-format` (a comma list or `all`), plus
`inference_config.json` (and `report.html` with `--report`); an input without any call still gets every file
(header only). With `--per-genome` each input FASTA gets those files in `DIR/<file name without extension>/`.
`dgf_infer` writes the output file named on its command line (the format comes from the extension or `-f`), plus
`<output-without-extension>.<format>` for each further format of `-f a,b,...`; `--faa` / `--ffn` add
`<output-without-extension>.faa` / `.ffn`.

A run over a **directory** of FASTA files (`predict DIR`) pools every file's calls into one output per format. The
Parquet table has a leading `source_file` column (the FASTA file name), also for a single input file.
`dgf_infer --manifest` writes one output per FASTA.

## Coordinates

All coordinates are on the forward strand of the contig, whatever the gene's strand, and span the whole CDS
**including the stop codon**.

| where | convention | a gene on bases 28..774 |
|---|---|---|
| GFF3, FAA / FFN headers, CSV / TSV / Parquet written by the CLIs (default) | 1-based, both ends included | `start=28`, `stop=774` |
| BED; CSV / TSV / Parquet with `--coords half-open` | 0-based start, end excluded | `start=27`, `stop=774` |
| Python library writers (`output_writers.write_csv` / `write_tsv`, `parquet_schema.save_predictions`) and `PredictionOutput.to_dataframe()` | **0-based half-open by default**; the writers take `coords="closed"` to match the CLI files | `start=27`, `stop=774` |
| C++ bindings `dgf_cpp.write_predictions` | 0-based half-open by default; pass `CoordConvention.Closed1` for the CLI convention | `start=27`, `stop=774` |

Parquet files do not record which convention they use, so keep the default or note it yourself.

## Gene table (Parquet, CSV, TSV)

| column | type | meaning |
|---|---|---|
| `source_file` | string | `predict`'s Parquet only (not `dgf_infer`'s): input FASTA file name |
| `sequence_id` | string | contig (FASTA record id: the header up to the first whitespace) |
| `start` | int32 | leftmost base of the CDS (see [Coordinates](#coordinates)) |
| `stop` | int32 | rightmost base of the CDS, stop codon included |
| `strand` | string | `+` or `-` |
| `frame` | int8 | reading frame within the strand, 0-2 (below) |
| `score` | float32 | call score, 0-1 ([Score](#score)) |
| `length` | int32 | CDS length in bp, stop codon included (a multiple of 3) |
| `partial` | string | not with `--no-partial-genes`: `00` complete, `10` left end open, `01` right end open, `11` both ([Partial genes](#partial-genes)) |

Rows are the final calls (after thresholds and overlap resolution). Their order is not part of the output contract
and can differ between the backends, and so can the run-wide `gene_N` ids that follow it (GFF3 `ID`, BED name, FAA
/ FFN `gene_id=`); the `{contig}_{N}` record ids do not. Sort by `sequence_id, start` for genomic order (for example
before indexing a GFF3 with tabix). Example (TSV, *Coprothermobacter proteolyticus* DSM 5265, GCF_000020945.1):

```text
sequence_id	start	stop	strand	frame	score	length	transl_table
NC_011295.1	28	774	+	0	0.927273	747	11
NC_011295.1	937	1782	+	0	0.743501	846	11
NC_011295.1	1867	2502	+	0	0.943978	636	11
```

**Frame.** On the `+` strand, `frame = (start - 1) mod 3` with the 1-based start (equivalently the 0-based start
mod 3). On the `-` strand, `frame = (contig_length - stop) mod 3`, counted from the contig's right end. Genes with
the same strand and frame share a reading frame.

## Score

`score` is a probability-like value in 0-1, but it comes from one of three models depending on the call:

| call | `score` is |
|---|---|
| complete gene on a contig shorter than 100 kb (`--reranker-min-len`), or any contig with the re-ranker off (`--reranker off`) | the neural network's probability |
| complete gene on a contig of 100 kb or more (re-ranker on, the default) | the re-ranker's probability |
| partial gene (`partial` != `00`) | the partial-gene classifier's probability |

Each group has its own tuned thresholds (per ORF-length bin), so the same `score` does not mean the same confidence
across groups. Filter on `score` only within one group, for example only on complete calls of long contigs. Every
call in the output already passed its group's threshold.

## GFF3

```text
##gff-version 3
NC_011295.1	DeepGeneFinder	CDS	28	774	927.2729	+	0	ID=gene_1;score=0.927273;frame=0;transl_table=11
NC_011295.1	DeepGeneFinder	CDS	937	1782	743.5014	+	0	ID=gene_2;score=0.743501;frame=0;transl_table=11
```

| column | value |
|---|---|
| 1 seqid | contig |
| 2 source | `DeepGeneFinder` |
| 3 type | `CDS` |
| 4, 5 start, end | 1-based, inclusive, stop codon included |
| 6 score | `score x 1000` |
| 7 strand | `+` / `-` |
| 8 phase | `0` (a call starts on a codon boundary; an open 5' end of a partial call too) |
| 9 attributes | `ID=gene_N` (run-wide counter), `score=` (the [score](#score)), `frame=` ([frame](#gene-table-parquet-csv-tsv)); partial calls add `partial=XY` and, when the 5' end is open, `start_type=Edge`; last, `transl_table=`, the NCBI genetic code of the gene's contig |

## BED

BED6: contig, 0-based start, end, `gene_N`, `score x 1000` (truncated, clamped to 0-1000), strand. A 7th column
holds the partial code (not with `--no-partial-genes`).

```text
syn1000_00000	99	999	gene_1	992	-	01
syn1000_00000	1	103	gene_2	631	-	10
```

## Protein and CDS FASTA (FAA, FFN)

```text
>NC_011295.1_1 gene_id=gene_1 start=28 stop=774 strand=+ frame=0 score=0.927273 aa_len=248 table=11 source=DeepGeneFinder
MKAALVVNEVTANLDANYEKVLSCIDECAQNGAQLIVFGEAAITGLINNDEPTHDFPLAS
```

Header fields: the record id, `gene_id` (the GFF3 `ID`, for joining), 1-based `start` / `stop`, `strand`, `frame`,
`score`, `partial=XY` (partial calls only), then `aa_len` and `table` (FAA) or `length` (FFN, in bp), and
`source=DeepGeneFinder`. Sequences are wrapped at 60 characters.

**Translation.** The NCBI table of the gene's contig (`table=`; 11, 4, 15 or 25), as `transl_table` in the GFF3 and the
tables. The initiator codon is written as `M`, the
terminal stop is dropped, a codon with an ambiguous base becomes `X`. A partial call with an open 5' end starts
with the translated first codon (no `M` substitution). FFN keeps the input's letter case.

**Record ids.** `{contig}_{N}`, where `N` numbers the genes of one FASTA record by position (start, then stop, then
strand). Two rules keep ids unique:

| situation | id | example |
|---|---|---|
| normal | `{contig}_{N}` | `NC_011295.1_1` |
| a FASTA repeats a contig name: the 2nd, 3rd, ... record of that name (a warning is logged) | `{contig}#{k}_{N}`, `k` = occurrence index (1 for the second record) | `k141_7#1_3` |
| `predict` on a directory of several FASTAs (one pooled `.faa` / `.ffn`) | `{stem}\|{contig}_{N}`, `stem` = file name without its FASTA extension | `sample1\|k141_7_3` |

`dgf_infer` writes one output per FASTA, so only the `#k` rule applies there. The `#k` and `{stem}|` prefixes are
only in the FASTA ids; the GFF3 / table rows of repeated contig names all carry the plain contig name.

## Partial genes

Genes cut by a contig end are also called, unless `--no-partial-genes` is given. In the code `XY`, `X` is the left
(lower-coordinate) end and `Y` the right end, in forward-strand coordinates; `1` means open (the gene runs past the
contig end).

| code | meaning on `+` | meaning on `-` |
|---|---|---|
| `00` | complete | complete |
| `10` | no start codon (5' end cut) | no stop codon (3' end cut) |
| `01` | no stop codon (3' end cut) | no start codon (5' end cut) |
| `11` | both ends cut | both ends cut |

`start_type=Edge` in GFF3 marks calls whose 5' end is open. Example (`-` strand calls on a 1 kb contig):

```text
syn1000_00000	DeepGeneFinder	CDS	100	999	992.4455	-	0	ID=gene_1;score=0.992446;frame=1;partial=01;start_type=Edge;transl_table=11
syn1000_00000	DeepGeneFinder	CDS	2	103	631.9639	-	0	ID=gene_2;score=0.631964;frame=0;partial=10;transl_table=11
```

More: [Partial genes](Partial-Genes.md).

## `inference_config.json`

`predict` writes the full `InferenceConfig` it ran with (model path, device, precision, genetic code, ORF range,
thresholds and length bins, re-ranker and partial-gene settings). Pass it back with `predict -c
inference_config.json` to repeat the calls; it holds no output settings, so give the output flags (`-o`,
`--out-format`, `--faa`, ...) again. Fields: [CLI reference](CLI-Reference.md#settings-file--c-and-inferenceconfig).

## Run summary (`--run-summary`)

`run_summary.tsv` has one row per input file, in input order; `run_summary.json` has the same rows (`per_file`) and
the run's totals (`files`, `contigs`, `bp`, `genes`, `partial_genes`, `seconds` for the whole run, `predict_seconds`,
`mbp_per_second`) with the `deepgenefinder` version, `backend` (`python` or `cpp`), `model` and `device`. Both go in
the output directory (also with `--per-genome`: one summary for all genomes).

| column | meaning |
|---|---|
| `file` | the input FASTA's file name |
| `contigs` / `bp` | records and bases in the file |
| `genes` | calls written for the file |
| `partial_genes` | calls with an open end (`partial` other than `00`); empty when partial genes are off |
| `genetic_code` | the NCBI translation table used (the classifier's pick for the file unless pinned); empty for a file without records |
| `seconds` | the file's prediction time (model loading and writing the outputs excluded); on the C++ engine, from its scoring's start to its files written, which overlaps other genomes' with several pipelines |
| `contig_tables` | contigs scored under each table (`4:2,11:98`); empty with `--genetic-code file` or a pinned table |

## `report.html`

Written with `--report`: an HTML summary of the run (gene map of the largest contigs, strand and frame balance, and other summary plots). It
loads plotly.js from a CDN, so the plots need an internet connection to show. It is for a quick look, not a data
format.
