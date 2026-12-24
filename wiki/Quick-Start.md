# Quick start

Annotate a bacterial genome in a few minutes. You need the package installed ([Installation](Installation.md));
the models come with it.

## 1. Annotate a genome

No genome at hand? Fetch the one used in the example below (*Coprothermobacter proteolyticus* DSM 5265, RefSeq
GCF_000020945.1) from NCBI:

```bash
curl -L -o genome.zip "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/GCF_000020945.1/download?include_annotation_type=GENOME_FASTA"
unzip -p genome.zip '*_genomic.fna' > genome.fasta
```

```bash
gene-finder predict genome.fasta --out-format gff3,tsv --faa -o results/
```

This writes:

```text
results/predictions.gff3          one CDS line per gene
results/predictions.tsv           the same calls as a table
results/predictions.faa           the predicted proteins
results/inference_config.json     every setting the run used
```

```text
$ head -3 results/predictions.gff3
##gff-version 3
NC_011295.1	DeepGeneFinder	CDS	28	774	927.2729	+	0	ID=gene_1;score=0.927273;frame=0
NC_011295.1	DeepGeneFinder	CDS	937	1782	743.5014	+	0	ID=gene_2;score=0.743501;frame=0
```

(*Coprothermobacter proteolyticus* DSM 5265, 1.4 Mbp: 1,403 genes; run time on a CPU: [Model card](Model-Card.md#speed).)
Columns, scores and ids are explained in [Output formats](Output-Formats.md).

The defaults are the tuned settings ([pipeline](How-It-Works.md#pipeline)); you normally do not need any other
flag. Without a GPU it runs on the CPU (`--device cpu` runs the model on the CPU, `--device cuda:1` picks a GPU).

### Input requirements

- **Format:** nucleotide FASTA, one or many records (contigs) per file, optionally gzipped (`.gz`). A single file
  can have any name.
- **A directory** is scanned for `.fasta`, `.fa`, `.fna`, `.fas`, `.fsa` and `.seq` files (each also `.gz`); it is
  not searched recursively, and all files go into one result. Only the Parquet table (its `source_file` column) and
  the `{stem}|` prefix of the FASTA ids record which file a gene came from; CSV, TSV, GFF3 and BED cannot tell the
  files apart unless the contig names are unique.
- **Many genomes** (MAGs, isolates): add `--per-genome`: each file's results go to
  `<output-dir>/<file name without extension>/`, the same files a run on that file alone writes, with the model
  loaded once ([Output formats](Output-Formats.md#files-at-a-glance)).
- **Case:** lowercase and soft-masked sequence is fine.
- **Ambiguous bases:** a codon touching N or another IUPAC code is never a start or stop, and ORFs with more than
  10% N are skipped (`max_n_fraction`, [CLI reference](CLI-Reference.md#settings-file--c-and-inferenceconfig)).
- **Length:** a complete gene must be at least 90 bp (`--orf-min`). On short contigs most genes are cut by a contig
  end; they are called only with `--partial-genes` (section 2).

## 2. Metagenome assemblies, MAGs and short contigs

Add `--partial-genes` to also call genes cut by a contig end (marked `partial=10` / `01` / `11`):

```bash
gene-finder predict contigs.fasta --partial-genes --out-format gff3 -o results/
```

There is no separate metagenome mode, and none is needed ([Partial genes](Partial-Genes.md) explains why).

## 3. Check the genetic code

```bash
gene-finder identify-table genome.fasta
```

It prints the NCBI table the automatic detection would pick and why. Pin a table with `--genetic-code 25` (or `4`,
`11`) when you know the lineage. See [Genetic codes](Genetic-Codes.md).

## 4. Many genomes or large assemblies: the C++ engine

On an NVIDIA GPU, the C++ / TensorRT engine is the fast backend, with practically the same calls
([FAQ](FAQ.md#do-python-and-c-give-the-same-output)). Install it with the package and deploy it once for the GPU;
`predict` then runs on it, with the same options and output files:

```bash
pip install "deepgenefinder[cuda13]"         # driver 580+; for 525+ see Installation
gene-finder deploy                           # builds, tunes and checks the engine for this GPU
gene-finder predict genomes/ -o results/     # Backend: C++ engine (...) on <GPU>
gene-finder predict contigs.fasta --partial-genes -o contigs/
```

How `predict` picks the engine, and why a run may say it is on Python:
[C++ engine](Cpp-Engine.md#from-gene-finder-predict).

### Memory

GPU memory does not grow with contig or genome length (the scorer works in segments of
`single_pass_map_budget_bytes`, 1 GiB by default). Host memory grows with the size of one input FASTA (a directory
is processed one file at a time): about 0.5 KB per candidate ORF, a few hundred MB for an isolate but more than 7 GB
for the 311 Mbp CAMI II MEGAHIT set. For assemblies of hundreds of Mbp use the C++ engine (2.7 GB peak on the same
file), or split the FASTA into 10-50 Mbp files.

## 5. From Python

The same pipeline as a library:

```python
from gene_finder.inference.pipeline import GenePredictionPipeline
from gene_finder.inference.output_writers import write_tsv
from gene_finder.utils.default_paths import model_ckpt

pipe = GenePredictionPipeline(ckpt_path=model_ckpt("lean_cl1_edge"), device="cpu")  # or a preset: model_ckpt("c032")
df = pipe.predict("genome.fasta").to_dataframe()  # one row per call; start/stop 0-based half-open
write_tsv(df, "predictions.tsv", coords="closed")  # the CLI's 1-based TSV, as predict --backend python writes it
```

Keyword arguments are [`InferenceConfig`](CLI-Reference.md#settings-file--c-and-inferenceconfig) fields
(`partial_genes=True`, `genetic_code="11"`, ...); one pipeline can predict many FASTA files.

## What next

- [Model card](Model-Card.md): accuracy, limitations and the faster presets.
- [FAQ and troubleshooting](FAQ.md).
- [CLI reference](CLI-Reference.md): every flag.
- [Reproduce](Reproduce.md): the benchmarks and the training recipe.
