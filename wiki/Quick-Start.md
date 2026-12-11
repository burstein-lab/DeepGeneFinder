# Quick start

Annotate a bacterial genome in a few minutes. You need the package and the models installed
([Installation](Installation.md), including [Getting the models](Installation.md#getting-the-models)).

## 1. Annotate a genome

No genome at hand? Fetch the one used in the example below (*Coprothermobacter proteolyticus* DSM 5265, RefSeq
GCF_000020945.1) from NCBI:

```bash
curl -L -o genome.zip "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/accession/GCF_000020945.1/download?include_annotation_type=GENOME_FASTA"
unzip -p genome.zip '*_genomic.fna' > genome.fasta
```

```bash
gene-finder predict genome.fasta --ckpt models/genemodel/lean_cl1_edge.pt --out-format gff3,tsv --faa -o results/
```

This writes:

```text
results/predictions.gff3          one CDS line per gene
results/predictions.tsv           the same calls as a table
results/predictions.faa           the predicted proteins
results/report.html               summary plots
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

The defaults are the tuned settings ([pipeline](Inference-Python.md#pipeline)); you normally do not need any other
flag. Without a GPU it runs on the CPU (`--device cpu` forces that, `--device cuda:1` picks a GPU).

### Input requirements

- **Format:** nucleotide FASTA, one or many records (contigs) per file, optionally gzipped (`.gz`). A single file
  can have any name.
- **A directory** is scanned for `.fasta`, `.fa`, `.fna`, `.fas`, `.fsa` and `.seq` files (each also `.gz`); it is
  not searched recursively, and all files go into one result
  ([which formats record the source file](Inference-Python.md#input)).
- **Case:** lowercase and soft-masked sequence is fine.
- **Ambiguous bases:** a codon touching N or another IUPAC code is never a start or stop, and ORFs with more than
  10% N are skipped (`max_n_fraction`, [Configuration reference](Configuration-Reference.md)).
- **Length:** a complete gene must be at least 90 bp (`--orf-min`). On short contigs most genes are cut by a contig
  end; they are called only with `--partial-genes` (section 2).

## 2. Metagenome assemblies, MAGs and short contigs

Add `--partial-genes` to also call genes cut by a contig end (marked `partial=10` / `01` / `11`):

```bash
gene-finder predict contigs.fasta --ckpt models/genemodel/lean_cl1_edge.pt --partial-genes --out-format gff3 -o results/
```

There is no separate metagenome mode, and none is needed ([Partial genes](Partial-Genes.md) explains why).

## 3. Check the genetic code

```bash
gene-finder identify-table genome.fasta
```

It prints the NCBI table the automatic detection would pick and why. Pin a table with `--genetic-code 25` (or `4`,
`11`) when you know the lineage. See [Genetic codes](Genetic-Codes.md).

## 4. Many genomes or large assemblies: the C++ engine

For high throughput, build the C++ / TensorRT engine once and run `dgf_infer`, which makes practically the same
calls as `predict` ([FAQ](FAQ.md#do-python-and-c-give-the-same-output)):

```bash
pip install -e ".[trt]" --extra-index-url https://download.pytorch.org/whl/cu128
pip install tensorrt==10.8.0.43                                       # same TensorRT version as the C++ build
(cd gene_finder_cpp && ./build.sh)                                   # needs CUDA 12 + TensorRT 10
gene-finder deploy --ckpt models/genemodel/lean_cl1_edge.pt          # builds and tunes the engines for this GPU
DGF=gene_finder_cpp/build/dgf_infer
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
$DGF genome.fasta "$E" genes.gff3
$DGF --partial-genes contigs.fasta "$E" contigs.gff3
```

Details, many-genome runs and Python bindings: [C++ engine](Cpp-Engine.md).

## What next

- [Model card](Model-Card.md): accuracy, limitations and the faster presets.
- [FAQ](FAQ.md) and [Troubleshooting](Troubleshooting.md).
- [CLI reference](CLI-Reference.md): every flag.
- [Reproduce](Reproduce.md): the benchmarks and the training recipe.
