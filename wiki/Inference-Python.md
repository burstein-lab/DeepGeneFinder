# Python inference

`gene-finder predict` is the Python/PyTorch backend. It runs on a GPU or on the CPU and gives practically the same
calls as the [C++ engine](Cpp-Engine.md) ([FAQ](FAQ.md#do-python-and-c-give-the-same-output)), which is faster
for large inputs.

```bash
gene-finder predict genome.fasta --ckpt models/genemodel/lean_cl1_edge.pt -o results/
```

This writes `results/predictions.parquet`, `results/report.html` and `results/inference_config.json` (the settings the
run used; pass it back with `-c` to repeat the calls, giving the output flags again). For metagenome assemblies and
short contigs add `--partial-genes` ([Metagenomes and partial genes](Partial-Genes.md)).

## Pipeline

```text
FASTA -> genetic code (auto: 11 / 4 / 25) -> ORFs (90-100000 bp, both strands)
      -> single-pass network scoring -> per-stop argmax (best start per stop codon)
      -> re-ranker (contigs >= 100 kb) -> WIS overlap resolution (60 bp budget)
      -> length-bin thresholds -> [partial genes] -> writers (+ report.html)
```

Every step is on by default and uses the checkpoint's tuned settings: the thresholds from `<ckpt>.thresholds.json`,
the re-ranker from `<ckpt>.reranker.bin` (else `.pkl`), the partial-gene assets from `<ckpt stem>.partial/`. The
C++ engine runs the same steps in the same order.

## From Python

The same pipeline as a library (with the package installed, `pip install -e .`):

```python
from gene_finder.inference.pipeline import GenePredictionPipeline
from gene_finder.inference.output_writers import write_tsv

pipe = GenePredictionPipeline(ckpt_path="models/genemodel/lean_cl1_edge.pt", device="cpu")  # any InferenceConfig field
df = pipe.predict("genome.fasta").to_dataframe()  # one row per call; start/stop 0-based half-open
write_tsv(df, "predictions.tsv", coords="closed")  # the CLI's 1-based TSV, byte-identical to predict's
```

Keyword arguments are [`InferenceConfig`](Configuration-Reference.md) fields (`partial_genes=True`,
`genetic_code="11"`, ...); one pipeline can predict many FASTA files.

## Common flags

The full flag table is in [CLI reference -> predict](CLI-Reference.md#predict). The flags most often needed:

| flag | default | description |
|---|---|---|
| `--ckpt` | required (or from `-c`) | PyTorch checkpoint (`.pt`); untrusted files: [FAQ](FAQ.md#is-it-safe-to-load-a-model-from-someone-else) |
| `-o, --output-dir` | `predictions` | output directory |
| `--out-format` | `parquet` | `parquet`, `csv`, `tsv`, `gff3`, `bed`, `faa`, `ffn`, a comma list, or `all` |
| `--faa` / `--ffn` | off | also write proteins / CDS nucleotides |
| `--genetic-code` | `auto` | `auto` / `11` / `4` / `25` ([Genetic codes](Genetic-Codes.md)) |
| `--partial-genes` | off | also call genes cut by a contig end |
| `--no-gbm` | re-ranker on when `<ckpt>.reranker.bin` (or `.pkl`) exists | re-ranker off on every contig (= `dgf_infer --no-gbm`) |
| `--threshold F` | length-bin thresholds | one scalar threshold instead of the tuned per-length bins (switches the length gate off) |
| `--orf-min` / `--orf-max` | 90 / 100000 | ORF length window (bp); giving one keeps the other's default |
| `--device` | auto | e.g. `cuda:1` or `cpu` |
| `--precision` | `fp16` | `fp32` / `fp16` / `bf16` |
| `--no-report` | report on | skip `report.html` |

Flags left out take their value from `InferenceConfig` (or a `-c` JSON); an explicit flag wins over both.

## Input

A FASTA file (optionally `.gz`) or a directory. A directory is scanned for `.fasta`, `.fa`, `.fna`, `.fas`, `.fsa`
and `.seq` files (each also `.gz`), and all results go into one output. Only the Parquet table (its `source_file`
column) and the `{stem}|` prefix of the FASTA ids record which file a gene came from; CSV, TSV, GFF3 and BED cannot
tell the files apart unless the contig names are unique. For a directory run, use Parquet or run one file at a time
([Output formats](Output-Formats.md#gene-table-parquet-csv-tsv)).

## Output formats and post-processing

File names, columns, the meaning of `score`, GFF3 attributes, FASTA ids and coordinates (the library writers default
to 0-based half-open): [Output formats](Output-Formats.md#files-at-a-glance). Thresholds, WIS and their flags:
[Post-processing](Post-Processing.md); the re-ranker: [Re-ranker](Re-ranker.md).

## Memory

GPU memory does not grow with contig or genome length (the scorer works in segments of
`single_pass_map_budget_bytes`, 1 GiB by default). Host memory grows with the size of one input FASTA (a directory
is processed one file at a time): about 0.5 KB per candidate ORF, a few hundred MB for an isolate but more than 7 GB
for the 311 Mbp CAMI II MEGAHIT set. For assemblies of hundreds of Mbp use the C++ engine (2.7 GB peak on the same
file), or split the FASTA into 10-50 Mbp files.
