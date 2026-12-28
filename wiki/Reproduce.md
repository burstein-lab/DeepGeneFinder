# Reproduce

This page is the entry point for reproducing the published accuracy and speed numbers, and for retraining the
shipped models. The numbers themselves are on the [Model card](Model-Card.md); this page says which data, commands
and hardware produce them.

Every input marked "(study data, not in this repository)" below is archived in the Zenodo record
[10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477).

## What you need

- **Hardware.** Linux x86-64 and an NVIDIA GPU for the C++ engine and for timing. The published speeds were measured
  on an RTX 4080 Laptop GPU at a 150 W power limit (laptop `performance` platform profile and NVIDIA Dynamic Boost,
  `nvidia-powerd`); accuracy runs need no particular GPU. The Python benchmarks
  also run on CPU (`--device cpu`), much more slowly.
- **Software.** A clone of this repository installed with the C++ engine from pip: `pip install -e ".[cuda13]"`
  (driver 580 or newer; for driver 525 or newer, `[cuda12]` with PyTorch's CUDA 12 build installed first, as in
  [Installation](Installation.md#install)), or with the engine built from source ([C++ engine](Cpp-Engine.md)); the regression suite's `gcode_cpp` checks
  need the source build's `dgf_cpp` module. In a clone, `gene-finder deploy` puts the engines in `outputs/rt_engines/`, where the commands below look.
- **Models.** The default model is in the repository; the six speed presets are fetched from Zenodo on first use
  ([Getting the models](Installation.md#getting-the-models)); their provenance is on the
  [Model card](Model-Card.md#provenance).
- **Engines.** `gene-finder deploy --model <name>` once per model on your GPU (engines are
  specific to the GPU and TensorRT version).

## Data

| set | genomes | list or source |
|---|---|---|
| table-11 development genomes (`$DGF_EVAL_DIR`), species-disjoint from the training genomes: every 98-genome F1 | 98 | [`eval_98.tsv`](../scripts/data/genome_sets/eval_98.tsv) / [`eval_98.json`](../scripts/data/genome_sets/eval_98.json) (RefSeq accessions) |
| table-11 training and tuning genomes (`$DGF_TRAIN_DIR` / `$DGF_TUNE_DIR`) | 684 (668 train; the tune, re-ranker and partial-gene roles [below](#roles-in-train_684tsv)) | [`train_684.tsv`](../scripts/data/genome_sets/train_684.tsv) / [`train_684.json`](../scripts/data/genome_sets/train_684.json) |
| table-4 / table-25 genomes | 105 + 27 for training, 73 + 2 test genomes for `benchmark-altcode` | [`full_table_genomes.tsv`](../scripts/data/full_table/full_table_genomes.tsv) |
| runtime genome | 1 (*Caldicellulosiruptor saccharolyticus* DSM 8903, 2.97 Mbp, GCF_000016545.1) | NCBI |
| genome fragments for P0 / P1 / P2 (1-100 kb) | fragments of a 100-species panel (species-disjoint; not the paper's genus-disjoint 100-genome panel) | study data, not in this repository |
| CAMI II marine assemblies (GSA, MEGAHIT) | 73,524 / 36,677 contigs | CAMI II challenge data; the prepared contig files are study data, not in this repository |
| reference phages (the regression suite's genetic-code check) | 40 | study data, not in this repository |

The TSVs give, per genome, the file-name stem the tools use (`<name>.fasta` + `<name>.gff`), the NCBI assembly
accession (read from each GFF's `#!genome-build-accession` header), the organism (from the FASTA header) and the
md5 of the FASTA and GFF files that were used. Every genome has an accession. The JSON files hold the same genomes
in the catalog format of `scripts/data/download_ncbi_ground_truth.py`.

Download the genome sets:

```bash
python scripts/data/download_ncbi_ground_truth.py -o work/ncbi_eval_v3 \
    --organisms-json scripts/data/genome_sets/eval_98.json
python scripts/data/download_ncbi_ground_truth.py -o work/ncbi_train_v3 \
    --organisms-json scripts/data/genome_sets/train_684.json
scripts/data/full_table/download_full_table.sh data/full_table      # tables 4 / 25, train + test, md5-checked
python scripts/data/download_ncbi_ground_truth.py -o work/runtime --accessions GCF_000016545.1   # runtime genome
```

The first two directories are the defaults of `$DGF_EVAL_DIR` and `$DGF_TUNE_DIR` / `$DGF_TRAIN_DIR`
(`gene_finder/utils/default_paths.py`); point the variables elsewhere if you keep the genomes elsewhere
([Data directories](#data-directories)). The download
script writes `<name>.fasta` + `<name>.gff`, the layout every tool reads. NCBI re-annotates RefSeq assemblies from
time to time, so a fresh download can differ from the files used here. The script checks every file against the
md5 columns of the list's `.tsv` (with `--organisms-json scripts/data/genome_sets/*.json`, or
`--verify-md5 <tsv>`), lists any mismatch and exits with status 1. A re-annotated GFF changes the ground truth and
can move F1 slightly.

Or unzip the copies used here instead: `genomes_dgf.zip` in the Zenodo record
([10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477)) holds the 98 development, 684 training and 132
table-4/25 training genomes in this layout, as used (not the table-4/25 test genomes). From the repository root:
`unzip -n genomes_dgf.zip`, then `sha256sum -c work/genomes_dgf.SHA256SUMS`.

The table-4/25 test genomes are not at the regression suite's default location, so point it at them (otherwise its
table-4/25 checks report `SKIP`):

```bash
export DGF_ALTCODE_DIR=data/full_table/test      # holds t4/ and t25/
```

All data-directory variables and their defaults: [below](#data-directories).

### Roles in `train_684.tsv`

The tools take the genomes of the training directory in sorted file-name order (the `index` column):

| role | genomes | used by |
|---|---|---|
| `train` | first 668 (index 0-667) | `build-halo-cache --n-genomes 668`: the network's training data |
| `gbm` | 50 (index 602-651) | `tune-reranker --n-gbm 50`: re-ranker training (the 50 before the tune set) |
| `tune` | last 32 (index 652-683) | `benchmark-genome` / `tune-reranker --n-tune 32`: length-threshold tuning |
| `partial_tune` | last 16 (index 668-683) | `tune-partial --alphabetical-last`: partial-gene assets |

The roles overlap, as they did for the shipped models: all 50 `gbm` genomes and 16 of the 32 `tune` genomes are
also training genomes; only the last 16 genomes (`tune,partial_tune`) were never seen by the network. The 98
development genomes and the 75 table-4/25 test genomes are disjoint from all of these.

### Scope

All genomes are bacterial: the species taxon of every genome descends from Bacteria in the NCBI taxonomy. DGF is
therefore not trained on archaea, and these benchmarks do not cover them ([Model card](Model-Card.md#out-of-scope)).

### Data directories

**Default data locations** (`gene_finder/utils/default_paths.py`; read once at import; every CLI also takes the
directory as a flag):

| variable | default | used by |
|---|---|---|
| `DGF_WORK_DIR` | `<repo>/work` | base of the next two |
| `DGF_EVAL_DIR` | `$DGF_WORK_DIR/ncbi_eval_v3` | `benchmark-genome --eval-dir`, `train-two-phase --eval-dir`, `deploy` (the 98 development genomes, `{name}.fasta` + `{name}.gff`) |
| `DGF_TUNE_DIR` | `$DGF_WORK_DIR/ncbi_train_v3` | threshold and re-ranker tuning: `benchmark-genome` / `tune-reranker` / `train-two-phase` `--tune-dir` |
| `DGF_TRAIN_DIR` | `$DGF_TUNE_DIR` | `build-halo-cache --train-dir` |
| `DGF_ENGINE_ROOT` | `<repo>/outputs/rt_engines` in a clone, else `~/.local/share/deepgenefinder/engines` | where `deploy` installs engines (`--out-root`) and where `regression` looks for them |

The regression suite and the opt-in tests (`DGF_REALDATA`, `DGF_NETWORK`, `DGF_REGRESSION`) have their own
variables: [Code and tests](Code-and-Tests.md#tests).

## Accuracy

### 98 development genomes, table 11

```bash
# C++ engine with the re-ranker (dgf_infer's default)
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
gene-finder benchmark-genome --cpp-sidecar "$E" --rerank
# Python with the re-ranker at the shipped thresholds (predict's default): the same values
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt --rerank
# Python without the re-ranker, thresholds re-tuned on the last 32 tune genomes
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt
# Python without the re-ranker at the checkpoint's shipped thresholds (no re-tuning; --tune-dir is not read)
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt \
    --load-thresholds models/genemodel/lean_cl1_edge.thresholds.json
# all seven shipped models at once (C++ engines)
gene-finder regression --full --only f1_98genomes
```

Micro / macro exact-match F1; expected values: [Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge).

The first two give the same F1. Without `--rerank`, the C++ run turns the re-ranker off (`dgf_infer --no-gbm`) and
matches the Python run without it at the shipped thresholds (`--load-thresholds`).

Protocol: score every candidate ORF with the same scoring core that `predict` uses, keep the best start per stop,
resolve overlaps with WIS (`--overlap-budget`, default 60 bp), apply length-conditional thresholds tuned on the last
`--n-tune` (default 32) genomes of `--tune-dir` (or loaded with `--load-thresholds`), and count exact matches
(start, stop, strand) against the RefSeq CDS of the same contig. Contigs shorter than 20 kb are not scored, but
their reference genes stay in the ground truth (false negatives for every tool). Micro F1 pools all genes; macro F1
averages the per-genome F1.

**Ground truth.** Every `CDS` line of the genome's GFF (`x.fasta` -> `x.gff` or `x.gff.gz`) is a gene, including
`pseudo=true` CDS and each segment of a multi-segment CDS; most of these can never be an exact-match ORF, so they cap
recall equally for every tool. Every published number, the cache builder and the re-ranker tuner use this definition
(`gene_finder.data.ground_truth.read_gff_genes`); `--gt-exclude-pseudo` and `--gt-merge-segments` change it for
analysis only. A genome without a GFF is skipped with a warning; an empty directory, or one without any GFF, is an
error (exit 2). All flags: [CLI reference](CLI-Reference.md#benchmark-genome).

### Tables 4 / 25

```bash
gene-finder benchmark-altcode --dir data/full_table/test/t4  --table 4  --default-bins --precision bf16 --out outputs/t4.json
gene-finder benchmark-altcode --dir data/full_table/test/t25 --table 25 --default-bins --precision bf16 --out outputs/t25.json
```

Micro F1 with the shipped default length bins, bf16. The expected
values and those of the command's defaults (the checkpoint's own bins, fp16) are on the
[Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge); those of the C++ engine
(`gene-finder regression --full`, check `altcode_cpp`; a different protocol) are in
`tests/regression/baselines.json`.

`--dir` holds `{acc}.fna` + `{acc}.gff` pairs (download the held-out test split with
`scripts/data/full_table/download_full_table.sh data/full_table test`). ORFs are extracted with the table's own stop
set, then a protocol like `benchmark-genome`'s runs (no re-ranker), with Prodigal single mode under the same table as
the reference (`--no-prodigal` skips it). It differs in two points: every contig of at least 200 bp is scored (not
only contigs of 20 kb or more), and the "tuned" numbers use bins cross-tuned in two folds over the test genomes.
Table 25 has only two RefSeq test genomes, so its numbers are noisy.

### Contigs and metagenomes (P0 / P1 / P2)

The protocols are in `gene_finder/evaluation/fragment_scoring.py` and
[below](#scoring-calls-on-contigs-p0-p1-p2). DGF with `--no-partial-genes` is built for P0 / P1; with
partial genes (the default) it is built for P2. The fragment and CAMI
inputs are study data, not in this repository. The scripts that ran the other gene callers
are in the paper repository ([Paper figures and tables](#paper-figures-and-tables)). With the fragments in place,
`gene-finder regression --full --only metagenome` re-checks 1,000 fragments per length at 1, 5 and 20 kb against
the committed baselines.

## Scoring calls on contigs: P0, P1, P2

How gene calls on contigs (metagenomes) are scored:

- **P0** = strict exact match on genes contained in the contig, partial calls count as false positives;
- **P1** = complete genes only, partial calls ignored;
- **P2** = partial-aware, complete and cut genes both scored.

The P2 F1 of the shipped default is on the [Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge);
the paper reports all three protocols and compares DGF with seven other gene callers. Full definitions: the paper's
Methods and `gene_finder/evaluation/fragment_scoring.py`.

## Speed

Runtime depends on the GPU power state. The published speeds were measured at a **150 W** power limit, in the
laptop's `performance` profile with NVIDIA Dynamic Boost. Check before timing:

```bash
nvidia-smi -q -d POWER | grep -i 'power limit'
cat /sys/firmware/acpi/platform_profile          # laptops with platform profiles
pgrep -a nvidia-powerd                           # laptops: Dynamic Boost, needed above the base limit
```

Protocol for the single-genome Mbp/s: `dgf_infer -v --no-partial-genes --pipelines auto` on the 2.97 Mbp *C.
saccharolyticus* genome, **re-ranker off**, best of 15 runs, metric = the engine's `Total time` (the scoring span,
engine load excluded). For a manual timing, turn the re-ranker off with `dgf_infer --no-gbm` (in a source build
`dgf_infer` is `gene_finder_cpp/build/dgf_infer`):

```bash
G=$(ls work/runtime/*.fasta)                                          # the runtime genome downloaded above
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
for i in $(seq 15); do
  dgf_infer -v --no-gbm --no-partial-genes --pipelines auto "$G" "$E" out.gff3 2>&1 | grep 'Total time'
done
```

Interleave the variants you compare and repeat; a single run is not a measurement. Process wall time (spawn to exit)
includes the start-up (CUDA context creation and engine loading) and is reported separately ([Model
card](Model-Card.md#speed)). The CAMI timings run one `dgf_infer --genetic-code 11 --no-gbm --[no-]partial-genes`
process on the whole contig FASTA (process wall, median of 3 after 10 warm-up runs); the paper's Mbp/s leave out the
start-up (0.16-0.18 s per process).

## Paper figures and tables

The scripts and data behind the paper's figures and tables are not in this repository. They are in the paper repository
(https://github.com/burstein-lab/DeepGeneFinder_Paper) and the Zenodo record
([10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477)); the paper repository's `REPRODUCE.md` lists every
figure and table with the command that makes it. Those scripts run this repository's commands: point them at a clone
with `DGF_REPO=<path to this clone>`.

## Retraining

The production recipe, with every command and how to compare a retrain with the shipped model, is on
[Training](Training.md). The provenance of each shipped file (training data, tuning parameters) is in
[Model card](Model-Card.md#provenance).

## Pass / fail against the committed baselines

`gene-finder regression` re-measures accuracy, output identity, genetic-code picks, backend parity and runtime and
compares each value with `tests/regression/baselines.json` within a stored tolerance (+/-0.0005 F1, exact output
hashes, +10 % runtime). It reads the inputs above; a missing input makes its check `SKIP`. Tiers, durations and
the environment variables for every input are on [Code and tests](Code-and-Tests.md#regression-suite).
