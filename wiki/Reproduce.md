# Reproduce

This page is the entry point for reproducing the published accuracy and speed numbers, and for retraining the
shipped models. The numbers themselves are on the [Model card](Model-Card.md); this page says which data, commands
and hardware produce them.

Every input marked "(study data, not in this repository)" below is archived in the Zenodo record
[10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477).

## What you need

- **Hardware.** Linux x86-64 and an NVIDIA GPU with CUDA 12 for the C++ engine and for timing. The published
  speeds were measured on an RTX 4080 Laptop GPU at a 150 W power limit (laptop `performance` platform profile);
  accuracy runs need no particular GPU. The Python benchmarks also run on CPU (`--device cpu`), much more slowly.
- **Software.** The package with the `trt` extra and the C++ engine built ([Installation](Installation.md),
  [C++ engine](Cpp-Engine.md)).
- **Models.** The default model is in the repository; the six speed presets are a separate download
  ([Getting the models](Installation.md#getting-the-models)). Check them with
  `(cd models && sha256sum -c --ignore-missing MANIFEST.sha256)`; their provenance is in
  [Model files](Model-Files.md).
- **Engines.** `gene-finder deploy --ckpt models/genemodel/<name>.pt` once per model on your GPU (engines are
  specific to the GPU and TensorRT version).

## Data

| set | genomes | source |
|---|---|---|
| table-11 development genomes | 98 | [`scripts/data/genome_sets/eval_98.tsv`](../scripts/data/genome_sets/eval_98.tsv) (RefSeq accessions) |
| table-11 training and tuning | 684 (668 train; tune, re-ranker and partial-gene roles listed) | [`scripts/data/genome_sets/train_684.tsv`](../scripts/data/genome_sets/train_684.tsv) |
| table-4 / table-25 training and test | 105 + 27 train, 73 + 2 test | `scripts/data/full_table/full_table_genomes.tsv` |
| runtime genome | 1 (*Caldicellulosiruptor saccharolyticus* DSM 8903, 2.97 Mbp, GCF_000016545.1) | NCBI |
| genome fragments for P0 / P1 / P2 (1-100 kb) | fragments of a 100-species panel (species-disjoint; not the paper's genus-disjoint 100-genome panel) | study data, not in this repository |
| CAMI II marine assemblies (GSA, MEGAHIT) | 73,524 / 36,677 contigs | CAMI II challenge data; the prepared contig files are study data, not in this repository |
| reference phages (the regression suite's genetic-code check) | 40 | study data, not in this repository |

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
(`gene_finder/utils/default_paths.py`); point the variables elsewhere if you keep the genomes elsewhere. NCBI
re-annotates assemblies from time to time; [Genome sets](Genome-Sets.md) records the md5 of every file
used, and explains the roles and overlaps of the genome sets.

Or unzip the copies used here instead: `genomes_dgf.zip` in the Zenodo record
([10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477)) holds the 98 development, 684 training and 132
table-4/25 training genomes in this layout, as used (not the table-4/25 test genomes). From the repository root:
`unzip -n genomes_dgf.zip`, then `sha256sum -c work/genomes_dgf.SHA256SUMS`.

The table-4/25 test genomes are not at the regression suite's default location, so point it at them (otherwise its
table-4/25 checks report `SKIP`):

```bash
export DGF_ALTCODE_DIR=data/full_table/test      # holds t4/ and t25/
```

All data-directory variables and their defaults:
[Configuration reference](Configuration-Reference.md#environment-variables).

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
# all seven shipped models at once (C++ engines; the six speed presets are a separate download)
gene-finder regression --full --only f1_98genomes
```

Micro / macro exact-match F1; expected values: [Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge);
protocol, defaults and ground truth: [Benchmarking](Benchmarking.md#genome-f1-benchmark-genome).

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

### Contigs and metagenomes (P0 / P1 / P2)

The protocols are in `gene_finder/evaluation/fragment_scoring.py` and
[Scoring protocols](Scoring-Protocols.md). The fragment and CAMI
inputs are study data, not in this repository. The scripts that ran the other gene callers
are in the paper repository ([Paper figures and tables](#paper-figures-and-tables)). With the fragments in place,
`gene-finder regression --full --only metagenome` re-checks 1,000 fragments per length at 1, 5 and 20 kb against
the committed baselines.

## Speed

Runtime depends on the GPU power state; every published speed is at **150 W**. Check before timing:

```bash
nvidia-smi -q -d POWER | grep -i 'power limit'
cat /sys/firmware/acpi/platform_profile          # laptops with platform profiles
```

Protocol for the single-genome Mbp/s: `dgf_infer -v --pipelines auto` on the 2.97 Mbp *C. saccharolyticus* genome,
**re-ranker off**, best of 15 runs, metric = the engine's `Total time` (the scoring span, engine load excluded).
For a manual timing, turn the re-ranker off with `dgf_infer --no-gbm`:

```bash
G=$(ls work/runtime/*.fasta)                                          # the runtime genome downloaded above
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
for i in $(seq 15); do
  gene_finder_cpp/build/dgf_infer -v --no-gbm --pipelines auto "$G" "$E" out.gff3 2>&1 | grep 'Total time'
done
```

The regression suite's runtime tier (`lean_cl1_edge`, `lean_cl1_edge_fast_c016w24`, `lean_cl1_edge_fast_c004w16`)
instead reads a `norr` ("no re-ranker") engine sidecar, `<stem>.norr.singlepass.json`: a re-ranker-off copy of the
engine sidecar next to each deployed one. Make it once:

```bash
for m in lean_cl1_edge lean_cl1_edge_fast_c016w24 lean_cl1_edge_fast_c004w16; do
  E=$(dirname "$(ls outputs/rt_engines/*/$m/$m.singlepass.json)")
  python -c "import json,sys; d=json.load(open(sys.argv[1])); [d.pop(k, None) for k in ('reranker','length_threshold_bins_gbm')]; json.dump(d, open(sys.argv[2],'w'), indent=1)" \
      $E/$m.singlepass.json $E/$m.norr.singlepass.json
done
export DGF_RUNTIME_GENOME=$G DGF_REGRESSION_MEGAHIT=/path/to/megahit_contigs.fa   # the latter is study data
gene-finder regression --runtime-only        # medians vs the committed 150 W baselines (+10 % tolerance)
```

Without the MEGAHIT file the runtime tier skips.

Interleave the variants you compare and repeat; a single run is not a measurement. Process wall time (spawn to
exit) includes the start-up (CUDA context creation and engine loading) and is reported separately
([Model card](Model-Card.md#speed)). The CAMI timings run one `dgf_infer --no-gbm [--partial-genes]` process on the
whole contig FASTA (process wall, median of 3).

## Paper figures and tables

The scripts and data behind the paper's figures and tables are not in this repository. They are in the paper repository
(https://github.com/burstein-lab/DeepGeneFinder_Paper) and the Zenodo record
([10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477)); the paper repository's `REPRODUCE.md` lists every
figure and table with the command that makes it. Those scripts run this repository's commands: point them at a clone
with `DGF_REPO=<path to this clone>`.

## Retraining

The production recipe, with every command and how to compare a retrain with the shipped model, is on
[Training](Training.md); on one RTX 4080 Laptop GPU it takes about 6 hours. The provenance of each shipped file
(training data, tuning parameters) is in [Model files](Model-Files.md).

## Pass / fail against the committed baselines

`gene-finder regression` re-measures accuracy, output identity, genetic-code picks, backend parity and runtime and
compares each value with `tests/regression/baselines.json` within a stored tolerance (+/-0.0005 F1, exact output
hashes, +10 % runtime). It reads the inputs above; a missing input makes its check `SKIP`. Tiers, durations and
the environment variables for every input are on [Testing](Testing.md#regression-suite).
