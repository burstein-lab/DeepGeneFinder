# Code and tests

How the code is organized and how it is tested.

## Set up

```bash
git clone https://github.com/burstein-lab/DeepGeneFinder && cd DeepGeneFinder
pip install -e ".[dev,gpu,trt]"      # driver older than 580: PyTorch's CUDA 12.6 build first (Installation)
pre-commit install
```

On a machine without an NVIDIA GPU, use `--extra-index-url https://download.pytorch.org/whl/cpu` instead and leave
out the `gpu` extra (`pip install -e ".[dev]"`). For C++ work, build the engine with
`(cd gene_finder_cpp && ./build.sh)` (CUDA 12 or 13 and TensorRT 10; see [C++ engine](Cpp-Engine.md)).
Only the default model is in git; the six speed presets are fetched from Zenodo the first time `--model` asks for
one ([Getting the models](Installation.md#getting-the-models)).

The package itself needs no plotting library. `scripts/interpret_model.py`, which draws a trained model's weights
and probes them on a training candidate cache, is the exception: it needs `matplotlib` (`pip install matplotlib`),
and its tests in `tests/scripts/` skip where it is not installed.

## Project structure

```text
gene_finder/            # the Python package; the `gene-finder` commands are listed in __main__.py (COMMANDS)
  model.py              # GeneModel, the one network: the single-pass upstream tower + the start tower
  codon_table/          # genetic-code classifier (identify-table)
  preprocess/           # ORF finder (GPU / CPU), sequence encoding, FASTA reading
  training/             # losses, augmentations, the train-two-phase recipe and its report
  inference/            # predict: config, pipeline, re-ranker, writers, report, deploy
    export/             # ONNX + TensorRT export and the C++-vs-PyTorch fidelity check
    post_processing/    # WIS, length thresholds, partial genes (tune-partial)
  evaluation/           # benchmarks, contig scoring protocols, regression
  data/                 # ground truth, taxonomy, training caches
  utils/                # default paths, GPU check, model registry, logging
gene_finder_cpp/        # the C++/CUDA/TensorRT engine (build.sh, setup_deps.sh)
  include/dgf/          # public headers; env.hpp lists the DGF_* knobs
  src/                  # sources by stage: ORF finder, scorer, re-ranker, WIS, partial genes, writers
  apps/                 # the dgf_infer CLI
  python/               # the dgf_cpp module (pybind11)
  tests/                # GoogleTest suites and the CLI checks
scripts/                # genome download scripts and accession lists; publish_wiki.py, interpret_model.py
tests/                  # Python unit tests; regression/ holds the regression baselines
wiki/                   # the documentation (this page)
models/                 # MANIFEST.sha256 and the default model (the speed presets: Zenodo)
Dockerfile, docker/     # the container images
.github/                # CI and the release workflow
```

## Tests

DeepGeneFinder has three layers of tests:

| layer | command | needs |
|---|---|---|
| Python unit tests | `python -m unittest discover -s tests -p "test_*.py"` | nothing: CPU, no data, no network (CI runs these and the CPU C++ tests) |
| C++ tests | `cd gene_finder_cpp/build && ctest --output-on-failure` | a C++ build; GPU / engine cases skip without them |
| regression suite | `gene-finder regression` | the development genomes, deployed engines and a GPU |

> **Study data.** The opt-in real-data tests (`DGF_REALDATA=1`) and the regression suite read genome sets that are
> not in this repository (the development genomes, CAMI assemblies, metagenome fragments and reference phages). The
> genome accessions are
> listed, with the download steps, in [Reproduce](Reproduce.md#data). Without the
> data these checks skip (or, with the opt-in flag set, fail and name the missing path).

## Python unit tests

The suite is plain `unittest`; pytest can collect it.

```bash
python -m unittest discover -s tests -p "test_*.py"                                # everything (CPU, data-free)
python -m unittest -v tests.inference.test_post_processing                         # one module
python -m unittest -v tests.model.test_model.GeneModelTests.test_forward_pass_shape # one test
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p "test_*.py"          # force CPU
```

A default run skips the tests whose prerequisites are absent (the C++ module or binary, a GPU, TensorRT); every
skip says why.

### Opt-in tests

| variable | enables | needs |
|---|---|---|
| `DGF_REALDATA=1` | `tests/evaluation/test_genome_eval.py`'s real-data case: a small genome-F1 smoke test of the default model on the evaluation and tuning genomes | `models/` and the genomes of `$DGF_EVAL_DIR` / `$DGF_TUNE_DIR` ([Reproduce](Reproduce.md)). With the flag set, missing data is a **failure**, not a skip |
| `DGF_NETWORK=1` | NCBI download tests: `tests/codon_table/test_e2e_download.py`, `tests/e2e/test_orf_extraction_t11.py` | network; they skip cleanly when NCBI is unreachable |
| `DGF_REGRESSION=1` | `tests/regression/test_regression_opt_in.py`, a wrapper around `gene-finder regression` (`DGF_REGRESSION_TIER=full`, `DGF_REGRESSION_RUNTIME=1`) | engines, genomes and a GPU; see [the regression suite](#regression-suite) |

The data locations follow `gene_finder/utils/default_paths.py`
([Reproduce](Reproduce.md#data-directories)).

### C++ tests (`ctest`)

```bash
(cd gene_finder_cpp && ./build.sh)                   # configure, build, ctest
(cd gene_finder_cpp/build && ctest --output-on-failure)
CUDA_VISIBLE_DEVICES= ctest --test-dir gene_finder_cpp/build   # CPU-only: GPU cases skip
```

`DGF_GPU_TESTS=1` adds the GPU output-identity checks and `DGF_PARITY=1` the C++ <-> Python parity test.

## Regression suite

`gene-finder regression` re-measures what the shipped models score and how fast the engine runs, and compares
each number to a committed baseline with an explicit tolerance. It catches accuracy, output and runtime regressions
that the unit tests cannot see, because they need the development genomes, the deployed engines and a GPU.

### Running it

```bash
gene-finder regression                    # = --quick
gene-finder regression --full
gene-finder regression --quick --runtime  # add the runtime checks (keyed by power profile)
gene-finder regression --runtime-only
gene-finder regression --full --models lean_cl1_edge,lean_cl1_edge_fast_c032   # restrict the per-model checks
gene-finder regression --full --only altcode,parity                             # run a subset of the checks
gene-finder regression --list --full --runtime                                  # list the checks
```

Each tier prints a table (check, metric, measured, baseline, tolerance, status, note), then any notes (for example
a GFF3 diff summary, or "the engine bundle differs from the baseline run"), and finally one line per check with its
duration. The exit status is **1** on any `FAIL` or `ERROR`, or for a check that has no baseline (`NEW`). `SKIP`
(missing data / engine / power profile) does not fail.

### Tiers

- `--quick` (C++ only): F1 on 10 of the 98 development genomes, sha256 identity of the output, the genetic-code
  picks on 85 genomes and P0 / P1 / P2 F1 on 300 metagenome fragments per length.
- `--full`: the 98-genome F1 of all seven models, output identity, the table-4 / 25 test genomes on both backends,
  1,000 fragments per length, the genetic-code picks of both backends and Python <-> C++ parity.
- `--runtime`: engine run times on one genome and on CAMI MEGAHIT, against baselines recorded in the `performance`
  power profile (+10 %); skipped in another profile.

The baselines are in `tests/regression/baselines.json`; `--record` rewrites them.

### Data it reads

Every path can be overridden by an environment variable. The study-data inputs are not in this repository and have
no default: set the variable to wherever you keep them (unset, their checks are skipped).

| input | default | env |
|---|---|---|
| `dgf_infer` (+ the `dgf_cpp` module of a source build, for the `gcode_cpp` checks) | the installed `dgf_infer`, else a source build's | `DGF_INFER`, `DGF_CPP_PYDIR` |
| deployed engines | `outputs/rt_engines/<gpu-key>/` (`gene-finder deploy`) | `DGF_ENGINE_ROOT` (the `<gpu-key>` directory or the one above it) |
| checkpoints | `models/genemodel/` | `DGF_MODELS_DIR` |
| 98 development genomes | `$DGF_WORK_DIR/ncbi_eval_v3` ([Reproduce](Reproduce.md) downloads them there) | `DGF_EVAL_DIR` |
| table-4/25 test genomes (`t4/`, `t25/`; the 3 extra table-25 genomes of the genetic-code check are read from `<dir>/train/t25` of `download_full_table.sh <dir>`) | none; [Reproduce](Reproduce.md) sets it | `DGF_ALTCODE_DIR` |
| metagenome fragments (`frags_<L>.npz`) | none (study data) | `DGF_REGRESSION_FRAGS` |
| their source genomes (species panel) | none (study data) | `DGF_SPECIES_DIR` |
| reference phages | none (study data) | `DGF_PHAGE_DIR` |
| CAMI MEGAHIT contigs (one FASTA) | none (study data) | `DGF_REGRESSION_MEGAHIT` |
| runtime genome (*Caldicellulosiruptor saccharolyticus* DSM 8903, GCF_000016545.1, one FASTA; [Reproduce](Reproduce.md) downloads it) | none | `DGF_RUNTIME_GENOME` |

A missing or unset input makes its check `SKIP` (with the path or the variable in the message), not fail. Scratch
files go to `outputs/regression/run_<timestamp>/` (`--work-dir` to reuse one). `--out results.json` saves every
measured value with the provenance.
