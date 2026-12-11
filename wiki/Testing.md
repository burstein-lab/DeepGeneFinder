# Testing

DeepGeneFinder has three layers of tests:

| layer | command | needs |
|---|---|---|
| Python unit tests | `python -m unittest discover -s tests -p "test_*.py"` | nothing: CPU, no data, no network (this is what CI runs) |
| C++ tests | `cd gene_finder_cpp/build && ctest --output-on-failure` | a C++ build; GPU / engine cases skip without them |
| regression suite | `gene-finder regression` | the development genomes, deployed engines and a GPU |

> **Study data.** The opt-in real-data tests (`DGF_REALDATA=1`) and the regression suite read genome sets that are
> not in this repository (the development genomes, CAMI assemblies, metagenome fragments and reference phages) and,
> for the speed presets, the downloaded models. The genome accessions are
> listed under [Genome sets](Genome-Sets.md) and the download steps are in [Reproduce](Reproduce.md). Without the
> data these checks skip (or, with the opt-in flag set, fail and name the missing path).

## Python unit tests

The suite is plain `unittest`; pytest can collect it.

```bash
python -m unittest discover -s tests -p "test_*.py"                                # everything (CPU, data-free)
python -m unittest -v tests.inference.test_post_processing                         # one module
python -m unittest -v tests.model.test_model.GeneModelTests.test_forward_pass_shape # one test
CUDA_VISIBLE_DEVICES= python -m unittest discover -s tests -p "test_*.py"          # force CPU
```

Shared fixtures: `tests/helpers.py` (`tiny_up_start_model` and other small models, ORF reference scanners). Use them
instead of a per-file copy.

A default run skips the tests whose prerequisites are absent. Every skip says why; nothing that is merely "not
applicable" fails. There are four kinds of gate.

### 1. The C++ module and binary

Tests of the C++ backend and of C++ <-> Python parity need the pybind11 module `dgf_cpp` (built into
`gene_finder_cpp/build/`) on the import path, or the `gene_finder_cpp/build/dgf_infer` binary:

- `tests/inference/test_post_processing_cpp_parity.py`, the `dgf_infer` cases of
  `tests/inference/test_post_processing.py`;
- `tests/e2e/test_cpp_single_pass_{pipeline,parity}.py`, `tests/e2e/test_cpp_python_coord_convention_parity.py`.

```bash
(cd gene_finder_cpp && ./build.sh)          # builds dgf_cpp*.so + dgf_infer, runs ctest
PYTHONPATH=gene_finder_cpp/build python -m unittest discover -s tests -p "test_*.py"
```

### 2. GPU / CUDA / TensorRT

The GPU ORF-finder tests need CuPy and a visible CUDA device (not just an importable CuPy); the export tests need
TensorRT (`pip install -e ".[trt]"`, which also installs `onnx`).

### 3. Opt-in environment variables

| variable | enables | needs |
|---|---|---|
| `DGF_REALDATA=1` | `tests/evaluation/test_genome_eval.py`'s real-data case: a small genome-F1 smoke test of the default model on the evaluation and tuning genomes | `models/` and the genomes of `$DGF_EVAL_DIR` / `$DGF_TUNE_DIR` ([Reproduce](Reproduce.md)). With the flag set, missing data is a **failure**, not a skip |
| `DGF_NETWORK=1` | NCBI download tests: `tests/codon_table/test_e2e_download.py`, `tests/e2e/test_orf_extraction_t11.py` | network; they skip cleanly when NCBI is unreachable |
| `DGF_REGRESSION=1` | `tests/regression/test_regression_opt_in.py`, a wrapper around `gene-finder regression` (`DGF_REGRESSION_TIER=full`, `DGF_REGRESSION_RUNTIME=1`) | engines, genomes and a GPU; see [the regression suite](#regression-suite) |

The data locations follow `gene_finder/utils/default_paths.py`
([Configuration reference](Configuration-Reference.md#environment-variables)).

### 4. C++ tests (`ctest`)

```bash
(cd gene_finder_cpp && ./build.sh)                   # configure, build, ctest
(cd gene_finder_cpp/build && ctest --output-on-failure)
CUDA_VISIBLE_DEVICES= ctest --test-dir gene_finder_cpp/build   # CPU-only: GPU cases skip
```

Every GoogleTest case is its own ctest (`dgf_add_gtest()` in `gene_finder_cpp/CMakeLists.txt`), so `ctest -R`
selects single cases, and a case that needs a missing GPU, engine, assets or data is reported as skipped, not passed.
Shared test helpers: `tests/test_{gpu,tmp,preds}.hpp`. The inputs are CMake cache variables, overridden by
environment variables of the same names:

- `DGF_TEST_SP_ENGINE`: a `*.singlepass.json` for the single-pass engine tests (default: the `lean_cl1_edge` engine
  `gene-finder deploy` installed for this GPU under `outputs/rt_engines/`);
- `DGF_RERANKER_BIN`: the re-ranker parity test (default: `models/genemodel/lean_cl1_edge.reranker.bin` when
  present);
- `DGF_PARTIAL_ASSETS` (CMake `-DDGF_PARTIAL_ASSETS_DIR`): partial genes (default:
  `models/genemodel/lean_cl1_edge.partial/`);
- the codon-classifier end-to-end test reads the FASTAs cached by the Python end-to-end test (`DGF_NETWORK=1`).

Opt-in checks:

- `DGF_GPU_TESTS=1` adds
  - `gpu_checks` (`tests/gpu_checks.py`): byte-identical `dgf_infer` output across pipeline counts, sharding,
    packing, streaming and gzip input, plus a `--serve` smoke test (genomes: `DGF_EVAL_DIR`; engine:
    `DGF_TEST_SP_ENGINE` or the deployed `lean_cl1_edge`; `DGF_BASELINE_INFER` compares with another build);
  - two in-process checks, `test_pipeline` `CanonicalCandidateOrder` and `test_partial_genes`
    `Open3GpuMatchesHostEnumeration`;
  - in the Python suite, `tests/e2e/test_cpp_single_pass_paths.py`: single-pass paths no shipped engine uses,
    checked against PyTorch (about 6 min).
- `DGF_PARITY=1` adds the C++ <-> Python parity test (`cpp_python_parity`).

```bash
DGF_GPU_TESTS=1 ctest --test-dir gene_finder_cpp/build -R gpu_checks --output-on-failure
DGF_GPU_TESTS=1 ctest --test-dir gene_finder_cpp/build -R "CanonicalCandidateOrder|Open3GpuMatchesHostEnumeration"
DGF_PARITY=1 ctest --test-dir gene_finder_cpp/build -R cpp_python_parity --output-on-failure
```

A ctest compares the `dgf_infer --help` block in [CLI reference](CLI-Reference.md#c-cli) with the binary byte for
byte: change both together.

**Backend parity.** The real-data C++/Python comparison (`gene_finder_cpp/tests/test_cpp_python_comparison.py`)
reads `DGF_PARITY_FASTA` / `DGF_PARITY_CKPT` / `DGF_PARITY_ENGINE`, else the repository defaults
(`lean_cl1_edge.pt`, the deployed engine and the tracked `gene_finder_cpp/tests/data/v3_golden.fa`); its opt-in
end-to-end class takes `DGF_TEST_SP_ENGINE` / `DGF_TEST_CKPT` / `DGF_TEST_FASTA`. The pass/fail criterion is the
regression suite's `parity` and `identity` checks; every `gene-finder deploy` also checks the engine against the
PyTorch model in fp32 (`cpp_fidelity` in the engine sidecar).

```bash
python gene_finder_cpp/tests/test_cpp_python_comparison.py      # ORFs, tokens, scores, stage by stage
python -m unittest discover -s tests/e2e -p "test_cpp*.py"      # end-to-end (skips without GPU / dgf_cpp)
gene-finder regression --full --only parity,identity            # calls vs Python; output sha256 vs golden
```

### Everything

```bash
(cd gene_finder_cpp && ./build.sh)
PYTHONPATH=gene_finder_cpp/build DGF_REALDATA=1 DGF_NETWORK=1 \
    python -m unittest discover -s tests -p "test_*.py"        # GPU otherwise idle
DGF_REGRESSION=1 python -m unittest -v tests.regression.test_regression_opt_in
```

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

GPU work takes a shared file lock one check at a time when `DGF_GPU_LOCK` names one (default: no lock), and first
waits for 6000 MiB of free VRAM (`DGF_GPU_MIN_FREE_MIB`). The runtime tier holds the lock for its whole duration.

### Tiers

On an RTX 4080 Laptop GPU the quick tier takes a few minutes of wall time; the full tier adds about 2.5 min of GPU
work and the Python table-4 benchmark (a few minutes; leave it out with `--only` when you need only the C++ checks).

**`--quick`** (C++ only; target <= 5 min)

| check | what | tolerance |
|---|---|---|
| `f1_10genomes/lean_cl1_edge` | the `benchmark-genome --cpp-sidecar --rerank` protocol (`genome_eval.evaluate_cpp`) on 10 of the 98 development genomes (every 9th, alphabetical): micro / macro F1, reference-gene count | +/-0.0005 F1, count exact |
| `identity/lean_cl1_edge` | sha256 of the `dgf_infer` GFF3 / .faa / .ffn on 3 inputs x partial genes off / on: one genome (*Streptobacillus moniliformis*, 1.7 Mbp), the first 300 CAMI MEGAHIT contigs, the partial-gene golden FASTA (`gene_finder_cpp/tests/data/v3_golden.fa`); input sha256s too | exact; on a mismatch a call-level diff against the stored golden GFF3 (`tests/regression/golden/`) |
| `gcode_cpp_cpu`, `gcode_cpp_gpu` | the C++ genetic-code classifier (`dgf_cpp.classify_fasta`, CPU and GPU backends; `dgf_infer --genetic-code 0` uses the GPU one) on 85 genomes: 40 reference phages, 20 table-4 test genomes, 5 table-25 genomes (the 2 table-25 test genomes + 3 training genomes), 20 table-11 development genomes | every pick exact |
| `metagenome_300x3/lean_cl1_edge/{complete,partial}` | P0 / P1 / P2 F1 (`fragment_scoring`) on the first 300 metagenome fragments at 1, 5 and 20 kb, `dgf_infer --no-gbm --genetic-code 11`, with and without `--partial-genes` | +/-0.0005 |

**`--full`**

| check | what | tolerance |
|---|---|---|
| `f1_98genomes/<model>` x 7 | the 98-genome C++ F1 with the re-ranker, for every shipped model (the [Model card](Model-Card.md) values; the speed presets are a separate download, a missing one is skipped) | +/-0.0005 |
| `identity/lean_cl1_edge` | as in `--quick` | exact |
| `altcode_cpp_t{4,25}/lean_cl1_edge` | the held-out table-4 (73) / table-25 (2) test genomes through `dgf_infer --genetic-code 4/25`, exact-match micro / macro F1 with `altcode_eval`'s ground truth. Not the `benchmark-altcode` protocol, so its values differ from that command's | +/-0.0005 |
| `metagenome_1000x3/lean_cl1_edge/{complete,partial}` | as in `--quick`, 1000 fragments per length | +/-0.0005 |
| `gcode_cpp_cpu`, `gcode_cpp_gpu`, `gcode_python` | the same 85 genomes, both C++ backends and the Python classifier (`identify-table`) | exact |
| `parity/lean_cl1_edge/<genome>` | `gene-finder predict` (PyTorch fp16, re-ranker on) vs `dgf_infer` on one genome: the fraction of calls only one backend makes | +/-0.001 (fp16 scores on a threshold flip about 0.1 % of calls) |
| `altcode_python_t{4,25}/lean_cl1_edge` | `gene-finder benchmark-altcode --no-prodigal` at its defaults (the checkpoint's thresholds, fp16) | +/-0.0005 |

**`--runtime`** (adds about 1 min; `--runtime-only` runs it alone)

`dgf_infer -v --pipelines auto` with the `norr` ("no re-ranker") engine sidecar `<stem>.norr.singlepass.json`
([Reproduce](Reproduce.md#speed)), on a 2.97 Mbp genome (*Caldicellulosiruptor saccharolyticus*, 10 reps) and on the
CAMI MEGAHIT set (311 Mbp, 3 reps), for `lean_cl1_edge`, `lean_cl1_edge_fast_c016w24` and `lean_cl1_edge_fast_c004w16`.
One warm-up per job, then interleaved reps; the checks compare **medians** of the engine's own `Total time` and of
the process wall time (spawn to reap).

- Tolerance: **+10 %**. A slowdown beyond it fails. A speed-up passes and the note shows it (re-record when the
  speed-up is intended).
- Runtime depends on the power state, so the baselines are keyed by `/sys/firmware/acpi/platform_profile`
  (`performance`, `balanced`, ...). With no baseline for the current profile the runtime tier is **skipped** with a
  message: switch the profile (`powerprofilesctl set performance`) or record baselines for it.
- The committed `performance` values are 150 W medians on an RTX 4080 Laptop GPU, the slowest of three
  `--runtime-only --record` runs; re-record them the same way, on an idle GPU in the performance profile.
- Another GPU process during the run prints a warning: the timings are not clean.

### Baselines

All baselines live in `tests/regression/baselines.json`:

```json
{"schema": 1,
 "quick":   {"provenance": {...}, "checks": {"<check>": {"<metric>": {"value": 0.8856, "tol": 0.0005, "mode": "abs"}}}},
 "full":    {...},
 "runtime": {"performance": {"provenance": {...}, "checks": {...}}, "balanced": {...}}}
```

- `mode`: `abs` passes when |measured - value| <= tol, `exact` passes on equality (sha256s, picks, counts), and
  `slowdown` passes when measured <= value x (1 + tol).
- `provenance` records the run the values came from (date, commit, `dgf_infer`, checkpoint and engine sha256s, GPU,
  driver, power limit and profile, host label `$DGF_REGRESSION_HOST`). When the current run differs from it, the
  report lists the differences, which usually explains a failure.
- `tests/regression/golden/*.gff3.gz` holds the golden GFF3s of the identity check, for the diff summary.

### Updating the baselines

Re-record only on purpose, when a change that is meant to move the numbers lands (a retrained model, a re-tuned
re-ranker, a deliberate post-processing change):

```bash
gene-finder regression --quick --record              # rewrites the quick block (+ golden/)
gene-finder regression --full --record               # rewrites the full block
gene-finder regression --runtime-only --record       # rewrites runtime[<current platform_profile>]
gene-finder regression --full --record /tmp/b.json   # or record into another file first and diff it
```

`--record` writes only the checks that ran (`--only` re-records a subset), keeps each metric's committed tolerance
and mode, and replaces the tier's provenance. Review `git diff tests/regression/` before committing, and say in the
commit message why the numbers moved.

### Data it reads

Every path can be overridden by an environment variable. The study-data inputs are not in this repository and have
no default: set the variable to wherever you keep them (unset, their checks are skipped).

| input | default | env |
|---|---|---|
| `dgf_infer` (+ the `dgf_cpp` module next to it) | `gene_finder_cpp/build/dgf_infer` | `DGF_INFER`, `DGF_CPP_PYDIR` |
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

### Adding a check

`gene_finder/evaluation/regression/`: `core.py` (paths, baselines, comparison, provenance, GPU lock), `checks.py`
(the checks; they call the project's evaluators `genome_eval.evaluate_cpp`, `altcode_eval` and `fragment_scoring`,
so no scoring protocol is re-implemented) and `cli.py` (tiers, `--record`, the report). To add a check, write a
`check_<x>(ctx, name, ...) -> CheckResult` that fills `res.metrics` with `Metric(value, tol, mode)`, add it to
`cli.plan()`, and record its baseline.
