# C++/CUDA/TensorRT engine

`gene_finder_cpp/` is the inference backend for large inputs. It runs the same `GeneModel` checkpoints as the Python
path, with the same k=1 token encoding, ORF finder rules, genetic-code classifier, re-ranker, WIS, length thresholds,
partial-gene step and writers, so the same scores give the same calls
([how the two backends' outputs compare](Compatibility.md#byte-identity-and-the-regression-suite)). The entry points
are the `dgf_infer` CLI and the `dgf_cpp` Python module.

Speed of every shipped model, on one genome and on metagenome assemblies, is on the [Model card](Model-Card.md#speed).

Requirements: Linux x86-64, an NVIDIA GPU, CUDA 12 and TensorRT 10 ([Build](#build)). Without a GPU use the Python
backend ([Python inference](Inference-Python.md)).

## Quick start

```bash
pip install -e ".[trt]" --extra-index-url https://download.pytorch.org/whl/cu128   # TensorRT, onnx, pybind11
pip install tensorrt==10.8.0.43                  # TensorRT of the C++ build (see "Build" below)
(cd gene_finder_cpp && ./build.sh)               # build once per machine
gene-finder deploy --ckpt models/genemodel/lean_cl1_edge.pt --genomes my_genomes/   # once per GPU and model

DGF=gene_finder_cpp/build/dgf_infer
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)   # the engine sidecar deploy installed
$DGF genome.fasta "$E" genes.gff3                          # one genome
$DGF --partial-genes contigs.fa "$E" genes.gff3            # assembly / MAG / short contigs
mkdir -p out
printf 'a.fasta\tout/a.gff3\nb.fasta\tout/b.gff3\n' > jobs.tsv
$DGF --pipelines auto --manifest jobs.tsv "$E"             # many genomes, one engine load
```

The engine reads the thresholds, re-ranker and partial-gene assets from the engine sidecar and detects the genetic code,
so the defaults reproduce the model's tuned calls with no flags. The model files come from
[Getting the models](Installation.md#getting-the-models).

**Assemblies and MAGs:** the defaults plus `--partial-genes`, as in Python ([Partial genes](Partial-Genes.md)).

## Build

Requirements: CUDA toolkit 12.x, TensorRT 10 (C++ headers and libraries; tested with 10.8), CMake >= 3.25, a C++17
compiler, pybind11 in the Python environment for the `dgf_cpp` module (the `trt` extra installs it), and the same
TensorRT version in Python (`pip install tensorrt==<version>`, e.g. `tensorrt==10.8.0.43`), because `deploy` builds
the engines in Python and the C++ engine loads only engines built by its own TensorRT version. Optional:
OpenMP, zlib (gzip FASTA input), Arrow/Parquet (Parquet output), GTest (fetched if missing).

```bash
cd gene_finder_cpp
./setup_deps.sh --check            # what is found: CUDA, CMake, compiler, TensorRT SDK, pybind11, Arrow, GTest
./setup_deps.sh --install-ubuntu   # if needed: TensorRT 10.8 SDK + Arrow under $HOME (Ubuntu 24.04, no root)
./build.sh            # sources setup_env.sh, configures build/, builds, runs ctest
```

The pip `tensorrt` wheel is not enough for the C++ build: it has no C++ headers (`NvInfer.h`). Without the SDK,
`build.sh` builds the library and `dgf_cpp` but not `dgf_infer`, and says so at the end. Install the SDK with
`setup_deps.sh` as above, or point `TENSORRT_ROOT` at an unpacked TensorRT tarball
([Build without root](#build-without-root-hpc)).

`build.sh` builds the bindings for one interpreter: `$PYTHON`, else the active virtualenv's `python`, else
`python3` on `PATH`. It passes that interpreter to CMake as `Python_EXECUTABLE`, so `dgf_cpp` matches the Python you
run `gene-finder` with. The binary is `gene_finder_cpp/build/dgf_infer`; it is not put on `PATH`. By hand:

```bash
cd gene_finder_cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DDGF_BUILD_PYTHON=ON -DDGF_BUILD_TESTS=ON -DPython_EXECUTABLE="$(which python)"
cmake --build build -j"$(nproc)"
cd build && ctest --output-on-failure
```

`./clean.sh` removes `build/` and `build_*/`. `dgf_infer --version` and `dgf_cpp.__version__` print the project
version.

### CMake options

| option | default | description |
|---|---|---|
| `DGF_BUILD_PYTHON` | ON | pybind11 module `dgf_cpp` |
| `DGF_BUILD_CLI` | ON | `dgf_infer` |
| `DGF_BUILD_TESTS` | ON | GoogleTest suite |
| `DGF_WITH_PARQUET` | OFF | Parquet output via Arrow, as the plugin `libdgf_parquet.so`: keep it next to `dgf_infer` |
| `DGF_WITH_OPENMP` | ON | multi-threaded host stages |
| `DGF_MARCH_NATIVE` | ON | `-march=native`; turn off for portable binaries (the Docker image does) |
| `DGF_CUDA_ARCH` | `70;75;80;86;89;90` | target SM architectures (`native` builds faster locally) |
| `DGF_TRT_DLOPEN` | ON | load libnvinfer at run time with `dlopen`; OFF links it |
| `DGF_WITH_NVTX` | OFF | NVTX ranges for Nsight Systems / Compute |
| `DGF_WARNINGS` | ON | `-Wall -Wextra` on every first-party target (no `-Werror`) |
| `TENSORRT_ROOT` | - | environment or CMake variable naming a user-installed TensorRT tree |

### Build without root (HPC)

`setup_env.sh` (sourced by `build.sh`) has no machine-specific paths. It resolves each dependency from a pre-set
variable (`TENSORRT_ROOT`, `ARROW_PREFIX`, `GTEST_PREFIX`, `CMAKE_CUDA_COMPILER`), common user-local locations, then
the install prefixes in `DGF_SITE_PREFIXES` and the environment modules in `DGF_ENV_MODULES` (space-separated
`module load` names; both empty by default). Install TensorRT and Arrow to user-writable prefixes (configure fetches
nlohmann/json, and GTest when missing, so it needs network access):

```bash
# TensorRT (tarball from developer.nvidia.com/tensorrt)
export TENSORRT_ROOT=/path/to/TensorRT-10.x.x
export CMAKE_PREFIX_PATH="$TENSORRT_ROOT:$CMAKE_PREFIX_PATH"
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:$LD_LIBRARY_PATH"

# Arrow/Parquet (optional, from source)
git clone https://github.com/apache/arrow.git
cmake -S arrow/cpp -B arrow-build -DCMAKE_INSTALL_PREFIX="$ARROW_PREFIX" -DARROW_PARQUET=ON -DARROW_FILESYSTEM=ON
cmake --build arrow-build -j && cmake --install arrow-build

# DeepGeneFinder
cmake -S gene_finder_cpp -B gene_finder_cpp/build \
  -DTENSORRT_ROOT="$TENSORRT_ROOT" \
  -DArrow_DIR="$ARROW_PREFIX/lib/cmake/Arrow" -DParquet_DIR="$ARROW_PREFIX/lib/cmake/Parquet" \
  -DDGF_WITH_PARQUET=ON -DDGF_BUILD_TESTS=ON
cmake --build gene_finder_cpp/build -j
```

## Deploying a model on a GPU: `gene-finder deploy`

TensorRT engines are specific to a GPU model and TensorRT version, and the fastest encoder tile, fusion batch and
number of concurrent pipelines depend on the GPU. One command per (GPU, checkpoint), about 10-20 minutes (the
`deploy` line of the [quick start](#quick-start)).

`--genomes` is a directory of genome FASTAs used to time the candidate engines (without it: the genomes in
`$DGF_EVAL_DIR`, else a synthetic random-sequence set); the tuned settings fit your data best when these genomes look
like it. Deploy:

1. reads `<ckpt>.thresholds.json` (required; shipped with every model) and `<ckpt>.reranker.bin`, and embeds or
   copies them next to the engine, so the engine directory can be moved as a whole;
2. builds candidate engines with `gene-finder export-tensorrt`: one fusion engine per batch size, one encoder engine
   per tile, and a segment-masked encoder for small contig windows;
3. times them with `dgf_infer` on a size-stratified calibration set: tile, then fusion batch, then the number of
   pipelines (capped by measured VRAM);
4. checks that the winner reproduces the PyTorch model ([fidelity check](#fidelity-check)) and fails otherwise;
5. installs the engines, the engine sidecar `<stem>.singlepass.json` (its `tuned` block is what `--pipelines auto`
   reads) and `deploy.json` (every measurement) under `outputs/rt_engines/<gpu-key>/<stem>/` (`<gpu-key>` = GPU
   name + SM + TensorRT version);
6. copies the partial-gene assets `<stem>.partial/` next to the engine after checking that the engine's partial calls
   equal Python's ([details](Partial-Genes-Cpp.md#deployment)), and times the `--partial-genes` overhead;
7. with `--validate`, runs `benchmark-genome --cpp-sidecar` on `--genomes` (real genomes with a `{name}.gff` each).

All flags and defaults: [CLI reference](CLI-Reference.md#deploy). Built candidates stay in `<out>/build/`, so an
interrupted deploy resumes (same checkpoint, precision, GPU and TensorRT version).

### Fidelity check

Every single-pass export (and so every `deploy`) scores all candidate ORFs of a 400 kb test genome through the built
engine and through the PyTorch model in fp32 (`gene_finder/inference/export/cpp_fidelity.py`), records
`cpp_fidelity: {n, corr, mean_abs, max_abs, flips_at_0.5, ok}` in the sidecar, and fails when the per-candidate
correlation is below the precision's floor (fp32 0.99999, fp16 0.9999, bf16 0.999) or mean |d| > 2e-3 (unless
max |d| <= 1e-3). The export is staged and moved into place only after the check passes.

### Exporting a single engine (no tuning)

```bash
gene-finder export-tensorrt --ckpt model.pt --output model --precision fp16
```

Prefer `deploy`, which also tunes, verifies and installs the engines; `gene-finder export-tensorrt --help` lists the
flags. It writes the engine files and `<x>.singlepass.json`. **Use fp16** (the default): the same F1 as bf16 and
faster; T4/V100-class GPUs have no bf16 tensor cores.

## `dgf_infer`

```text
dgf_infer [OPTIONS] <fasta_file> <sidecar> <output_file>
dgf_infer [OPTIONS] --manifest <jobs.tsv> <sidecar>
dgf_infer [OPTIONS] --serve <sidecar>
```

`<sidecar>` is the deployed `<stem>.singlepass.json`.
Every option, with its default, is in the full `--help` text in the [CLI reference](CLI-Reference.md#c-cli).
The ones most runs need:

| option | default | description |
|---|---|---|
| `-f, --format FMT` | from the extension | `csv`, `tsv`, `gff3`, `bed`, `parquet` (needs `-DDGF_WITH_PARQUET=ON`), `faa`, `ffn` |
| `--faa` / `--ffn` | off | also write `<output-without-extension>.faa` / `.ffn` ([ids](Output-Formats.md)) |
| `--partial-genes` | off | also call genes cut by a contig edge ([partial genes](#partial-genes)) |
| `--no-gbm` | off | re-ranker off on every contig, base thresholds (= Python `--no-gbm`) |
| `--genetic-code N` | 0 (auto) | NCBI table: 0 = auto, 4, 11, 25 |
| `--manifest FILE` / `--serve` | | many genomes per process: a `<fasta>\t<output>` list, or jobs read from stdin with the engines kept loaded |
| `--pipelines N\|auto` / `--devices LIST` | 1 / `-d` | GPU pipelines per device (`auto` = the sidecar's tuned value) / CUDA devices |

```bash
DGF=gene_finder_cpp/build/dgf_infer
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
$DGF --faa --ffn genome.fasta "$E" genes.gff3              # + proteins and CDS
$DGF --genetic-code 4 mycoplasma.fna "$E" genes.gff3       # pin the table
```

### Exit status and errors

Usage errors and invalid values (an unknown option, a wrong number of positional arguments, a non-integer number, an
out-of-range value, a malformed sidecar) exit with status 1 before any GPU work, with the reason on stderr. Run-time
errors also exit 1; in `--serve` mode a failed job prints `ERROR` and the server keeps running.

### Input FASTA

Records are read as by the Python reader (`gene_finder.preprocess.fasta`): a record starts at a `>` at the start of
a line and its id is the first word of the header; gzip input is detected from the content (a build without zlib
says so). A file without records gives no genes and exit 0.

### Pipeline in brief

FASTA read and cleaned (memory-mapped; the first input is prefetched while the engines load) -> genetic-code
classification -> ORF finder on the GPU -> N filter -> single-pass scoring (the encoder engine runs once per contig
segment; fused kernels pool per-ORF features from that map; contigs are packed into scoring units) -> per-stop argmax
-> re-ranker on contigs >= 100 kb -> WIS -> length thresholds -> optional partial-gene step -> writers. Post-processing of
genome N overlaps GPU scoring of genome N+1 (`--manifest`); on large inputs it is streamed per finished unit. Output
is byte-identical for any pipeline count, sharding and packing setting, and run to run.

### Genetic code

`--genetic-code 0` (the default, as in Python) classifies each input before ORF extraction with the same classifier
as `gene-finder identify-table`; C++ (GPU and CPU backends) and Python pick the same table. It costs 2-8 ms on a
genome and about 0.1 s on a 300 Mbp assembly; pin `--genetic-code 11` to skip it. See
[Genetic codes](Genetic-Codes.md).

### ORF finder

ORFs are 90-100000 bp by default (`-m` / `-M`; a larger `-M` also works with `--partial-genes`). Ambiguous bases are
handled as in Python ([Quick start](Quick-Start.md#input-requirements)).

### Re-ranker

`<stem>.reranker.bin`, named in the sidecar, re-scores the per-stop survivors of contigs >= 100 kb; `--no-gbm` turns
it off. A missing file is reported on stderr and the run goes on without it. Design and file format:
[Re-ranker, C++ port](Re-ranker.md#the-c-port).

### Partial genes

`--partial-genes` (off by default) also calls 5'-open, 3'-open and both-open genes at contig edges with the model's
`<stem>.partial/` assets (from the sidecar; `--partial-assets DIR` overrides); from the same scores the calls equal
Python's. Output marks: [Output formats](Output-Formats.md#partial-genes); required settings and design:
[Partial genes in the C++ engine](Partial-Genes-Cpp.md); cost: [Model card](Model-Card.md#speed).

## Running fast on any GPU

`deploy` measures each machine instead of trusting a table. Per genome the engine does host FASTA reading and ORF
bookkeeping (CPU), the encoder over both strands (GPU, about half the GPU time), fusion batches (GPU) and host
post-processing (CPU). What limits throughput moves as the GPU gets faster:

| regime | symptom | lever |
|---|---|---|
| power / thermal cap (laptops, T4, L4) | clocks drop as work is added; `clocks_event_reasons` = SW power cap | less work per genome (a smaller [preset](Model-Card.md)); more pipelines do not help |
| GPU compute | GPU busy > 90 %, clocks stable | engine tile / batch (`deploy`), a smaller preset |
| launch / sync overhead | many tiny kernels, GPU busy 40-70 % on small contigs | contig packing (on by default) |
| CPU feed | GPU idle between genomes | more `--pipelines` (each has its own host thread) |

**Laptops and low-power cards** (RTX laptop GPUs, T4, L4, A2; 4-16 GB, 60-175 W):

- Check the power limit first: `nvidia-smi -q -d POWER`. On our test laptop (RTX 4080 Laptop) the `balanced`
  platform profile capped the GPU at 80 W, and `performance` (150-175 W) was 1.28x faster with no other change. Linux:
  `echo performance | sudo tee /sys/firmware/acpi/platform_profile`. Record the power state with any runtime you
  publish.
- Expect 1-4 pipelines from `deploy` (more for the small presets).
- 4-6 GB cards: peak VRAM is about 1.9 GB per pipeline on a 12 Mbp contig; `--pipelines auto` caps by free VRAM. If
  needed, shrink the map: `DGF_SP_MAP_BUDGET_MB=128`.
- T4 (sm75): fp16 only.

**Large workstation cards** (RTX 4090/5090, RTX 6000 Ada, A6000, L40S): the CPU side starts to dominate. Expect more
pipelines and give the machine >= 2 free CPU cores per pipeline. If `deploy` picks the largest tile or batch, widen
the sweep: `--tiles 65536,131072,262144,524288 --batches 4096,8192,16384`.

**Datacenter GPUs** (A100, H100/H200, B200):

- Many pipelines per GPU (`--pipelines auto` scales with free VRAM).
- The CPU feed is the likely limit: pin each process to the CPU socket nearest its GPUs
  (`numactl --cpunodebind=<n> --membind=<n> dgf_infer --devices <gpus on node n> ...`).
- Large VRAM allows a larger `DGF_PACK_BP` (default 4 Mbp) for metagenomes with tens of thousands of contigs.
- **MIG:** a CUDA process sees one MIG instance, so run one process per slice, each on its share of the jobs, and
  run `deploy` once on a slice (it is a different "GPU" to TensorRT):

  ```bash
  sudo nvidia-smi -mig 1 && sudo nvidia-smi mig -cgi 19,19,19,19,19,19,19 -C && nvidia-smi -L
  split -n l/7 -d jobs.tsv part_                  # 7 manifests
  i=0; for uuid in $(nvidia-smi -L | grep -o 'MIG-[0-9a-f-]*'); do
      CUDA_VISIBLE_DEVICES=$uuid gene_finder_cpp/build/dgf_infer --pipelines auto --manifest part_0$i "$E" &
      i=$((i+1)); done; wait
  ```

**Multi-GPU servers:** `--devices 0,1,...` runs `--pipelines` per device with one shared genome queue (identical GPUs,
one engine; untested on more than one GPU). With mixed GPU models, run `deploy` on each model and one
process per model (`CUDA_VISIBLE_DEVICES`): an engine is valid only for the GPU and TensorRT version it was built on.

**GPUs without tensor cores** (Pascal and older): `gene-finder deploy --precision fp32`.

### Input types

- **Complete genomes / few contigs:** nothing extra. One genome uses one pipeline unless it has several comparable
  contigs.
- **One large multi-contig FASTA** (metagenome, concatenated assemblies): with `--pipelines` > 1 the contigs are
  sharded over the pipelines (`--shard-contigs auto`: >= 2 contigs and none > 50 % of the bases); the output is
  byte-identical to the unsharded run.
- **Fragmented assemblies:** contigs on the same strand are packed into one scoring call (`DGF_PACK_BP`, default
  4 Mbp, `0` = per contig); bit-identical scores.
- **Many genomes:** use `--manifest` (one process, many inputs) or `--serve` (engines stay loaded) instead of one
  process per genome; each process pays the start-up (CUDA context creation and engine loading;
  [Model card](Model-Card.md#speed)). Enable GPU persistence mode (`sudo nvidia-smi -pm 1`), otherwise the driver
  tears the GPU down between processes.

### Memory

GPU memory is bounded: the single-pass scorer works in segments of a fixed map budget (`DGF_SP_MAP_BUDGET_MB`), so it
does not grow with contig or genome length, and `--manifest` frees each genome before the next. Host memory grows
with the size of one input FASTA, far less than in Python `predict`, so use the C++ engine for assemblies of hundreds
of Mbp (both peaks on one such assembly: [Python inference](Inference-Python.md#memory)).

### Checking a new GPU

1. `nvidia-smi --query-gpu=clocks.sm,power.draw,power.limit,clocks_event_reasons.active --format=csv -lms 500` during
   a run: power at the limit and reason `0x4` = power-bound (more pipelines will not help).
2. `DGF_CLEAN_EXIT=1 nsys profile -t cuda -o run gene_finder_cpp/build/dgf_infer ...`: GPU busy % and the top kernels
   (without `DGF_CLEAN_EXIT=1` the process exits before the trace is flushed).
3. Accuracy: `gene-finder benchmark-genome --cpp-sidecar <sidecar> --rerank` on genomes with GFF annotation
   ([Benchmarking](Benchmarking.md)).

### Environment knobs

`DGF_*` environment variables are diagnostics, A/B switches or tuning; none is needed for normal use. Every on/off
knob parses the same way: unset or empty = default, `0` / `off` / `false` / `no` (any case) = off, anything else =
on. The useful ones:

| knob | default | meaning |
|---|---|---|
| `DGF_PACK_BP` | 4000000 | contig packing size; 0 = per contig |
| `DGF_SP_MAP_BUDGET_MB` | unset: 1 GiB nominal (about 256 MB of maps per pipeline) | map budget per segment in real bytes (bigger = fewer segments, more VRAM) |
| `DGF_STAGE_PROFILE=1` | off | per-stage times on stderr (also `-v`) |
| `DGF_STARTUP_TRACE=1` | off | start-up phase marks |
| `DGF_CLEAN_EXIT=1` | off | run destructors at exit; needed for `nsys` / `ncu` |
| `DGF_DEFERRED_TEARDOWN=0` | on | wait for the driver teardown before exit (when measuring VRAM or wall time across processes) |
| `DGF_WARMUP_BP` | tile + 4096 | warm-up contig length; 0 = no warm-up |
| `DGF_DUMP_SCORES=<file>` | - | append every candidate's score (fidelity checks) |

The full list is the header comment of `gene_finder_cpp/include/dgf/env.hpp`.

## Python bindings: `dgf_cpp`

`build.sh` puts the module in `gene_finder_cpp/build/` (add it to `PYTHONPATH`).

```python
import glob

import dgf_cpp

print(dgf_cpp.__version__, dgf_cpp.cuda_version, dgf_cpp.has_tensorrt)

config, json_loaded = dgf_cpp.PipelineConfig.from_engine(
    glob.glob("outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json")[0])
config.genetic_code = 0           # auto (default)
config.partial_genes = True       # optional; assets from the engine sidecar (config.partial_assets_dir)

pipeline = dgf_cpp.InferencePipeline(config)
pipeline.warmup()
preds = pipeline.predict("contigs.fasta")       # post-processing applied, as dgf_infer
names = pipeline.sequence_names()                # p.sequence_id indexes the FASTA records
for p in preds[:5]:                              # 0-based half-open; strand is +1 / -1
    print(names[p.sequence_id], p.start, p.stop, p.strand, round(p.score, 3), p.partial, p.reranked)

print(pipeline.resolved_genetic_code(), pipeline.stats().orfs_per_second)
dgf_cpp.write_predictions(preds, "out.gff3", pipeline.sequence_names(), dgf_cpp.OutputFormat.GFF3,
                          dgf_cpp.CoordConvention.Closed1)
```

| name | purpose |
|---|---|
| `PipelineConfig` | configuration: `from_engine(path)` -> `(config, json_loaded)`; fields: `include/dgf/config.hpp` |
| `PostProcessConfig` | `length_threshold_enabled`, `length_threshold_bins`, `length_threshold_bins_gbm`, `wis_enabled`, `wis_overlap_budget`, `wis_weight_fn`, `wis_cross_strand` |
| `InferencePipeline` | `predict(fasta, apply_post_processing=True)`, `predict_streaming(fasta, callback, sequences_per_batch)` (raw rows per batch, no post-processing; auto genetic code classifies the whole file first; no partial genes), `warmup()`, `stats()`, `sequence_names()`, `resolved_genetic_code()`, `take_clean_sequences()` |
| `GenePrediction` | `sequence_id` (index of the FASTA record; names from `sequence_names()`), `start`, `stop` (0-based half-open), `strand` (`+1` / `-1`), `frame`, `score`, `raw_score`, `reranked`, `partial` (`"00"`, `"10"`, ...), `length()`, `aa_length()` |
| `PipelineStats` | per-run counters and timings (`InferencePipeline.stats()`) |
| `OutputFormat` | `CSV`, `TSV`, `GFF3`, `BED`, `PARQUET`, `FAA`, `FFN` |
| helpers | `write_predictions`, `write_faa`, `write_ffn` (optional `file_stems`, one per record: pooled `{stem}\|` ids), `contig_labels`, `detect_output_format`, `translate_cds`, `make_length_bins`, `apply_length_conditional_threshold`, `apply_wis`, `apply_partial_genes`, `classify_fasta` |
| `defaults` | the engine defaults (`include/dgf/defaults.hpp`): `MIN_ORF_LEN`, `MAX_ORF_LEN`, `WIS_OVERLAP_BUDGET`, `AUTO_GBM_MIN_LEN`, `SCORE_THRESHOLD` and the re-ranker constants |
| low level | `NucleotideEncoder` (tokens 0 = PAD, 1 = N/other, 2-5 = A, C, G, T; the Python encoding), `codon_gc_features` (the per-ORF [GC1, GC2, GC3, log length] features), `SinglePassGeometry`, `SinglePassScorer` |

`write_predictions` defaults to 0-based half-open coordinates; pass `CoordConvention.Closed1` for the CLI's 1-based
CSV/TSV ([Output formats](Output-Formats.md)).

## Testing

`cd gene_finder_cpp/build && ctest --output-on-failure` runs the C++ suites (`build.sh` runs them after each
build); cases that need a missing GPU, engine or data are reported as skipped, not passed. The CPU-only run, the
inputs the tests read, the opt-in GPU checks (`DGF_GPU_TESTS=1`) and the C++ <-> Python parity tests are on
[Testing](Testing.md#4-c-tests-ctest).
