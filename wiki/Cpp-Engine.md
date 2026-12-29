# C++/CUDA/TensorRT engine

`gene_finder_cpp/` is the inference backend for large inputs. It runs the same `GeneModel` checkpoints as the Python
path, with the same k=1 token encoding, ORF finder rules, genetic-code classifier, re-ranker, WIS, length thresholds,
partial-gene step and writers, so the same scores give the same calls
([how the two backends' outputs compare](FAQ.md#do-python-and-c-give-the-same-output)). `gene-finder predict` runs it
([below](#from-gene-finder-predict)); the [`dgf_infer`](#dgf_infer) command and, in a source build, the `dgf_cpp`
Python module run it directly.

Speed on one genome and on metagenome assemblies: [Model card](Model-Card.md#speed).

Requirements: Linux x86-64 (glibc 2.28 or newer: RHEL 8, Ubuntu 20.04 and later) and an NVIDIA GPU of the Turing
generation or newer (compute capability 7.5 to 12.0), with driver 580 or newer for
`pip install "deepgenefinder[cuda13]"` or 525 or newer for `[cuda12]` (not for RTX 50 or B200); pip installs CUDA
and TensorRT ([Installation](Installation.md#install)). A source build needs the CUDA toolkit 12 or 13 and TensorRT 10
([Build](#build)). Without a GPU use the Python backend ([Quick start](Quick-Start.md)).

## Quick start

```bash
pip install "deepgenefinder[cuda13]"             # or [cuda12] (Installation)
gene-finder deploy                               # once per GPU, TensorRT version and model
gene-finder predict genomes/ -o results/         # predict runs on it (below)
```

In a source build, `deploy` puts the engines in `outputs/rt_engines/` ([Build](#build)).

The engine reads the thresholds, re-ranker and partial-gene assets from the engine sidecar and detects the genetic code,
so the defaults reproduce the model's tuned calls with no flags. The models come with the package
([Getting the models](Installation.md#getting-the-models)).

**Assemblies and MAGs:** the defaults, as in Python ([Partial genes](Partial-Genes.md)).

## From `gene-finder predict`

Once an engine is deployed, `gene-finder predict` runs it by itself: the same command and options as on the Python
backend, the same output folder.

```bash
gene-finder predict genomes/ -o results/              # Backend: C++ engine (TensorRT 10.16.1.11, model lean_cl1_edge) on <GPU>
gene-finder predict genomes/ -o results/ --backend python
```

`--backend auto` (the default) picks the engine when `dgf_infer` is installed, an engine is deployed for this GPU,
this TensorRT version and the run's model (the checkpoint hash `deploy` recorded), the model's thresholds, re-ranker
and partial-gene assets are unchanged since the deploy, `--device` is a CUDA GPU, and every option has an engine
equivalent. Otherwise the run is on Python and says why on its second line, for example
`C++ engine not used: not deployed for lean_cl1_edge on this GPU and TensorRT 10.16.1.11 (run 'gene-finder deploy'
once)`. The PyTorch-only options (`--precision`, `--batch-size`, `--no-tensor-cores`) and
`--reranker-model`, `--reranker all`, `--reranker-min-len` have none when set to other than their defaults. `--backend cpp`
exits with that reason instead of running Python.

`gene-finder` numbers GPUs (`--device cuda:N`, `CUDA_VISIBLE_DEVICES`) as `nvidia-smi` does, in PCI bus order, on
both backends: it sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` unless that variable is already set (PyTorch's own default is
fastest first).

The calls are the engine's; they differ from the Python backend's in about 0.1 % of genes
([FAQ](FAQ.md#do-python-and-c-give-the-same-output)).

## Build

Most users install the engine with pip instead ([Quick start](#quick-start)). A source build is for working on the
engine, or for a GPU or system the pip packages do not cover.

Requirements: CUDA toolkit 12.x or 13.x, TensorRT 10 (C++ headers and libraries; tested with 10.8 and 10.16), CMake >= 3.25, a C++17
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
run `gene-finder` with. The binary is `gene_finder_cpp/build/dgf_infer`; it is not put on `PATH`. `gene-finder` runs it
unless the environment also has `[cuda12]` or `[cuda13]`, whose `dgf_infer` goes first (`DGF_INFER` overrides both).
By hand:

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
| `DGF_MARCH_NATIVE` | ON | `-march=native`; turn off for portable binaries (the pip packages do) |
| `DGF_CUDA_ARCH` | `75;80;86;89;90` | target SM architectures (`native` builds faster locally) |
| `DGF_TRT_DLOPEN` | ON | load libnvinfer at run time with `dlopen`; OFF links it |
| `DGF_WITH_NVTX` | OFF | NVTX ranges for Nsight Systems / Compute |
| `DGF_WARNINGS` | ON | `-Wall -Wextra` on every first-party target (no `-Werror`) |
| `TENSORRT_ROOT` | - | a user-installed TensorRT tree (`-DTENSORRT_ROOT=...`; `build.sh` also reads it from the environment) |

### Build without root (HPC)

The pip packages need no root. For a source build, `setup_env.sh` (sourced by `build.sh`) has no machine-specific
paths: it resolves each dependency from a pre-set variable (`TENSORRT_ROOT`, `ARROW_PREFIX`, `GTEST_PREFIX`,
`CMAKE_CUDA_COMPILER`), common user-local locations, then the install prefixes in `DGF_SITE_PREFIXES` and the
environment modules in `DGF_ENV_MODULES` (space-separated `module load` names; both empty by default). Unpack the
TensorRT tarball (developer.nvidia.com/tensorrt) in your home directory and point `TENSORRT_ROOT` at it; configure
fetches nlohmann/json, and GTest when missing, so it needs network access:

```bash
export TENSORRT_ROOT=/path/to/TensorRT-10.x.x
export LD_LIBRARY_PATH="$TENSORRT_ROOT/lib:$LD_LIBRARY_PATH"
cd gene_finder_cpp && ./build.sh
```

Parquet output from `dgf_infer` itself is optional (`predict` writes Parquet without it) and needs Arrow under
`ARROW_PREFIX` and `-DDGF_WITH_PARQUET=ON` ([CMake options](#cmake-options)).

## Deploying a model on a GPU: `gene-finder deploy`

TensorRT engines are specific to a GPU model and TensorRT version, and the fastest encoder tile, fusion batch and
number of concurrent pipelines depend on the GPU. One command per (GPU, checkpoint), several minutes.

Deploy also needs a PyTorch that can use the GPU: it exports the engines from the model and checks them against it
on the card. That is what `pip install torch` gives on Linux, but a CPU-only build (`2.7.1+cpu`, common in a conda
environment) cannot deploy, and `deploy` says so before it builds. `predict` still runs on such a build, on the CPU.

`--genomes` is a directory of genome FASTAs used to time the candidate engines (without it: the genomes in
`$DGF_EVAL_DIR`, else a synthetic random-sequence set); the tuned settings fit your data best when these genomes look
like it.

Deploy builds candidate TensorRT engines, times them to pick the fastest encoder tile, fusion batch and number of
pipelines, checks that the winner reproduces the PyTorch model, and installs the engines with the model's
thresholds, re-ranker and partial-gene assets under `<engine root>/<gpu-key>/<stem>/` (`<gpu-key>` names the GPU,
its SM and the TensorRT version; the root is `$DGF_ENGINE_ROOT`, else `~/.local/share/deepgenefinder/engines`, in a
clone `outputs/rt_engines`). If a check fails, deploy exits with an error and an engine deployed before stays.

All flags and defaults: [CLI reference](CLI-Reference.md#deploy). Built candidates stay in `<out>/build/` until the
deploy finishes (or with `--keep-candidates`), so an interrupted deploy resumes (same checkpoint, precision, GPU and TensorRT version).

## `dgf_infer`

```text
dgf_infer [OPTIONS] <fasta_file> <sidecar> <output_file>
dgf_infer [OPTIONS] --manifest <jobs.tsv> <sidecar>
dgf_infer [OPTIONS] --serve <sidecar>
```

`gene-finder predict` runs this command for you, after checking that the engine was deployed from the run's model and
that its files are unchanged. Run it yourself from scripts or pipelines that manage the sidecar, or for `--serve`.
After `pip install --user`, `gene-finder` finds the engine but the `dgf_infer` command does not start (a limitation of
the wheel's launcher): install into a virtual environment or conda to run it directly.

`<sidecar>` is the deployed `<stem>.singlepass.json`.
Every option, with its default, is in the full `--help` text in the [CLI reference](CLI-Reference.md#c-cli).
The ones most runs need:

| option | default | description |
|---|---|---|
| `-f, --format FMT` | from the extension | `csv`, `tsv`, `gff3`, `bed`, `parquet` (needs `-DDGF_WITH_PARQUET=ON`), `faa`, `ffn`; a list such as `gff3,tsv,bed` writes the output in the first and the others next to it (`<output-without-extension>.<fmt>`) from one scoring pass |
| `--faa` / `--ffn` | off | also write `<output-without-extension>.faa` / `.ffn` ([ids](Output-Formats.md)) |
| `--partial-genes` / `--no-partial-genes` | on | also call genes cut by a contig edge ([partial genes](#partial-genes)) |
| `--no-gbm` | off | re-ranker off on every contig, base thresholds (= Python `--reranker off`) |
| `--genetic-code C` | `contig` | NCBI table: `contig` = one per file, and its own for a contig with strong evidence; `file` (or 0) = one per file; or 4, 11, 15, 25 |
| `--two-table-scoring` | off | score unclear contigs under tables 11 and 4, keep the better ([Genetic codes](Genetic-Codes.md#short-recoded-contigs---two-table-scoring)) |
| `--manifest FILE` / `--serve` | | many genomes per process: a `<fasta>\t<output>` list, or jobs read from stdin with the engines kept loaded |
| `--pipelines N\|auto` / `--devices LIST` | 1 / `-d` | GPU pipelines per device (`auto` = the sidecar's tuned value) / CUDA devices |
| `--stats` | off | a line per genome once its files are written, on stdout (also with `-q`): `STATS`, then tab-separated `fasta=`, `output=`, `contigs=`, `bp=` (bases after removing whitespace), `genetic_code=`, `genes=`, `partial_genes=`, `ms=` (from its scoring's start to its files closed); with `--genetic-code contig` also `contig_tables=` (contigs per table, `4:2,11:98`) |

```bash
E=$(python -c "from gene_finder.inference.deploy import deployed_sidecar; print(deployed_sidecar())")   # deploy's engine sidecar
dgf_infer genome.fasta "$E" genes.gff3                          # one genome
dgf_infer --faa --ffn genome.fasta "$E" genes.gff3             # + proteins and CDS
dgf_infer --genetic-code 4 mycoplasma.fna "$E" genes.gff3      # pin the table
dgf_infer --no-partial-genes contigs.fa "$E" genes.gff3         # complete genes only
mkdir -p out
printf 'a.fasta\tout/a.gff3\nb.fasta\tout/b.gff3\n' > jobs.tsv
dgf_infer --pipelines auto --manifest jobs.tsv "$E"             # many genomes, one engine load
```

### Exit status and errors

Usage errors and invalid values (an unknown option, a wrong number of positional arguments, a non-integer number, an
out-of-range value, a malformed sidecar) exit with status 1 before any GPU work, with the reason on stderr. Run-time
errors also exit 1; in `--serve` mode a failed job prints `ERROR` and the server keeps running.

### Input FASTA

Records are read as by the Python reader (`gene_finder.preprocess.fasta`): a record starts at a `>` at the start of
a line and its id is the first word of the header; gzip input is detected from the content (a build without zlib
says so). A file without records gives no genes and exit 0. Text before the first header is skipped (the Python
reader stops there with an error, and so does `predict` on either backend, which checks every input's first line).

### Genetic code

`--genetic-code contig` (the default, as in Python) classifies each input before ORF extraction with the same classifier
as `gene-finder identify-table`; C++ (GPU and CPU backends) and Python pick the same table. It costs 2-8 ms on a
genome and about 0.1 s on a 300 Mbp assembly; pin `--genetic-code 11` to skip it.
A contig with strong evidence gets its own table from the same scan, and the contigs of each table are scored as one
batch; `--genetic-code file` keeps the file's table for all. See
[Genetic codes](Genetic-Codes.md).

### ORF finder

ORFs are 90-100000 bp by default (`-m` / `-M`; a larger `-M` also works with partial genes). Ambiguous bases are
handled as in Python ([Quick start](Quick-Start.md#input-requirements)).

### Re-ranker

`<stem>.reranker.bin`, named in the sidecar, re-scores the per-stop survivors of contigs >= 100 kb; `--no-gbm` turns
it off. A missing file is reported on stderr and the run goes on without it.

### Partial genes

By default 5'-open, 3'-open and both-open genes at contig edges are called too (`--no-partial-genes`: not), with the
model's `<stem>.partial/` assets (from the sidecar; `--partial-assets DIR` overrides); from the same scores the calls
equal Python's. Output marks: [Output formats](Output-Formats.md#partial-genes); required settings and design:
[Metagenomes and partial genes](Partial-Genes.md#c-engine); cost: [Model card](Model-Card.md#speed).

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

- Check the power limit first: `nvidia-smi -q -d POWER`. Laptops often cap the GPU far below its maximum (80 W is
  common). Raising it needs the `performance` platform profile (Linux:
  `echo performance | sudo tee /sys/firmware/acpi/platform_profile`) and, on most laptops, NVIDIA Dynamic Boost (the
  `nvidia-powerd` service) running. Record the power state with any runtime you publish.
- Expect 1-4 pipelines from `deploy` (more for the small presets).
- 4-6 GB cards: peak VRAM is about 1.9 GB per pipeline on a 12 Mbp contig; `--pipelines auto` caps by free VRAM. If
  needed, shrink the map: `DGF_SP_MAP_BUDGET_MB=128`.
- T4 (sm75): fp16 only.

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
of Mbp (both peaks on one such assembly: [Quick start](Quick-Start.md#memory)).
