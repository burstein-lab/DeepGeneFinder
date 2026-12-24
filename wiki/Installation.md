# Installation

## Requirements

- Linux on x86-64. Other systems are untested; macOS and Windows have no CUDA, so at most the Python backend on a
  CPU could work there.
- Python 3.10 to 3.14; 3.10 to 3.13 with the C++ engine (TensorRT's Python package stops at 3.13).
- Nothing to compile: the one dependency with C++ code, `bioenc`, has prebuilt wheels for Linux (x86-64, arm64) and
  macOS (Apple silicon). Elsewhere `pip` builds it from source, which needs a C++ compiler.
- Optional: an NVIDIA GPU. The Python backend runs on a CPU ([speed](Model-Card.md#speed)) and is faster on a GPU.
  The C++ engine needs a GPU of the Turing generation or newer (compute capability 7.5 to 12.0: T4, RTX 20 to 50,
  A100, A10, L4, L40, H100, B200), the NVIDIA driver and Linux with glibc 2.28 or newer; CUDA and TensorRT come
  from pip. TensorRT dropped Volta (V100) in 10.5: on a V100 only the Python backend runs, on PyTorch's CUDA 12.6
  build (below).

## Install

From PyPI (the package is `deepgenefinder`; the command is `gene-finder`, also available as `deepgenefinder`). Pick
the line for your machine:

```bash
python -m venv .venv && . .venv/bin/activate          # recommended: keeps the pinned versions apart
pip install "deepgenefinder[cuda13]"                  # NVIDIA GPU, driver 580 or newer
# driver 525 or newer: PyTorch's CUDA 12.6 build first, then the package
pip install torch --index-url https://download.pytorch.org/whl/cu126 && pip install "deepgenefinder[cuda12]"
pip install deepgenefinder --extra-index-url https://download.pytorch.org/whl/cpu   # no NVIDIA GPU
```

`[cuda13]` and `[cuda12]` add the C++ engine and TensorRT, built for that CUDA version; the driver
version (`nvidia-smi`: "Driver Version") decides which one. The PyTorch on PyPI is built for CUDA 13, so `[cuda12]` needs
PyTorch's CUDA 12.6 build, installed first: pip keeps it (with `--extra-index-url` instead it would take PyPI's newer
PyTorch, for CUDA 13). That build has no Blackwell code: on an RTX 50 or B200 use `[cuda13]`. Without a GPU, the CPU
index avoids downloading PyTorch's CUDA libraries.

With the engine, deploy it once per GPU, TensorRT version and model: `deploy` builds the TensorRT engines for this GPU,
tunes them and checks them against PyTorch (several minutes per model, about 7 on an RTX 4080 Laptop GPU), into
`~/.local/share/deepgenefinder/engines` (`DGF_ENGINE_ROOT` to change it). Machines with the same GPU model and TensorRT
version can share one deploy: point `DGF_ENGINE_ROOT` at a shared folder. `predict` then runs on the engine by itself
([C++ engine](Cpp-Engine.md#from-gene-finder-predict)); until it is deployed, `predict` runs on PyTorch and prints
the deploy command:

```bash
gene-finder deploy                  # the default model; deploy --model c032 for a speed preset
gene-finder predict genome.fasta -o results/      # Backend: C++ engine (TensorRT 10.16.1.11, model lean_cl1_edge) on <GPU>
```

From a clone, to work on the code, build the C++ engine from source or reproduce the paper:

```bash
git clone https://github.com/burstein-lab/DeepGeneFinder
cd DeepGeneFinder
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

PyTorch comes from PyPI, built for CUDA 13 (driver 580 or newer). For driver 525 or newer install PyTorch's CUDA 12.6
build first (`pip install torch --index-url https://download.pytorch.org/whl/cu126`); on a machine without an NVIDIA
GPU add `--extra-index-url https://download.pytorch.org/whl/cpu`, in this command and in the ones below.

### What to install

The installs above are all you need to annotate genomes from the command line. Add extras for the rest:

| to... | install |
|---|---|
| annotate genomes with `gene-finder predict` (CPU or GPU) | the base install |
| run the C++ / TensorRT engine (`predict` on it, `deploy`) | `[cuda13]` (driver 580+) or `[cuda12]` (driver 525+) |
| find ORFs on the GPU (faster; NumPy on the CPU is used otherwise) | `[gpu]` (CuPy) |
| write Parquet (`--out-format parquet`, or `all`; every other format needs nothing extra) | `[parquet]` (pyarrow) |
| build the C++ engine from source (a clone) | `[trt]` with the same TensorRT version as the C++ build (e.g. `pip install tensorrt==10.8.0.43`), the TensorRT C++ SDK (the pip wheel has no headers; `gene_finder_cpp/setup_deps.sh --install-ubuntu` installs it), then the build step in [C++ engine -> Build](Cpp-Engine.md#build) |
| make `gene-finder interpret` figures | `[analysis]` (matplotlib) |
| save report figures as PNG files with `--export-graphs` (`predict`, `train-two-phase`) | `[export]` (kaleido) |
| lint and test the code (linters, pre-commit) | `[dev]` ([Code and tests](Code-and-Tests.md#set-up)) |
| debug engine fidelity (rarely needed) | `[debug]` |

Extras combine:

```bash
pip install "deepgenefinder[cuda13,parquet]"            # from a clone: pip install -e ".[cuda13,parquet]"
```

`requirements.txt` is a pinned lockfile of `pyproject.toml` for reproducible environments (Python 3.10 to 3.12: some
pinned versions have no wheels for newer Python).

## Getting the models

All seven models come with the PyPI package: `gene-finder predict` uses the default when neither `--model` nor
`--ckpt` is given, and `--model <name>` picks a speed preset (`predict --model c032`, `deploy --model c032`; names in
the [model card](Model-Card.md#choosing-a-model)). A clone of the repository has the default model; the first
`--model <preset>` fetches the six speed presets from `models.zip` of the Zenodo record
[10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477) (14 MB, once), checks them against
`models/MANIFEST.sha256` and puts them in `models/genemodel/`; a preset is fetched again when its checkpoint changes
(a new release), and files you tuned next to the current checkpoint are kept. When that fetch fails (no network on
that machine), download `models.zip` elsewhere and unpack it at the root of the clone:

```bash
curl -fL -o models.zip "https://zenodo.org/records/25100477/files/models.zip?download=1"
unzip -n models.zip -x '*.pkl' && (cd models && sha256sum -c MANIFEST.sha256)
```

The model weights are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([models/LICENSE.md](../models/LICENSE.md); the code is
GPL-3.0-or-later).

```text
models/
  MANIFEST.sha256                         sha256 of every model file
  genemodel/
    lean_cl1_edge.pt                      the default model                (in the repository)
    lean_cl1_edge.thresholds.json         tuned thresholds                 (in the repository)
    lean_cl1_edge.reranker.bin            the re-ranker                    (in the repository)
    lean_cl1_edge.partial/                partial-gene assets              (in the repository)
    lean_cl1_edge_fast_*.pt (+ the same companion files)   speed presets   (Zenodo, fetched on first use)
```

Check the files you have:

```bash
(cd models && sha256sum -c --ignore-missing MANIFEST.sha256)   # every line should end in OK
```

A model is the `.pt` file plus its companions with the same stem; keep them together. Copying a model elsewhere
means copying all of them (`predict --ckpt path/to/x.pt` looks for `path/to/x.thresholds.json` and so on). Which
model to use: [model card](Model-Card.md#choosing-a-model).

## Check the install

```bash
gene-finder --version
gene-finder check-gpu      # the Python backend's GPU: PyTorch, CuPy (the [gpu] extra); exits 1 unless both work
```

## Next steps

Annotate your first genome: [Quick start](Quick-Start.md). It also lists what input the tool accepts.

## Docker

The image `ghcr.io/burstein-lab/deepgenefinder` is `pip install "deepgenefinder[cuda12]"` (or `[cuda13]`) on a
Python base: the package, its seven models and the C++ engine. It runs on an NVIDIA GPU (with the
`nvidia-container-toolkit`) and on the CPU. Pick the tag for your NVIDIA driver and GPU:

| tag | NVIDIA driver | GPUs |
|---|---|---|
| `:0.2.4` (also `:latest`) | 525 or newer | Turing to Hopper (T4, RTX 20 to 40, A100, L4, L40, H100); on a V100 `predict` runs on PyTorch |
| `:0.2.4-cuda13` (also `:latest-cuda13`) | 580 or newer | Turing to Blackwell (also RTX 50, B200) |

The first one's PyTorch (CUDA 12.6) has no Blackwell code, and `deploy-engine` needs it. Both use the same TensorRT, so
they can share the `dgf-engines` volume. Mount the inputs and outputs at a path of their own:

```bash
I=ghcr.io/burstein-lab/deepgenefinder:0.2.4
docker run --rm --gpus 1 -v dgf-engines:/engines $I deploy-engine          # once per GPU: the engine, into a volume
docker run --rm --gpus 1 -v dgf-engines:/engines -v "$PWD/genomes:/data" $I \
  predict /data/genome.fasta -o /data/predictions                         # on the engine deployed above
docker run --rm $I --help                                                 # every gene-finder command
```

`deploy-engine` deploys the model `DGF_MODEL` (a shipped model, default `lean_cl1_edge`; e.g. `-e DGF_MODEL=c032`,
then `predict --model c032`) or `DGF_CKPT` (your checkpoint, mounted: `-v "$PWD/my_models:/models:ro" -e
DGF_CKPT=/models/x.pt`, then `predict --ckpt /models/x.pt`) for GPU `DGF_DEVICE` (default: the first GPU
`CUDA_VISIBLE_DEVICES` lists, else 0) in precision `DGF_PRECISION` (default `fp16`), into `/engines`
(`DGF_ENGINE_ROOT`), unless the same engine (same checkpoint, precision and arguments) is already there
(`-e DGF_REDEPLOY=1` deploys again); other arguments go to `gene-finder deploy`, and the last line it prints is the
engine sidecar. `predict` uses the engines in the volume; without them it runs on PyTorch.
`docker run --rm -it ... $I bash` opens a shell.

**File ownership.** The container runs as an unprivileged user with uid and gid 1000, so files it writes to `/data`
belong to uid 1000 and group 1000. If yours differ (`id -u`, `id -g`), build the image with them so it can write to
your directories. The image installs the release's wheels from `dist/`; in a clone of the repository at tag
`v0.2.4`:

```bash
pip download --no-deps --python-version 3.12 --platform manylinux_2_28_x86_64 -d dist \
    "deepgenefinder==0.2.4" "deepgenefinder-cpp-cu12==0.2.4"
docker build --build-arg DGF_UID=$(id -u) --build-arg DGF_GID=$(id -g) -t deepgenefinder .
```

For the `-cuda13` image, download `deepgenefinder-cpp-cu13` instead and add `--build-arg CUDA=13`.

## Upgrade

```bash
pip install -U "deepgenefinder[cuda13]"         # the extras you installed with; pip keeps your PyTorch
gene-finder deploy                               # when TensorRT changed: predict says "not deployed for ... TensorRT"
```

From a clone:

```bash
git pull
pip install -e .                       # with your extras, e.g. ".[gpu,trt]"; pip keeps your PyTorch
```

A clone installed before 0.2.4 has the distribution under its old name: `pip uninstall gene-finder` first.

A speed preset that changed with the update is fetched again the first time `--model` uses it.

If you build the C++ engine from source, rebuild it and re-run `gene-finder deploy`: engines are built for one GPU and
TensorRT version and are not portable across upgrades ([compatibility](#versioning-and-compatibility)).

## Versioning and compatibility

What a DeepGeneFinder release promises to keep stable, what it may change, and how changes are announced. Release
notes are in [CHANGELOG.md](../CHANGELOG.md).

### Version numbers

Releases follow [semantic versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`). While the major version is 0,
the rules below apply with the minor number in the role of the major one, from 0.2.4 (the first release on PyPI)
on:

| release | may change | must not change |
|---|---|---|
| patch (`0.2.x`) | bug fixes; speed; documentation | default calls on inputs that worked (except where the old output was wrong, e.g. a crash, a lost candidate or a duplicate id); flags; file formats |
| minor (`0.x.0`) | default model, thresholds and therefore calls; new flags, commands, output columns and attributes; deprecations | removing a flag, a column or a JSON key without deprecating it for at least one minor release first |
| major | anything, with a migration note | - |

Every change to the calls of a default command is listed under **Behavior changes** in the CHANGELOG entry of
that release, with the reason and, when possible, how to get the old behavior back.

### What is stable

| interface | stability promise |
|---|---|
| CLI commands and flags (`gene-finder <cmd>`, `dgf_infer`) | Flags keep their meaning. A renamed flag keeps its old spelling as an alias for at least one minor release, with a warning. Default values may change in a minor release (a Behavior change). |
| Output files (GFF3, BED, CSV / TSV / Parquet, FAA / FFN, `report.html` aside) | Column names, their order, and GFF3 attributes are stable; new columns or attributes may be appended in a minor release. Row order is not part of the contract ([Output formats](Output-Formats.md#gene-table-parquet-csv-tsv)). Coordinates in files are 1-based closed by default (`--coords`). See [Output formats](Output-Formats.md). |
| FAA / FFN record ids | `{contig}_{rank}`, `{contig}#{k}_{rank}` for a repeated contig name, `{stem}\|{contig}_{rank}` when `predict` pools several input FASTAs; the `gene_id=` field joins them to the GFF3 `ID`. Both backends write the same record ids; the run-wide `gene_N` (GFF3 `ID`, `gene_id=`) follows the row order. |
| Engine sidecar (`<stem>.singlepass.json`) | Written by `gene-finder deploy` next to the engines. A malformed or incomplete sidecar is an error naming the field. |

### What is not portable

- **TensorRT engines are built per GPU model and TensorRT version.** `gene-finder deploy` writes them under
  `<engine root>/<gpu-key>/<stem>/` ([engine root](Reproduce.md#data-directories)), where
  `<gpu-key>` names the GPU, its compute capability and the TensorRT version. Rebuild them with `deploy` after
  changing GPU, the TensorRT version or the checkpoint; never copy engines between machines with different GPUs. The
  checkpoint, thresholds, re-ranker and partial-gene assets are portable.

## Uninstall

```bash
pip uninstall deepgenefinder deepgenefinder-cpp-cu13 deepgenefinder-cpp-cu12   # (those installed)
rm -rf ~/.local/share/deepgenefinder                                            # deployed engines
```

From a clone, also delete the repository directory (engines deployed there are in `outputs/rt_engines/`) and, if you
ran the opt-in network tests (`DGF_NETWORK=1`), `~/.cache/gene_finder_tests/`.

## Data directories (benchmarks and training only)

Benchmarks, tuning and training read genome directories under `<repo>/work/` by default; to change them, see the
environment variables in [Reproduce](Reproduce.md#data-directories). How to
download those genome sets: [Reproduce](Reproduce.md).
