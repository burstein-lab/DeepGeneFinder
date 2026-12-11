# Installation

## Requirements

- Linux on x86-64. Other systems are untested; macOS and Windows have no CUDA, so at most the Python backend on a
  CPU could work there.
- Python 3.10 or newer.
- `git` and a C/C++ compiler (for example `sudo apt install git build-essential`). One dependency, `bioenc`, is
  installed from a pinned git commit and builds a small C++ extension during `pip install`.
- Optional: an NVIDIA GPU. The Python backend runs on a CPU ([speed](Model-Card.md#speed)) and is faster on a
  GPU. The C++ engine needs a GPU with CUDA 12 and TensorRT 10 ([C++ engine](Cpp-Engine.md#build)).

## Install the Python package

```bash
git clone https://github.com/burstein-lab/DeepGeneFinder
cd DeepGeneFinder
python -m venv .venv && . .venv/bin/activate          # recommended: keeps the pinned versions apart
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

The extra index provides CUDA 12.8 builds of PyTorch. On a machine without an NVIDIA GPU use
`--extra-index-url https://download.pytorch.org/whl/cpu` instead, in this command and in every command below.

### What to install

The base install above is all you need to annotate genomes from the command line. Add extras for the rest:

| to... | install |
|---|---|
| annotate genomes with `gene-finder predict` (CPU or GPU) | the base install |
| find ORFs on the GPU (faster; NumPy on the CPU is used otherwise) | `[gpu]` (CuPy) |
| build and deploy the C++ / TensorRT engine | `[trt]` with the same TensorRT version as the C++ build (e.g. `pip install tensorrt==10.8.0.43`), the TensorRT C++ SDK (the pip wheel has no headers; `gene_finder_cpp/setup_deps.sh --install-ubuntu` installs it), then the build step in [C++ engine -> Build](Cpp-Engine.md#build) |
| make `gene-finder interpret` figures | `[analysis]` (matplotlib) |
| save report figures as PNG files with `--export-graphs` (`predict`, `train-two-phase`) | `[export]` (kaleido) |
| contribute (linters, pre-commit) | `[dev]` ([CONTRIBUTING.md](../CONTRIBUTING.md)) |
| debug engine fidelity (rarely needed) | `[debug]` |

Extras combine, and keep the extra index in the command:

```bash
pip install -e ".[gpu]" --extra-index-url https://download.pytorch.org/whl/cu128
```

`requirements.txt` is a pinned lockfile of `pyproject.toml` for reproducible environments (Python 3.10 to 3.12: some
pinned versions have no wheels for newer Python).

## Getting the models

The default model comes with the repository: a clone has everything `predict` and `deploy` need. The six speed presets
are in `models.zip` in the Zenodo record [10.5281/zenodo.25100477](https://doi.org/10.5281/zenodo.25100477): download it
and run `unzip -n models.zip` in the clone's root (it adds the presets under `models/genemodel/`; `-n` keeps the files
the clone already has). The model weights are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([models/LICENSE.md](../models/LICENSE.md); the code is
GPL-3.0-or-later).

```text
models/
  MANIFEST.sha256                         sha256 of every model file, the downloaded ones included
  genemodel/
    lean_cl1_edge.pt                      the default model                (in the repository)
    lean_cl1_edge.thresholds.json         tuned thresholds                 (in the repository)
    lean_cl1_edge.reranker.bin / .pkl     the re-ranker                    (in the repository)
    lean_cl1_edge.partial/                partial-gene assets              (in the repository)
    lean_cl1_edge_fast_*.pt (+ the same companion files)   speed presets   (download)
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
gene-finder check-gpu      # GPU / CUDA / CuPy / TensorRT status (all optional)
```

## Next steps

Annotate your first genome: [Quick start](Quick-Start.md). It also lists what input the tool accepts.

## Docker

The image holds the Python package and the C++ / TensorRT engine for command-line runs (needs an NVIDIA GPU and
`nvidia-container-toolkit`). Mount the models directory from [Getting the models](#getting-the-models) read-only and
the inputs and outputs at another path (the container user cannot write in `/app`):

```bash
docker build -t deepgenefinder .
docker run --rm --gpus 1 -v "$PWD/models:/models:ro" -v "$PWD/genomes:/data" deepgenefinder \
  predict /data/genome.fasta --ckpt /models/genemodel/lean_cl1_edge.pt -o /data/predictions
docker run --rm deepgenefinder --help                                          # every gene-finder command
```

`predict` runs the Python backend. For the C++ engine, deploy it once for the container's GPU; it is kept in the
`dgf-engines` volume (`/engines`) and the last line printed is its engine sidecar. Then run `dgf_infer` on that
sidecar ([C++ engine](Cpp-Engine.md)):

```bash
docker run --rm --gpus 1 -v "$PWD/models:/models:ro" -v dgf-engines:/engines deepgenefinder deploy-engine
E=$(docker run --rm -v dgf-engines:/engines deepgenefinder bash -c 'ls /engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json')
docker run --rm --gpus 1 -v dgf-engines:/engines -v "$PWD/genomes:/data" deepgenefinder \
  dgf_infer /data/genome.fasta "$E" /data/genome.gff3
```

`deploy-engine` deploys `DGF_CKPT` (default `/models/genemodel/lean_cl1_edge.pt`) for GPU `DGF_DEVICE` (default 0),
unless the same engine is already there (`-e DGF_REDEPLOY=1` forces a new deploy); other arguments go to
`gene-finder deploy`. `docker run --rm -it ... deepgenefinder bash` opens a shell.

**File ownership.** The container runs as an unprivileged user with uid and gid 1000, so files it writes to `/data`
belong to uid 1000 and group 1000. If yours differ (`id -u`, `id -g`), build the image with them so it can write to
your directories: `docker build --build-arg DGF_UID=$(id -u) --build-arg DGF_GID=$(id -g) -t deepgenefinder .`

The image is built for GPUs of compute capability 7.0 to 9.0 (V100, T4, A100, A10/RTX 30, L4/RTX 40, H100). The build
compiles the C++ engine with one job per CPU thread; on a machine with little RAM add `--build-arg DGF_BUILD_JOBS=8`.

## Upgrade

```bash
git pull
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128    # with your extras, e.g. ".[gpu,trt]"
(cd models && sha256sum -c --ignore-missing MANIFEST.sha256)                     # the models may have changed
```

If you use the C++ engine, rebuild it and re-run `gene-finder deploy`: engines are built for one GPU and TensorRT
version and are not portable across upgrades ([compatibility](Compatibility.md)).

## Uninstall

```bash
pip uninstall gene-finder
```

Then delete the repository directory (deployed engines in `outputs/rt_engines/` go with it) and, if you ran the
opt-in network tests (`DGF_NETWORK=1`), `~/.cache/gene_finder_tests/`.

## Data directories (benchmarks and training only)

Benchmarks, tuning and training read genome directories under `<repo>/work/` by default; to change them, see the
environment variables in the [Configuration reference](Configuration-Reference.md#environment-variables). How to
download those genome sets: [Reproduce](Reproduce.md).
