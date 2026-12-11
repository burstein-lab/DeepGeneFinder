# Troubleshooting

Error message or symptom -> fix. Questions that are not errors are in the [FAQ](FAQ.md).

## Installation and models

**Model not found / `--ckpt` file does not exist.** The default model is in the repository; the six speed presets
are a separate download ([Getting the models](Installation.md#getting-the-models)). Keep each `.pt` with its
companion files of the same stem (`.thresholds.json`, `.reranker.*`, `.partial/`).

**`sha256sum -c` reports FAILED.** The file is incomplete or a different version; download it again.

**`bioenc` install fails.** It installs from a pinned git commit (the token mapping is shared with the C++ engine),
so `git` must be available. By hand: `git clone https://github.com/nuniz/BioEnc.git && git -C BioEnc checkout
7606c5b1337536f0d6131a0e996e2f55a68c5487 && pip install ./BioEnc`.

**CUDA not found.** Run `gene-finder check-gpu`, check that `nvidia-smi` works and that the PyTorch wheel matches
your CUDA version (`--extra-index-url https://download.pytorch.org/whl/cu128`). Without a GPU everything runs on
the CPU.

**CuPy not available.** Optional: `pip install -e ".[gpu]" --extra-index-url https://download.pytorch.org/whl/cu128`.
ORF detection falls back to the CPU automatically.

**macOS or Windows.** Untested. There is no CUDA there, so only the Python backend on a CPU can work; the C++
engine and the Docker image need Linux with an NVIDIA GPU.

## Running `predict`

**No predictions.** Check the FASTA format, the ORF length range (default 90-100000 bp, `--orf-min` / `--orf-max`)
and the thresholds (`--threshold 0.3 --no-gbm` shows lower-scoring calls; [FAQ](FAQ.md#why-is-my-gene-missing)).

**The first run is slow.** Model loading and, on a GPU, CUDA start-up take a few seconds per process. Annotate a
directory of genomes in one `predict` call (`predict genomes/ ...`) rather than one process per genome.

**Slow on a CPU.** The expected CPU times are on the [Model card](Model-Card.md#speed). For large inputs use a GPU
or the [C++ engine](Cpp-Engine.md).

**Host memory runs out on a large assembly.** Python `predict` keeps every candidate ORF of a FASTA in memory
([Python inference](Inference-Python.md#memory)). Use the C++ engine for inputs of that size, or split the
FASTA. See [C++ engine](Cpp-Engine.md).

**A known small protein is missing.** See the [FAQ](FAQ.md#does-it-find-small-proteins-sorfs).

**Genes of a Gracilibacteria / SR1 MAG are cut at TGA.** The detector picks table 11 for some of these MAGs. Pin
`--genetic-code 25` (or `4` for Mycoplasma / Spiroplasma) when you know the lineage; `gene-finder identify-table`
shows what `auto` would pick and why. See [Genetic codes](Genetic-Codes.md).

**A phage or other small genome gets table 4 or 25.** If you know it uses table 11, pin `--genetic-code 11` (and
please report the genome).

**`partial genes need the model's partial-gene assets`.** `--partial-genes` needs `<stem>.partial/` next to the
checkpoint (every shipped model has one) or `--partial-genes-bundle`. Build assets for your own checkpoint with
`gene-finder tune-partial`.

**`partial genes: incompatible inference configuration`.** The partial-gene assets need the default
post-processing (tuned length bins, best start per stop, overlap resolution with budget 60, no
`--top-k-per-stop-frame`). Drop the flags that change it.

**`predict -c inference_config.json` behaves differently.** Flags given on the command line override the JSON;
an explicit `--threshold` switches to one scalar threshold.

## C++ engine

**`gene-finder deploy` fails.** It needs the `trt` extra
(`pip install -e ".[trt]" --extra-index-url https://download.pytorch.org/whl/cu128`), a built C++ engine
(`cd gene_finder_cpp && ./build.sh`) and `<model>.thresholds.json` next to the checkpoint. See
[C++ engine](Cpp-Engine.md).

**Engine missing its sidecar or thresholds.** `dgf_infer` needs the `<stem>.singlepass.json` sidecar that `deploy`
writes. Rebuild with `gene-finder deploy --ckpt <model>.pt`, also after changing the GPU model or TensorRT version.

**Engine scores differ from Python, or the export fails its fidelity check.** Every export compares the engine with
the PyTorch model; a failing check exits non-zero. Rebuild with the current `gene-finder deploy`.

**Throughput lower than expected.** Use the engines `deploy` tuned, with `--pipelines auto`, and one
`dgf_infer --manifest` (or `--serve`) process for many genomes, since each process pays the start-up. On a laptop,
check the GPU power limit first: [Running fast on any GPU](Cpp-Engine.md#running-fast-on-any-gpu).

**`import dgf_cpp` fails.** Add `gene_finder_cpp/build` to `PYTHONPATH` and build with the same Python you import
from (`build.sh` uses `$PYTHON`, else the active virtualenv). A build without TensorRT still imports, with
`dgf_cpp.has_tensorrt == False`.

**TensorRT not found at build time.** Pass `-DTENSORRT_ROOT=<install dir>` (or add it to `CMAKE_PREFIX_PATH`), add
its `lib/` to `LD_LIBRARY_PATH` and rebuild. CMake 3.25 or newer is required.

**No Parquet output from `dgf_infer`.** Build with Arrow: `-DDGF_WITH_PARQUET=ON` and `Arrow_DIR` / `Parquet_DIR`.

**Batch size or VRAM errors.** Single-pass engines use the batch and pipeline count `deploy` tuned; `--pipelines
auto` also checks free VRAM. Close other GPU jobs or pass a smaller `--pipelines N`.

## Docker

**GPU not available in the container.** Install `nvidia-container-toolkit` and run with `--gpus 1`.

**The container cannot find the model.** Mount the models directory (`-v "$PWD/models:/models:ro"`) and pass
`--ckpt /models/genemodel/<model>.pt` to `predict`. `deploy-engine` reads `/models/genemodel/lean_cl1_edge.pt`
(`DGF_CKPT` for another model) and keeps the engine only with a volume at `/engines` (`-v dgf-engines:/engines`).
