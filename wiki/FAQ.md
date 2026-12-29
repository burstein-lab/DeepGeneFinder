# FAQ and troubleshooting

Questions first, then [error messages and fixes](#troubleshooting).

## Do I need a GPU?

No. The Python backend (`gene-finder predict`) runs on a CPU ([speed](Model-Card.md#speed)). A GPU makes the
Python backend faster, and the C++ engine (the fastest option) needs an NVIDIA GPU of the Turing generation or
newer (`pip install "deepgenefinder[cuda13]"` or `[cuda12]`; [Installation](Installation.md#install)).
Both backends make practically the same calls ([below](#do-python-and-c-give-the-same-output)).

## How fast is it?

See [Model card -> Speed](Model-Card.md#speed): seconds per genome on a CPU, a fraction of a second with the C++
engine. For many genomes give `predict` the directory (`gene-finder predict genomes/`): the model or engine loads
once.

## How does it compare with other gene callers?

The paper compares DGF with seven other gene callers on bacterial genomes, *E. coli* references and CAMI II
metagenome assemblies; its F1-against-throughput plot on CAMI II is the [README](../README.md) figure. DGF's own
numbers and the protocols: [Model card](Model-Card.md#evaluation).

## Is there a metagenome mode?

No. Use the defaults, also for assemblies, MAGs and short contigs; `--reranker off` is not a metagenome mode ([Partial
genes](Partial-Genes.md) explains why).

## Does it work on archaea, eukaryotes, phages or plasmids?

Archaea run but were not trained on (the paper measures a mean exact-match F1 of 0.834 on 175 archaeal genomes,
one per genus); eukaryotes are not supported (no
intron model); phages and plasmids run like any contig (phages usually get table 11), without separate accuracy figures.
See [Model card -> Out of scope](Model-Card.md#out-of-scope).

## Which genetic codes are supported?

NCBI tables 11, 4 (Mycoplasma, Spiroplasma), 25 (SR1, Gracilibacteria) and 15 (some phages), detected automatically. Pin
`--genetic-code 25` for Gracilibacteria / SR1 MAGs, which the detector sometimes misses. See
[Genetic codes](Genetic-Codes.md).

## Does it find small proteins (sORFs)?

ORFs from 90 bp (29 amino acids plus the stop codon) are considered. The re-ranker, which runs on contigs of 100 kb
or more, can remove a real small protein with unusual codon usage. For small-protein discovery run with the
re-ranker off (`predict --reranker off`, `dgf_infer --no-gbm`), lower `--orf-min` if needed, and validate the extra calls
(homology, Ribo-seq, mass spectrometry).

## Why is my gene missing?

Common reasons, roughly in order:

1. The genome uses a different genetic code and the gene is cut at TGA: check with `gene-finder identify-table`.
2. The gene is cut by a contig end and partial genes are off: by `--no-partial-genes`, or by a setting they do not
   support (`predict` warns then).
3. It overlaps a higher-weighted call (score x length) by more than 60 bp and lost the overlap resolution
   (`--overlap-budget`).
4. It scored below the threshold of its length bin: the call set is tuned for F1 against RefSeq, not for recall.
   `--threshold 0.3 --reranker off` shows lower-scoring calls; keep `--reranker off`, since on contigs of 100 kb or more the
   tuned re-ranker bins are already below 0.3.
5. It is shorter than 90 bp (`--orf-min`) or uses a start codon other than ATG / GTG / TTG.

## What does the `score` column mean?

A probability-like value from the network, the re-ranker or the partial-gene classifier, depending on the call.
Scores from different sources are not on one scale. See [Output formats -> Score](Output-Formats.md#score).

## Do Python and C++ give the same output?

The same calls, up to about 0.1 % of calls whose score sits on a threshold: the backends share the token encoding, the
model weights, every post-processing rule and the writers, but their scores differ in the last bits (PyTorch vs
TensorRT fp16). `gene-finder deploy` checks every engine against the PyTorch model, and the regression suite's
`parity` check compares the calls. `predict` runs on the engine once it is deployed (`--backend python` keeps it on
PyTorch). With partial genes on (the default) both backends write rows in the same order, so the same calls give
byte-identical files; without it the row order and the run-wide `gene_N` ids differ, while the `{contig}_{N}` record
ids match ([Output formats](Output-Formats.md#gene-table-parquet-csv-tsv)).

## Are the outputs 0-based or 1-based?

Files written by the CLIs (GFF3, TSV, CSV, Parquet, FASTA headers) are 1-based; BED and the Python library writers
are 0-based. See [Output formats -> Coordinates](Output-Formats.md#coordinates).

## Where do I get the models?

[Installation -> Getting the models](Installation.md#getting-the-models).

## Is it safe to load a model from someone else?

Load only files you trust. In detail:

- **Checkpoints (`.pt`)** are read with `torch.load(weights_only=True)`, which refuses arbitrary pickled objects.
  Check the shipped models against `models/MANIFEST.sha256` ([Getting the models](Installation.md#getting-the-models)).
- **`benchmark-altcode --rows-cache` files and the `tune-partial` raw caches are full Python pickles:** loading one
  can run arbitrary code. Use only files you wrote yourself.
- The C++ engine reads TensorRT engines, JSON files and the flat-tree re-ranker, not pickles, but a TensorRT engine
  is executable GPU code: use engines you built with `gene-finder deploy`.
- Input FASTA files are parsed as data and never evaluated; very large inputs cost memory.

To report a security problem: [below](#reporting-a-bug-or-a-security-problem).

## Troubleshooting

Error message or symptom -> fix.

### Installation and models

**Model not found / `--ckpt` file does not exist.** The PyPI package has all seven models: use `--model <name>` for
them. A clone has the default model and fetches the speed presets from Zenodo on first use; without network access, get
them by hand ([Getting the models](Installation.md#getting-the-models)). Keep each `.pt` with its companion files of the
same stem (`.thresholds.json`, `.reranker.*`, `.partial/`).

**`sha256sum -c` reports FAILED.** The file is incomplete or a different version; download it again.

**`bioenc` install fails.** `bioenc==0.3.2` (pinned: the token mapping is shared with the C++ engine) has prebuilt
wheels for Linux and macOS (Apple silicon). On other systems, or another Python version, `pip` builds it from source and
needs a C++ compiler (for example `sudo apt install build-essential`).

**CUDA not found.** Run `gene-finder check-gpu` and check that `nvidia-smi` works. PyPI's PyTorch needs driver 580 or
newer; with an older driver (525 or newer) install PyTorch's CUDA 12 build first
([Installation](Installation.md#install)). Without a GPU everything runs on the CPU.

**CuPy not available.** Optional: `pip install "deepgenefinder[gpu]"`. ORF detection falls back to the CPU
automatically.

**macOS or Windows.** Untested. There is no CUDA there, so only the Python backend on a CPU can work; the C++
engine needs Linux with an NVIDIA GPU, and the Docker image Linux containers.

### Running `predict`

**No predictions.** Check the FASTA format, the ORF length range (default 90-100000 bp, `--orf-min` / `--orf-max`)
and the thresholds (`--threshold 0.3 --reranker off` shows lower-scoring calls; [above](#why-is-my-gene-missing)).

**The first run is slow.** Model loading and, on a GPU, CUDA start-up take a few seconds per process. Annotate a
directory of genomes in one `predict` call (`predict genomes/ ...`) rather than one process per genome.

**Slow on a CPU.** The expected CPU times are on the [Model card](Model-Card.md#speed). For large inputs use a GPU
or the [C++ engine](Cpp-Engine.md).

**Host memory runs out on a large assembly.** Python `predict` keeps every candidate ORF of a FASTA in memory
([Quick start](Quick-Start.md#memory)). Use the C++ engine for inputs of that size, or split the
FASTA. See [C++ engine](Cpp-Engine.md).

**Genes of a Gracilibacteria / SR1 MAG are cut at TGA.** The detector picks table 11 for some of these MAGs. Pin
`--genetic-code 25` (or `4` for Mycoplasma / Spiroplasma) when you know the lineage; `gene-finder identify-table`
shows which table the detection picks for the file and why. See [Genetic codes](Genetic-Codes.md).

**A phage or other small genome gets table 4, 15 or 25.** If you know it uses table 11, pin `--genetic-code 11` (and
please report the genome).

**`Partial genes are off, complete genes only`** (a warning). The model has no partial-gene assets, or a setting of the
run is one they do not support; the warning names it. The run goes on without genes cut by a contig end. With
`--partial-genes` given it is one of the next two errors instead; `--no-partial-genes` runs without the warning.

**`partial genes need the model's partial-gene assets`.** `--partial-genes` needs `<stem>.partial/` next to the
checkpoint (every shipped model has one) or `--partial-genes-bundle`. Build assets for your own checkpoint with
`gene-finder tune-partial`.

**`partial genes: incompatible inference configuration`** (on the C++ engine, an error that starts with
`--partial-genes`). The partial-gene assets need the default post-processing and ORF window (tuned length bins,
best start per stop, overlap resolution with budget 60, `--orf-min 90`, `--orf-max` of 100000 or more, and
`top_k_per_stop_frame` 0). Drop the options and config keys that change them ([the full
list](Partial-Genes.md#options)).

**`C++ engine not used: ...`.** On a GPU, `predict` names why it runs on Python:
- `not installed`: install the engine package for your driver, `pip install "deepgenefinder[cuda13]"` (NVIDIA driver
  580 or newer) or `[cuda12]`.
- `not deployed for <model> on this GPU and TensorRT <version>`: run the `gene-finder deploy` command it shows, once
  per GPU, TensorRT version and model (a TensorRT upgrade needs a new deploy).
- `the deployed <model> engine was built from another checkpoint or its deploy did not finish`: the checkpoint
  changed since the deploy, or a deploy stopped before its checks passed; deploy again.
- `the <model> length thresholds` (or `re-ranker`, `partial-gene assets`) `changed since its engine was deployed`:
  `tune-reranker`, `tune-partial` or an update rewrote them; deploy again.
- `the deployed <model> engine has no partial-gene assets` (with `--partial-genes`): they failed deploy's check, or
  `tune-partial` ran after the deploy; deploy again.
- `<option> is not supported by the C++ engine`: the option exists on Python only; drop it to use the engine.

`--backend python` hides the line; `--backend cpp` turns it into an error. See
[From `gene-finder predict`](Cpp-Engine.md#from-gene-finder-predict).

**`predict -c inference_config.json` behaves differently.** Flags given on the command line override the JSON;
an explicit `--threshold` switches to one scalar threshold.

### C++ engine

**`gene-finder deploy` fails.** It needs the engine, `pip install "deepgenefinder[cuda13]"` or `[cuda12]` (from a
clone: the `trt` extra and a source build, `cd gene_finder_cpp && ./build.sh`), and `<model>.thresholds.json` next to
the checkpoint (the shipped models have it). See [C++ engine](Cpp-Engine.md).

**`dgf_infer` or `deploy`: cannot load libnvinfer.so.10, or a TensorRT version mismatch.** The pip engine loads the
TensorRT of its own environment (`tensorrt-cu13-libs` / `-cu12-libs`), so install and run it in the same environment;
`DGF_TRT_LIB_DIR=<dir with libnvinfer.so.10>` points it at another one. Engines are built by one TensorRT version:
after a TensorRT upgrade, run `gene-finder deploy` again.

**`no kernel image is available` or a CUDA error from PyTorch.** The GPU is outside the PyTorch build. PyTorch's CUDA
12.6 build (installed for drivers older than 580, and in the default Docker image) has no Blackwell (RTX 50, B200)
code, and `deploy` runs PyTorch on the GPU: use PyPI's PyTorch with `[cuda13]` (driver 580 or newer) or the
`-cuda13` image. PyPI's PyTorch (CUDA 13) starts at Turing: on a V100,
install the CUDA 12.6 build ([Installation](Installation.md#install)).

**Engine missing its sidecar or thresholds.** `dgf_infer` needs the `<stem>.singlepass.json` sidecar that `deploy`
writes. Run `gene-finder deploy` again (`--model` or `--ckpt` for another model), also after changing the GPU model
or TensorRT version.

**Engine scores differ from Python, or the export fails its fidelity check.** Every export compares the engine with
the PyTorch model; a failing check exits non-zero. Rebuild with the current `gene-finder deploy`.

**Throughput lower than expected.** Run `predict` once on the directory, not once per genome: each run pays the
start-up, and one run loads the engine once, with the pipelines `deploy` tuned. On a laptop, check the GPU power limit
first: [Running fast on any GPU](Cpp-Engine.md#running-fast-on-any-gpu).

**`import dgf_cpp` fails.** Add `gene_finder_cpp/build` to `PYTHONPATH` and build with the same Python you import
from (`build.sh` uses `$PYTHON`, else the active virtualenv). A build without TensorRT still imports, with
`dgf_cpp.has_tensorrt == False`.

**TensorRT not found at build time.** Pass `-DTENSORRT_ROOT=<install dir>` (or add it to `CMAKE_PREFIX_PATH`), add
its `lib/` to `LD_LIBRARY_PATH` and rebuild. CMake 3.25 or newer is required.

**No Parquet output from `dgf_infer`.** The pip engine has no Parquet writer: use
`gene-finder predict --out-format parquet`, or build the engine with Arrow (`-DDGF_WITH_PARQUET=ON`).

**Batch size or VRAM errors.** Single-pass engines use the batch and pipeline count `deploy` tuned; `--pipelines
auto` also checks free VRAM. Close other GPU jobs or pass a smaller `--pipelines N`.

### Docker

**GPU not available in the container.** Install `nvidia-container-toolkit` and run with `--gpus 1`.

**`predict` in the container does not use the engine.** `deploy-engine` keeps the engine only in a volume at
`/engines`: give `predict` the same volume (`-v dgf-engines:/engines`), and deploy the model `predict` runs
(`-e DGF_MODEL=c032` with `predict --model c032`; your own checkpoint: mount it and set `DGF_CKPT`). Its second line
says why it runs on PyTorch ([above](#running-predict)).

## How do I cite it?

See [Citing](../README.md#citing) and [`CITATION.cff`](../CITATION.cff).

## Reporting a bug or a security problem

Open an issue on GitHub with the command, the version (`gene-finder --version`), the model file, and a small input that
shows the problem.

Report security problems privately, not in an issue: on the repository's **Security** tab choose **Report a
vulnerability** (only the maintainers see the report). Include the version (`gene-finder --version`,
`dgf_infer --version`), how to reproduce the problem and its impact. A confirmed problem is fixed in the next release;
older releases are not patched. Which model and cache files are safe to load:
[above](#is-it-safe-to-load-a-model-from-someone-else).
