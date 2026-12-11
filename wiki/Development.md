# Development guide

How the code is organized and how to change it. The contribution workflow (install, lint, tests, what a pull
request needs) is in [CONTRIBUTING.md](../CONTRIBUTING.md); the tests in [Testing](Testing.md).

## Setup

```bash
git clone https://github.com/burstein-lab/DeepGeneFinder && cd DeepGeneFinder
pip install -e ".[dev,gpu]" --extra-index-url https://download.pytorch.org/whl/cu128
pre-commit install
```

On a machine without an NVIDIA GPU, use `--extra-index-url https://download.pytorch.org/whl/cpu` instead and leave
out the `gpu` extra (`pip install -e ".[dev]"`).

## Project structure

```text
gene_finder/
  __main__.py           # Unified CLI dispatcher (COMMANDS dict)
  _lazy_imports.py      # make_lazy_getattr (heavy deps load on first submodule access)
  model.py              # GeneModel (the one model, @register_model): the single-pass upstream tower
                        # (LocalNonCodingEncoder / required_halo) + the start tower (CodingRegionEncoder)
  codon_table/          # Genetic-code classifier (classifier: tree + TGA read-through), cli (CLI identify-table)
  preprocess/           # Shared primitives: orf_api (the ORF-finder entry point; GPU find_orf / CPU
                        # find_orf_cpu, both on find_orf_base), orf_types, sequence_encoder, codon_features,
                        # coding_potential, candidate_windows, fasta (FASTA reader, revcomp, FASTA extension sets)
  training/             # common (ModelEMA, set_seed)
    losses/             # focal_loss (FocalLoss), listwise (stop-group)
    reporting/          # metrics, html_report (+ _chart_builders): the train-two-phase HTML report
    recipes/            # Production recipe: two_phase.py (CLI train-two-phase)
    augment/            # Train-mode augmentations: edge_truncation (train-two-phase --edge-p)
  inference/            # Prediction pipeline (the one scoring engine)
                        # inference_config (InferenceConfig dataclass), run (CLI predict), pipeline
                        # (+ score_candidates core), checkpoint_loader (the one checkpoint -> model loader),
                        # single_pass, _orf_helpers, fasta_io, reranker (CLI tune-reranker),
                        # protein (.faa/.ffn), output_writers, prediction_output, parquet_schema, summary
                        # (for report), report, deploy (CLI deploy), cpp_manifest (dgf_infer
                        # --manifest runner), thresholds_sidecar (<ckpt>.thresholds.json: LEN_EDGES, the
                        # one reader / writer)
    export/             # export_tensorrt (ONNX + TensorRT exporter, `gene-finder export-tensorrt`), fuse_bn (BN fusion), export_single_pass +
                        # cpp_fidelity (C++-vs-PyTorch check)
    post_processing/    # wis, length_threshold, partial_genes/ (5'-/3'-/both-open calls, --partial-genes:
                        # assets, candidates, core, predict; tune.py = CLI tune-partial)
  evaluation/           # Model eval (consumes inference): protocol (the shared benchmark protocol:
                        # genome listing, per-contig ground truth, score_contig, iter_annotated_genomes /
                        # iter_scored_contigs, WIS survivors), genome_eval (CLI benchmark-genome),
                        # altcode_eval (CLI benchmark-altcode, table-4/25 genomes), metrics (shared
                        # exact-match P/R/F1, length bins, keep-best-per-stop), fragment_scoring
                        # (P0/P1/P2 contig protocols), interpret (CLI interpret), regression/ (CLI regression)
  data/                 # Data preparation: ground_truth (RefSeq GFF readers, per-contig truth), taxonomy
                        # (NCBI lookups, CLI taxonomy), build_halo_cache (CLI build-halo-cache),
                        # merge_halo_cache (CLI merge-halo-cache), partial_fragments
  utils/                # default_paths (DGF_* data dirs, DEFAULT_CKPT), gpu_check (CLI check-gpu), model_utils
                        # (MODEL_REGISTRY), runtime (configure_logging, torch_device), hashing (sha256_file),
                        # plotly_utils, export_figures

gene_finder_cpp/       # CMakeLists.txt, build.sh, setup_env.sh, setup_deps.sh, clean.sh
  include/dgf/          # Public headers: config, defaults (the defaults shared with Python: ORF range, WIS
                        # budget, re-ranker cutoff, ...), pipeline, single_pass, codon_classifier,
                        # partial_genes, post_processing, output_writer, protein, env (lists the DGF_*
                        # knobs), device_buffer (RAII CUDA buffers / streams / events), ...
  src/                  # .cpp / .cu sources and private headers, by stage: pipeline*.cpp (orchestration),
                        # orf_finder.cu, codon_classifier*, single_pass* + fused_*.cu (scorer), coding_reranker*,
                        # post_processing.cpp + wis_core.hpp (the one WIS DP), partial_genes* + open3_gpu.cu,
                        # output_writer*, protein.cpp, fasta_reader.cpp, trt_loader.cpp
  python/               # pybind11 module dgf_cpp: bindings.cpp (entry) + bind_<area>.cpp, bind_common.hpp
  apps/                 # CLI dgf_infer*.cpp (main, run steps, options, writers, teardown)
  tests/                # GoogleTest suites (dgf_add_gtest: one ctest per case; shared test_gpu / test_tmp /
                        # test_preds headers), check_cli.cmake (exit codes + the wiki --help block),
                        # gpu_checks.py (opt-in GPU checks), test_cpp_python_comparison.py (Python parity)

scripts/
  data/                 # genome download scripts (download_ncbi_ground_truth.py, full_table/) and the
                        # accession lists of the development and training genomes (genome_sets/)
  publish_wiki.py       # copies wiki/ to the GitHub Wiki (see "Documentation" below)

tests/                  # Python unit tests (unittest)
  model/ training/ preprocess/ inference/ evaluation/ data/ codon_table/ e2e/ utils/ scripts/
  regression/           # baselines.json for gene-finder regression + its opt-in unittest wrapper

wiki/                   # all documentation: user, reference, reproduction, design notes (this page); images/
                        # (the README figure)
models/                 # MANIFEST.sha256 + the default model (in git); the other models are a separate
                        # download (Installation, "Getting the models")
.github/workflows/ci.yml  # CI: pre-commit, the data-free unit suite, the C++ CPU build + ctest
Dockerfile, docker/   # container image for command-line runs (Python package + C++ engine; docker/entrypoint.sh)
```

## Code style

- **Python**: black (line length 120), isort (black profile), ruff (lint rules in `pyproject.toml`)
- **C++**: clang-format v17; CMake files: cmake-format
- **Run all**: `pre-commit run --all-files` (also run by CI)

## Tests

How to run the Python, C++ and regression tests: [Testing](Testing.md).

## Documentation

`wiki/` is the source of the documentation, versioned with the code. At each release `scripts/publish_wiki.py`
copies it to the GitHub Wiki (steps in its docstring); it writes nothing if a link or `#anchor` is broken, and
`tests/scripts/test_publish_wiki.py` runs that check in CI. Edit `wiki/`, not the GitHub Wiki: the next release
overwrites it.

## Default data locations

The benchmark, tuning and training CLIs default their genome directories to `gene_finder/utils/default_paths.py`,
overridable by environment ([Configuration reference](Configuration-Reference.md#environment-variables)). Every
CLI also takes the directory as a flag; do not add machine-specific default paths. How to download these genome
sets: [Reproduce](Reproduce.md).

## Adding a CLI command

Register it in `gene_finder/__main__.py`, in the group it belongs to (`gene-finder --help` prints the groups in
dictionary order):

```python
COMMANDS = {
    "my-command": {
        "group": "Annotate genomes",
        "module": "gene_finder.my_module",
        "help": "Description",
    },
}
```

Create `gene_finder/my_module.py` with a `main()` function using `argparse`. The dispatcher sets the program name,
so usage lines read `gene-finder my-command`. Import heavy dependencies (torch, pandas) inside `main()`, not at
module level: package `__init__` files load lazily so that `gene-finder --help` stays fast.

## Adding a model architecture

Register it in the model module (`gene_finder.model` re-exports `register_model` from
`gene_finder.utils.model_utils`):

```python
from gene_finder.model import register_model
import torch.nn as nn

@register_model
class MyModel(nn.Module):
    def __init__(self, **params): ...
    def forward(self, x_up=None, x_start=None, fv=None): ...
```

`train-two-phase` and the C++ engine build `GeneModel` only; a new class is for your own training code and the
Python backend, and must provide the single-pass surface the scorer calls (`uses_halo`, `halo`, `towers`,
`encoder_up` / `encoder_start`, `_pool_towers`; see `inference/single_pass.py`). Inference resolves the class from the
checkpoint's `config.model.name` (falling back to `InferenceConfig.model_name`) and builds it with
`cls.from_checkpoint` (`inference/checkpoint_loader.load_model`), so a new class needs a `from_checkpoint`
classmethod. The C++ engine and the TensorRT exporter support only `GeneModel`. See
[Model architecture](Model-Architecture.md).
