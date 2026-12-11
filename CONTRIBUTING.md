# Contributing to DeepGeneFinder

Thank you for helping. This page is the workflow; how the code is organized is in
[wiki/Development.md](wiki/Development.md) and the tests in [wiki/Testing.md](wiki/Testing.md).

## Set up

```bash
git clone https://github.com/burstein-lab/DeepGeneFinder && cd DeepGeneFinder
pip install -e ".[dev,gpu]" --extra-index-url https://download.pytorch.org/whl/cu128
pre-commit install
```

On a machine without an NVIDIA GPU, use `--extra-index-url https://download.pytorch.org/whl/cpu` instead and leave
out the `gpu` extra (`pip install -e ".[dev]"`). For C++ work, build the engine with
`(cd gene_finder_cpp && ./build.sh)` (CUDA 12 and TensorRT 10; see [wiki/Cpp-Engine.md](wiki/Cpp-Engine.md)).
Only the default model is in git; the other models are a separate download: see
[Getting the models](wiki/Installation.md#getting-the-models).

## Before you open a pull request

1. **Lint.** `pre-commit run --all-files` (black and isort at line length 120, ruff, clang-format v17,
   cmake-format, check-yaml). CI runs the same hooks.
2. **Unit tests.** `python -m unittest discover -s tests -p "test_*.py"`. They run on CPU with no data or network;
   CI runs them on Python 3.10 and 3.12. Add tests for new behavior next to the module's existing tests
   (`tests/<package>/test_<module>.py`, plain `unittest`).
3. **C++ changes.** Build and run `ctest` (`(cd gene_finder_cpp && ./build.sh)`); without a GPU,
   `CUDA_VISIBLE_DEVICES= ctest --test-dir gene_finder_cpp/build` runs the CPU suites.
4. **Changes that can affect calls, output or speed** (inference, post-processing, the C++ engine, writers):
   run `gene-finder regression` (and `--full` for model or post-processing changes) before and after, and say in
   the pull request what it reported. The suite needs the benchmark genomes ([Reproduce](wiki/Reproduce.md)),
   deployed engines and a GPU ([wiki/Testing.md](wiki/Testing.md)). Without them it marks most checks `SKIP` and
   still exits 0, so such a pass checks almost nothing: run the unit tests and `ctest` (items 2-3) instead, and say
   in the pull request that the regression suite was not run; a maintainer will run it.
5. **CHANGELOG.** Add a bullet to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md).

## Rules the code depends on

- **Byte identity.** Behavior that is not meant to change must give byte-identical output: same input, model and
  flags, same files. If a change moves the calls on purpose, re-record the regression baselines in the same pull
  request (`gene-finder regression --record`) and list it under **Behavior changes** in the CHANGELOG
  ([wiki/Compatibility.md](wiki/Compatibility.md)).
- **Python <-> C++ parity.** Both backends apply the same post-processing and writers, so the same scores must give
  the same calls ([wiki/Compatibility.md](wiki/Compatibility.md#byte-identity-and-the-regression-suite)). A change
  to candidate enumeration, scoring, post-processing, partial genes or the writers in one backend needs the
  matching change in the other, with a parity test (`tests/inference/test_post_processing_cpp_parity.py`,
  `tests/e2e/test_cpp_*`, `gene_finder_cpp/tests/test_cpp_python_comparison.py`).
- **k=1 token encoding is fixed.** Python (`bioenc`, `gene_finder/preprocess/sequence_encoder.py`) and C++
  (`NucleotideEncoder`) map PAD/N/A/C/G/T to 0-5. Changing it invalidates every checkpoint and engine.
- **One implementation each.** Use the shared loader (`inference/checkpoint_loader.load_model`), the ORF-finder
  entry point (`preprocess/orf_api`), the exact-match metric (`evaluation/metrics.py`) and the window / feature code
  in `gene_finder/preprocess/` instead of writing another.
- **No machine-specific paths.** Data directories come from `gene_finder/utils/default_paths.py` (`DGF_*`
  environment variables) or flags.
- **Optional dependencies stay optional.** Import heavy or optional packages (torch, cupy, TensorRT)
  inside functions, not in package `__init__` files; the CLI must start without them.
- **Dependencies.** `requirements.txt` is a pinned lockfile of `pyproject.toml`: change both together.

## Commits and pull requests

- One logical change per commit, with a message whose first line says what changed in the imperative
  ("deploy: accept .fna genomes"), optionally prefixed by the area (`cpp`, `inference`, `docs`, `tests`, ...).
- Keep formatting-only changes in their own commit.
- A pull request describes the problem, the change, how it was tested (which suites, on what hardware) and any
  change to calls or output.

## CHANGELOG entries

Entries go under `## Unreleased` (renamed to the version at release) in the groups **Behavior changes**, **Added**,
**Changed**, **Deprecated**, **Removed**, **Fixed**. Write for users: what changed and what they need to do, not
how it was found. Behavior changes say how to get the old behavior back when that is possible.

## Reporting bugs and security issues

Open an issue with the command, the version (`gene-finder --version`), the model file, and a small input that
shows the problem.

Report security problems privately, not in an issue: on the repository's **Security** tab choose **Report a
vulnerability** (only the maintainers see the report). Include the version (`gene-finder --version`,
`dgf_infer --version`), how to reproduce the problem and its impact. A confirmed problem is fixed in the next release;
older releases are not patched. Which model and cache files are safe to load:
[FAQ](wiki/FAQ.md#is-it-safe-to-load-a-model-from-someone-else).
