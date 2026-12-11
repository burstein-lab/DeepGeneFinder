# Versioning and compatibility

What a DeepGeneFinder release promises to keep stable, what it may change, and how changes are announced. Release
notes are in [CHANGELOG.md](../CHANGELOG.md).

## Version numbers

Releases follow [semantic versioning](https://semver.org/) (`MAJOR.MINOR.PATCH`). While the major version is 0,
the rules below apply with the minor number in the role of the major one:

| release | may change | must not change |
|---|---|---|
| patch (`0.2.x`) | bug fixes; speed; documentation | default calls on inputs that worked (except where the old output was wrong, e.g. a crash, a lost candidate or a duplicate id); flags; file formats |
| minor (`0.x.0`) | default model, thresholds and therefore calls; new flags, commands, output columns and attributes; deprecations | removing a flag, a column or a JSON key without the deprecation window below |
| major | anything, with a migration note | - |

Every change to the calls of a default command is listed under **Behavior changes** in the CHANGELOG entry of
that release, with the reason and, when possible, how to get the old behavior back.

## What is stable

| interface | stability promise |
|---|---|
| CLI commands and flags (`gene-finder <cmd>`, `dgf_infer`) | Flags keep their meaning. A renamed flag keeps its old spelling as an alias for at least one minor release, with a warning. Default values may change in a minor release (a Behavior change). |
| Output files (GFF3, BED, CSV / TSV / Parquet, FAA / FFN, `report.html` aside) | Column names, their order, and GFF3 attributes are stable; new columns or attributes may be appended in a minor release. Row order is not part of the contract ([Output formats](Output-Formats.md#gene-table-parquet-csv-tsv)). Coordinates in files are 1-based closed by default (`--coords`). See [Output formats](Output-Formats.md). |
| FAA / FFN record ids | `{contig}_{rank}`, `{contig}#{k}_{rank}` for a repeated contig name, `{stem}\|{contig}_{rank}` when `predict` pools several input FASTAs; the `gene_id=` field joins them to the GFF3 `ID`. Both backends write the same record ids; the run-wide `gene_N` (GFF3 `ID`, `gene_id=`) follows the row order. |
| Checkpoints (`*.pt`) | A checkpoint stores its architecture under `config.model.params` (`config.model.name = "GeneModel"`) and its weights under `model_state_dict`, and loads strictly: an unknown parameter is an error. Changing the tower layout breaks a checkpoint (it is a different model). |
| Per-checkpoint companion files | `<ckpt>.thresholds.json` (length bins; the `gbm_tuning` record when written by `tune-reranker`), `<ckpt>.reranker.bin` / `.reranker.pkl` (re-ranker; the `.bin` is loaded by default), `<ckpt-stem>.partial/` (partial-gene assets, `format: dgf-v3-bundle`). The partial-gene bundle (`format` field) and the binary re-ranker (`DGFRRNK2` magic) carry an explicit format tag, and readers refuse one they do not know instead of guessing; new keys may be added to the JSON files in a minor release. |
| Engine sidecar (`<stem>.singlepass.json`) | Written by `gene-finder deploy` next to the engines. A malformed or incomplete sidecar is an error naming the field. |

## What is not portable

- **TensorRT engines are built per GPU model and TensorRT version.** `gene-finder deploy` writes them under
  `outputs/rt_engines/<gpu-key>/<stem>/`, where `<gpu-key>` names the GPU, its compute capability and the TensorRT
  version. Rebuild them with `deploy` after changing GPU, the TensorRT version or the checkpoint; never copy
  engines between machines with different GPUs. The checkpoint, thresholds, re-ranker and partial-gene assets are
  portable.
- **Pickled files are tied to library versions.** `*.reranker.pkl` (scikit-learn 1.7, NumPy 2) may be refused by
  another scikit-learn minor version; the default flat-tree `*.reranker.bin` has no such dependency. Loading
  untrusted files: [FAQ](FAQ.md#is-it-safe-to-load-a-model-from-someone-else).

## Byte identity and the regression suite

Behavior that should not change must stay **byte-identical**: the same input, model and flags give the same output
files run to run and for any number of C++ pipelines or GPUs. The regression suite (`gene-finder regression`,
[Testing](Testing.md#regression-suite)) checks this with sha256s of the GFF3 / FAA / FFN output, and checks accuracy
and runtime against committed baselines. A change that moves any of them on purpose re-records the baselines in the
same pull request and says why in the CHANGELOG.

**Python and C++.** The backends share the token encoding, weights, post-processing and writers; their scores
differ in the last bits (PyTorch vs TensorRT fp16), which flips about 0.1 % of calls whose score sits on a
threshold. `gene-finder deploy` checks every engine against the PyTorch model, and the regression suite's `parity`
check compares the calls. With `--partial-genes` both backends write rows in the same order, so the same calls give
byte-identical files; without it the row order and the run-wide `gene_N` ids differ, while the `{contig}_{N}`
record ids match ([Output formats](Output-Formats.md#gene-table-parquet-csv-tsv)).
