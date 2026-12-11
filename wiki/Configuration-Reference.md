# Configuration reference

What can be configured, where, and the defaults.

## Inference: `InferenceConfig`

`gene_finder/inference/inference_config.py`. `gene-finder predict` builds one from three layers: dataclass
defaults < `--config file.json` (keys = field names, flat or under `"inference_config"`) < explicit CLI flags. The
length bins then come from `<ckpt>.thresholds.json` unless `--length-bins` or `--threshold` is given.

### Model and performance

| field | default | `predict` flag | notes |
|---|---|---|---|
| `ckpt_path` | `""` (required) | `--ckpt` | checkpoint `.pt` |
| `model_name` | `GeneModel` | - | used only when the checkpoint records no `config.model.name` |
| `device` | auto (`cuda` if available, else `cpu`) | `--device` | e.g. `cuda:0` |
| `precision` | `fp16` | `--precision {fp32,fp16,bf16}` | autocast |
| `use_tensor_cores` | `True` | `--no-tensor-cores` | TF32 matmuls |
| `batch_size` | 2048 | `--batch-size` | ORFs per scoring sub-batch |
| `threads_per_block` | 256 | `--threads-per-block` | CuPy ORF-finder kernel |
| `single_pass_map_budget_bytes` | `1 << 30` (1 GiB) | - | max bytes of one single-pass feature-map segment (bounds peak GPU memory; mirrors the C++ default) |
| `gpu_memory_fraction` | 0.95 | - | must be in (0, 1] |

### ORF extraction and genetic code

| field | default | `predict` flag | notes |
|---|---|---|---|
| `orf_valid_length` | `(90, 100000)` | `--orf-min`, `--orf-max` | bp; a lone `--orf-min` / `--orf-max` keeps the other default bound |
| `orf_extraction_batch_size` | 8192 | - | |
| `max_n_fraction` | 0.1 | - | max fraction of N in an ORF (counts N only; other non-ACGTU bytes just mask the codons they touch) |
| `genetic_code` | `"auto"` | `--genetic-code {auto,11,4,25}` | auto = codon-table classifier (long-ORF tree + TGA read-through test, [Genetic codes](Genetic-Codes.md)) |
| `top_k_per_stop_frame` | 0 (off) | `--top-k-per-stop-frame` | keep only the K longest ORFs per (contig, strand, frame, stop) before scoring |

### Post-processing

| field | default | `predict` flag | notes |
|---|---|---|---|
| `max_score_per_stop_frame` | `True` | - | per-stop argmax |
| `keep_argmax_with_wis` | `True` | `--keep-argmax-with-wis` / `--no-keep-argmax-with-wis` | argmax -> [re-rank] -> WIS -> thresholds; `False` lets WIS see every start of a stop, except when a re-ranker is loaded (it needs one row per stop) |
| `gbm_reranker_enabled` | `True` | `--no-gbm` | no-op without `<ckpt>.reranker.bin` / `.pkl` |
| `gbm_reranker_path` | `None` (= the `gbm_reranker_format` file next to the checkpoint) | `--gbm-model` | a `.pkl` is a pickle (trusted files only); a `.bin` path is read as flat trees |
| `gbm_reranker_format` | `binary` | `--gbm-format` | `binary`: auto-load `<ckpt>.reranker.bin` (no pickle, no scikit-learn); `pickle`: `<ckpt>.reranker.pkl` (trusted files only). Identical scores; when the chosen file is missing the other one is loaded |
| `auto_gbm` | `True` | `--no-auto-gbm` | re-rank only contigs >= `auto_gbm_min_len` |
| `auto_gbm_min_len` | 100000 | `--auto-gbm-min-len` | bp; should match the value the GBM bins were tuned with (`gbm_tuning`; a mismatch is warned about) |
| `threshold` | `None` (0.5 when the length bins are off) | `--threshold` | one scalar threshold; replaces the length bins (with `--threshold` alone, `predict` turns the length gate off; together with `--length-threshold` it is an error) |
| `length_threshold_enabled` | `True` | `--length-threshold` / `--no-length-threshold` | |
| `length_threshold_bins` | bins of `<ckpt>.thresholds.json`, else `DEFAULT_LENGTH_THRESHOLD_BINS` | `--length-bins JSON` | `[[max_len, thr], ..., [null, thr]]`; fallback `[(150, .7415), (240, .6938), (360, .6223), (600, .5269), (None, .3362)]` |
| `length_threshold_bins_gbm` | GBM bins of `<ckpt>.thresholds.json` (when a re-ranker is active), else `None` | - | applied to re-ranked contigs only |
| `gbm_tuning` | from `<ckpt>.thresholds.json`, else `None` | - | the rule the GBM bins were tuned under |
| `wis_enabled` | `True` | `--wis` / `--no-wis` | genome-wide weighted interval scheduling |
| `wis_overlap_budget` | 60 | `--overlap-budget` | bp two kept calls may overlap |
| `wis_weight_fn` | `score_x_length` | `--wis-weight {score_x_length,score,length}` | |
| `wis_cross_strand` | `True` | `--wis-per-strand` (sets `False`) | |
| `partial_genes` | `False` | `--partial-genes` | genes cut by a contig end ([Metagenomes and partial genes](Partial-Genes.md)) |
| `partial_genes_bundle` | `None` (= `<ckpt stem>.partial/v3_bundle.json`) | `--partial-genes-bundle` | bundle file or its directory |

### Progress output

| field | default | `predict` flag | notes |
|---|---|---|---|
| `tqdm_bar` | `True` | `--no-tqdm` | |
| `mininterval` | 5.0 | - | progress-bar refresh (s) |

`predict` options that are not `InferenceConfig` fields (the input, `-o`, `--out-format`, `--faa`, `--ffn`,
`--coords`, `--no-report`, `--export-graphs`): [CLI reference](CLI-Reference.md#predict).

Example `--config` JSON:

```json
{
  "ckpt_path": "models/genemodel/lean_cl1_edge.pt",
  "precision": "fp16",
  "genetic_code": "auto",
  "orf_valid_length": [90, 100000],
  "wis_overlap_budget": 60,
  "partial_genes": true
}
```

## Per-model companion files

Files next to a checkpoint `<stem>.pt` that inference picks up automatically:

| file | written by | content |
|---|---|---|
| `<stem>.thresholds.json` | `tune-reranker` (or `benchmark-genome --save-thresholds`) | `len_edges` (`[0, 150, 240, 360, 600, 1e9]`), `length_threshold_bins` (plain scores), `n_tune`, `length_threshold_bins_gbm` (re-ranked scores) and `gbm_tuning` (`auto_gbm_min_len`, `min_contig`, `n_tune`, `n_gbm`, `tune_dir`; `overlaps_training` in newly tuned files) |
| `<stem>.reranker.bin` | `tune-reranker` | the coding-potential GBM as flat trees: what the C++ engine and, by default, Python load |
| `<stem>.reranker.pkl` | `tune-reranker` | the same GBM as a scikit-learn pickle (`predict --gbm-format pickle`) |
| `<stem>.partial/` | `tune-partial` | partial-gene assets: `v3_bundle.json`, `v3_hexamer.bin` |

**Engine sidecar** `outputs/rt_engines/<gpu-key>/<stem>/<stem>.singlepass.json`, written by `gene-finder deploy`
and read by `dgf_infer` and `benchmark-genome --cpp-sidecar`:

| key | content |
|---|---|
| `version`, `model_name`, `kind` | format version, `GeneModel`, `single_pass` |
| `geometry` | `halo`, encoder `tile` / `step`, window sizes, `tower_dim`, `n_features`, active towers |
| `engines` | `encoder` / `fusion` TensorRT engine files; `fusion_batch` |
| `export_config` | export precision (fp16 by default) and source checkpoint |
| `pool_heads`, `pool_const`, `fused_up_pool`, `amortized_pool`, `encoder_masked`, `encoder_fused`, `head_fused` | kernel constants and optional engines / fused-kernel weights for this model's geometry (written by `deploy`) |
| `score_threshold` | scalar fallback threshold |
| `length_threshold_bins`, `length_threshold_bins_gbm`, `gbm_tuning`, `reranker` | copied from the thresholds file; `<stem>.reranker.bin`, copied next to the sidecar by `deploy` (a path relative to the sidecar) |
| `cpp_fidelity` | C++ vs PyTorch fp32 score check (`corr`, `max_abs`, `flips_at_0.5`, `ok`) |
| `tuned` | the GPU, tuned `tile` / `batch` / `pipelines`, peak VRAM, date (read by `dgf_infer --pipelines auto`) |
| `partial_genes` | the deployed partial-gene assets (`dir`, method, base model, sha256 per file, bundle parameters, `cpp_fidelity`) |

## Training: the production recipe (`train-two-phase`)

The main flags and the shipped models' values: [Training](Training.md#production-recipe) (all flags:
`gene-finder <command> --help`); the `tune-partial` flags: [CLI reference](CLI-Reference.md#tune-partial).

## Environment variables

**Default data locations** (`gene_finder/utils/default_paths.py`; read once at import; every CLI also takes the
directory as a flag):

| variable | default | used by |
|---|---|---|
| `DGF_WORK_DIR` | `<repo>/work` | base of the next two |
| `DGF_EVAL_DIR` | `$DGF_WORK_DIR/ncbi_eval_v3` | `benchmark-genome --eval-dir`, `train-two-phase --eval-dir`, `deploy` (the 98 development genomes, `{name}.fasta` + `{name}.gff`) |
| `DGF_TUNE_DIR` | `$DGF_WORK_DIR/ncbi_train_v3` | threshold and re-ranker tuning: `benchmark-genome` / `tune-reranker` / `train-two-phase` `--tune-dir` |
| `DGF_TRAIN_DIR` | `$DGF_TUNE_DIR` | `build-halo-cache --train-dir` |
| `DGF_ENGINE_ROOT` | `<repo>/outputs/rt_engines` | where `deploy` installs engines (`--out-root`) and where `regression` looks for them |

The regression suite and the opt-in tests (`DGF_REALDATA`, `DGF_NETWORK`, `DGF_REGRESSION`) have their own
variables: [Testing](Testing.md).

**Docker image** (`docker/entrypoint.sh`): `DGF_MODEL_DIR` (default `/models/genemodel`), `DGF_CKPT` (the model
`deploy-engine` deploys; default `$DGF_MODEL_DIR/lean_cl1_edge.pt`), `DGF_ENGINE_ROOT` (`/engines`),
`DGF_DEVICE` (the GPU `deploy-engine` deploys for, default `0`), `DGF_PRECISION` (`fp16`) and `DGF_REDEPLOY` (set to
redeploy even when an engine of the same checkpoint, precision and arguments is there).

**NCBI:** `NCBI_EMAIL` is the e-mail address the `taxonomy` command sends to NCBI Entrez with its requests, as NCBI
asks of Entrez clients (unset: a placeholder address).

**C++ engine knobs** (`DGF_STAGE_PROFILE`, `DGF_WARMUP_BP`, ...) are diagnostics and A/B switches, not needed for
normal use: [C++ engine](Cpp-Engine.md#environment-knobs).
