# Post-processing: per-stop argmax, WIS and length thresholds

How the scored candidates become gene calls, in both backends (`gene-finder predict` and `dgf_infer`). Everything
here is **on by default**; the defaults are the configuration every published F1 is measured with.

## Pipeline

| step | what | Python | C++ |
|---|---|---|---|
| 1 | per-stop argmax: keep the best-scoring start of each (contig, strand, stop) | `InferenceConfig.max_score_per_stop_frame`, `keep_argmax_with_wis` | `scores_to_predictions` |
| 2 | re-ranker (contigs >= 100 kb only; see [Re-ranker](Re-ranker.md)) | `<ckpt>.reranker.bin` (else `.pkl`) | engine sidecar `reranker` (`.reranker.bin`) |
| 3 | **genome-wide WIS** over the survivors: weight `score x length`, overlap budget **60 bp**, cross-strand | `post_processing/wis.py` | `src/post_processing.cpp` |
| 4 | **length-conditional thresholds** on the WIS survivors | `post_processing/length_threshold.py` | same file |
| 5 | (opt-in) partial genes at contig edges ([Metagenomes and partial genes](Partial-Genes.md)) | `--partial-genes` | `--partial-genes` |

WIS runs before the threshold: it lays out the full argmax-survivor set, then the per-length cutoff trims weak calls
from that layout. The thresholds are tuned in this order (`benchmark-genome` / `tune-reranker` tune on WIS
survivors), so production reproduces the reported F1.

### WIS

Maximum-weight set of calls per contig such that two kept calls overlap by at most `overlap_budget` bp (an
`O(n log n)` sort by (stop, start) plus an `O(n)` DP per contig). Budget 60 keeps genuinely overlapping operon
genes (`wis.DEFAULT_WIS_OVERLAP_BUDGET`, the single source for every caller). Calls on both strands compete;
`--wis-per-strand` is kept for ablations. Ties on (stop, start) keep input order in Python (stable `lexsort`); the
C++ engine breaks them the same way.

### Length thresholds

A list of `[max_length, threshold]` bins, the last one `null` (catch-all). A call is kept when its score is >= the
threshold of its length bin. The bins in use are the checkpoint's own: `predict` loads `<ckpt>.thresholds.json`
(written by `tune-reranker`) and `dgf_infer` reads them from the engine sidecar (`gene-finder deploy` copies them).
Two sets are stored: `length_threshold_bins` for calls the re-ranker did not touch and `length_threshold_bins_gbm`
for re-ranked calls (contigs >= `auto_gbm_min_len`, 100 kb). Without a thresholds file the shipped default is
`[[150, 0.7415], [240, 0.6938], [360, 0.6223], [600, 0.5269], [null, 0.3362]]`
(`inference_config.DEFAULT_LENGTH_THRESHOLD_BINS`).

A single scalar threshold replaces the bins: Python `--threshold F` (an error together with `--length-threshold`);
`dgf_infer -t F`, which implies `--no-length-threshold` and is an error together with `--length-threshold`.

## Flags

| purpose | `gene-finder predict` | `dgf_infer` | default |
|---|---|---|---|
| WIS on / off | `--wis` / `--no-wis` | `--wis` / `--no-wis` | on |
| overlap budget (bp) | `--overlap-budget N` | `--overlap-budget N` | 60 |
| WIS weight | `--wis-weight {score_x_length,score,length}` | `--wis-weight FN` | `score_x_length` |
| per-strand WIS | `--wis-per-strand` | `--wis-per-strand` | cross-strand |
| WIS over every start (no argmax) | `--no-keep-argmax-with-wis` (ignored with a re-ranker) | `--no-keep-argmax-with-wis` | argmax on |
| length bins on / off | `--length-threshold` / `--no-length-threshold` | same | on |
| override the bins | `--length-bins JSON` | `--length-bins JSON` | the checkpoint's |
| scalar threshold | `--threshold F` | `-t F` | - |
| re-ranker off | `--no-gbm` | `--no-gbm` | on when the checkpoint has a re-ranker |

## When to turn it off

- Comparing against a tool or protocol without these steps: keep both sides symmetric.
- Studying raw score calibration: `--threshold 0` (`dgf_infer -t 0`) replaces the bins and keeps every WIS
  survivor, exposing the scores the bins hide.
