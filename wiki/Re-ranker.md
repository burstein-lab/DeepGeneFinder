# The coding-potential re-ranker: what it is, what it reads, and why it works

The re-ranker is a small gradient-boosted tree model (GBM) that rescores the network's surviving ORF candidates using
six cheap per-candidate features, the important one being a **genome-adapted hexamer coding potential**
- whole-ORF interior evidence that GeneModel's boundary towers structurally cannot see. It is on by
default whenever a `<ckpt>.reranker.bin` (or `.pkl`) companion file sits next to the checkpoint.

Python: `gene_finder/inference/reranker.py` + `gene_finder/preprocess/coding_potential.py`.
C++/CUDA port, `.reranker.bin` format and parity: [Re-ranker, C++ port](#the-c-port).

## Where it sits

```text
extract candidates -> GeneModel score -> keep-best-per-stop (argmax) -> RE-RANK -> WIS -> length threshold
```

Only the per-stop **argmax survivors** are rescored - one candidate per stop coordinate, so ~1 row per
potential gene rather than the full enumeration. Enabling it forces `keep_argmax_with_wis=True`, and
inference loads both length-threshold sets from `<ckpt>.thresholds.json`: the GBM-tuned set gates the contigs
the re-ranker re-scored, the plain set gates the contigs it skipped (`auto_gbm`: contigs < 100 kb keep the
network score), in both backends. `tune-reranker` tunes the GBM set under the same rule. It never touches
start selection: the argmax within a stop group is still GeneModel's call, so every gain is in gene
**detection**, not start accuracy.

## What the GBM is

`sklearn.ensemble.HistGradientBoostingClassifier(max_iter=400, max_depth=4, learning_rate=0.05,
l2_regularization=1.0)` - 400 depth-4 trees, as in the shipped `models/genemodel/*.reranker.pkl`.
Label is a binary exact `(start, stop, strand)` match against the RefSeq GFF; output is `P(gene)`, which
replaces the network's score for the downstream threshold + WIS stages.

Two artifacts ship per checkpoint, written together by `Reranker.save`:

| file | consumer |
|---|---|
| `<ckpt>.reranker.pkl` | the fitted sklearn GBM; Python loads it with `predict --gbm-format pickle`, or when a checkpoint has no `.bin` |
| `<ckpt>.reranker.bin` | the same trees as a flat binary: C++ engine, and Python by default (`reranker.FlatForest`) |
| `<ckpt>.thresholds.json` | carries **both** threshold sets, `length_threshold_bins` (no GBM) and `length_threshold_bins_gbm`, plus the `gbm_tuning` record (contig rule, tuning genomes) |

`assemble_features` is shared by GBM training, threshold tuning, and inference, so train-time and
serve-time features are identical by construction.

## The six features

`FEAT_NAMES = ["cl1", "coding_adapt", "gc1", "gc2", "gc3", "loglen"]` (the first feature is the network score; its
code name `cl1` is the internal name of the 2-tower single-pass architecture of the shipped models)

| # | feature | source | what it contributes |
|---|---|---|---|
| 0 | `cl1` (network score) | the network's own `P(coding)` | the boundary towers' evidence; the GBM corrects it |
| 1 | `coding_adapt` | `coding_potential.score_candidates_adaptive` | whole-ORF hexamer signal (below), the key one |
| 2-4 | `gc1, gc2, gc3` | `candidate_windows.candidate_feats` | GC fraction at codon positions 1/2/3 across the ORF |
| 5 | `loglen` | `log(stop - start)` | length-conditional decision boundaries |

No windows, no embeddings, no second network pass: features 1-5 are sequence statistics, so the whole
stage is cheap. In C++ the coding table, features and 400-tree forest are one fused CUDA kernel.

## Feature 1 in detail: genome-adapted coding potential

`gene_finder/preprocess/coding_potential.py`. This is the classic discriminant of self-trained gene finders: an
**in-frame hexamer (dicodon) log-likelihood ratio**, self-trained per contig from the sequence alone - no labels, no
external training set, so it adapts to each genome's codon bias at inference time.

### Hexamer counts

Hexamers (4^6 = 4096 words, 12-bit codes from `_hexamer_track`) are counted with `torch.bincount` into two
histograms that differ **only in which positions are counted**:

- **Background** - every start position, all three frames, both strands (`n-5` positions per strand).
  This is "what this genome's DNA looks like in general".
- **Coding** - only positions in step-3 register from the start of each candidate ORF >= `MIN_CODING_LEN`
  (900 bp), which at that length are almost all real genes. Because of the stride, every counted hexamer
  is exactly one **dicodon**: codon *i* followed by codon *i+1*. Each ORF contributes
  `cnt = (L - 9) // 3 + 1` observations.

Both are add-one smoothed to frequencies and divided:

```text
table[h] = log( f_coding[h] / f_background[h] )      # 4096 entries
```

A candidate's feature is the **mean** table value over its own in-frame hexamers on the coding interior
`[start, stop-3)` (strand-oriented; the stop codon is excluded). High = this stretch reads like this
organism's real genes.

### The flat-table guard

If the coding histogram totals fewer than 1000 counts, `adaptive_logratio` returns an all-zero table: the feature
goes silent rather than noisy. On a whole genome this never triggers; on short contigs see
[Where it fails](#where-it-fails-metagenomic-fragments).

## Training and tuning data

`gene-finder tune-reranker --ckpt outputs/my_model.pt` does both stages per checkpoint, taking genomes from the
tail of `--tune-dir` (default `$DGF_TUNE_DIR`): the GBM fit on `--n-gbm 50` genomes, then the length-threshold
tuning of both threshold sets on the last `--n-tune 32`. Which genomes these are, and their overlap with the
network's training genomes: [Genome sets](Genome-Sets.md#roles-in-train_684tsv).

**Caveat.** The GBM-fit genomes are training genomes of the network, whose scores are optimistic there: a
train/serve calibration mismatch, not evaluation leakage. F1 with and without the re-ranker:
[Model card](Model-Card.md).

## Where it fails: metagenomic fragments

On fragmented genomes the re-ranker lowers F1 at mid contig lengths (about 2-20 kb), for the reason given under the
flat-table guard: such a fragment has enough long ORFs to clear the guard but too few to estimate 4096 bins
reliably. On 1 kb fragments the guard keeps it silent, and at >= 100 kb it is neutral to positive. This is why the
re-ranker is **adaptive**: by default both backends run it only on contigs >= 100 kb (`--auto-gbm-min-len` in
`predict`), so fragmented metagenomic input keeps the network score with no flag. `gene-finder predict --no-gbm` /
`dgf_infer --no-gbm` turn it off on every contig and fall back to the base (no-GBM) length thresholds.

## Reproduce

`gene-finder tune-reranker --ckpt <checkpoint>` refits the GBM and both threshold sets and writes them next to the
checkpoint, so work on a copy, not on the shipped files in `models/`
([Training](Training.md#4-re-ranker-and-thresholds---tune-reranker)). Unit tests of the coding feature:
`python -m unittest -v tests.preprocess.test_coding_potential`.

## The C++ port

The C++ port of the Python re-ranker (`gene_finder.inference.reranker`), in the same place in the pipeline.

### Files (`gene_finder_cpp/`)

- `src/coding_reranker.hpp` (private), `src/coding_reranker.cu` (`GbmForest`, the `.reranker.bin` loader),
  `src/coding_reranker_kernels.cu` (the GPU coding-potential kernels, the coding-table build and the device forest),
  `src/coding_reranker_batch.cu` (`CodingReranker::rescore_batch`: every re-ranked contig of a scoring unit in one
  batched pass, run on the streamed post-processing worker).
- `src/pipeline_output.cpp`: groups the argmax survivors per contig and calls the re-ranker at the end of
  `scores_to_predictions`.
- `include/dgf/config.hpp`: `PipelineConfig::gbm_reranker_enabled` (default true; inert until a path is set),
  `gbm_reranker_path`; both exposed in the Python bindings (`python/bind_config.cpp`).
- `tests/test_coding_reranker_parity.cpp`: `rescore_batch` vs the Python reference (`Reranker.rescore`, sklearn) on the
  golden records `tests/data/reranker_parity.jsonl` (`tests/data/make_reranker_parity.py`). Needs the `.reranker.bin`
  the records were made with: `DGF_RERANKER_BIN` (env) or the CMake cache variable of the same name; skipped otherwise
  (reported as skipped by ctest).

### Re-ranker file `<ckpt>.reranker.bin`

Written by `Reranker.save_binary` next to the `.pkl` (both from `gene-finder tune-reranker`), so the two backends
read the same trees. Format `DGFRRNK2`: sklearn's own f64 thresholds and leaf values, so routing and margin are
bit-exact with sklearn; the byte layout and routing rule are in the `save_binary` docstring. Any other file is
refused: re-create it with `gene-finder tune-reranker`.

### Deployment and auto-load

`gene-finder deploy` (and `export-tensorrt`) writes `reranker` (the `.reranker.bin` path), both threshold sets and
the `gbm_tuning` record into `<stem>.singlepass.json`; `deploy` copies the `.bin` next to the engine and names it
relative to the sidecar. `PipelineConfig.from_engine` and `dgf_infer` read these fields: the re-ranker is on with no
extra flags, and a file that cannot be opened gives a warning on stderr and a run without it (base thresholds).
Each re-scored call is marked `GenePrediction::reranked`.

### Parity

The on-device log-length uses `(float)log((double)len)` to match `np.log`; a float `logf` differs by about 1 ULP,
enough to flip a tree split.
