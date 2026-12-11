# Training

Every shipped model (`lean_cl1_edge.pt` and the six `lean_cl1_edge_fast_*` speed presets) was made with the
production recipe on this page:

```text
build-halo-cache -> merge-halo-cache -> train-two-phase --edge-p 0.15 -> tune-reranker -> tune-partial -> deploy
```

It trains from `.npz` candidate caches built straight from genome FASTA + RefSeq GFF pairs. The genome sets are
listed by accession in [Genome sets](Genome-Sets.md), the provenance of each shipped file is in
[Model files](Model-Files.md), and [Reproduce](Reproduce.md) puts the whole paper reproduction together.

The commands below write to `cache/` and `outputs/`. Never point `--out` into `models/`: that would overwrite a
shipped model.

## Production recipe

### Inputs

- **Table-11 training genomes:** a directory of `{name}.fasta` + `{name}.gff` (RefSeq CDS): the 684 genomes of
  [`scripts/data/genome_sets/train_684.tsv`](../scripts/data/genome_sets/train_684.tsv). Default `$DGF_TRAIN_DIR`,
  which falls back to
  `$DGF_TUNE_DIR`, then `<repo>/work/ncbi_train_v3` (`gene_finder/utils/default_paths.py`). The tools take the
  genomes in sorted file-name order; which of them train the network, the re-ranker and the partial-gene assets
  and tune the thresholds, and how these roles overlap: [Genome sets](Genome-Sets.md#roles-in-train_684tsv).
- **Table-4/25 training genomes** (optional, the "full-table" data): 105 RefSeq table-4 and 27 GenBank table-25
  genomes, listed with checksums in `scripts/data/full_table/full_table_genomes.tsv`;
  `scripts/data/full_table/download_full_table.sh data/full_table` downloads them (FASTA `.fna` + GFF3).
- **Development genomes** (`--eval-dir`): `$DGF_EVAL_DIR` (default `<repo>/work/ncbi_eval_v3`), the 98 genomes of
  [`scripts/data/genome_sets/eval_98.tsv`](../scripts/data/genome_sets/eval_98.tsv), species-disjoint from the training
  genomes.

### 1. Candidate caches - `build-halo-cache`

```bash
# table-11 base (the defaults: 668 genomes, up 90 / head 60, 8 negatives per positive)
gene-finder build-halo-cache --up 90 --head 60 --neg-per-pos 8 --max-det 22000000 --max-group 7000000 \
    --out-det cache/sp_up90st60_det.npz --out-group cache/sp_up90st60_group.npz

# table-4/25 slice (tables 4 and 25 share the stop set TAA/TAG, so one --genetic-code 4 slice covers both)
G=data/full_table/train
gene-finder build-halo-cache --train-dir $G/t4,$G/t25 --fasta-ext .fna --genetic-code 4 \
    --n-genomes 1000 --up 90 --head 60 --neg-per-pos 8 --max-det 50000000 --max-group 1383228 --seed 0 \
    --out-det cache/slice_up90st60_det.npz --out-group cache/slice_up90st60_group.npz
```

Two caches come out of each run:

- the **detection cache** (`--out-det`): per-genome negative-sampled candidates (`--neg-per-pos 8`, i.e. 1:8);
- the **group cache** (`--out-group`): stop groups (the true start and its same-stop competitors share a `gid`)
  for the listwise phase.

Each row holds the upstream window **halo-extended** for single-pass training (`up + 2*halo` bp, halo 64), the
start window (`--head` bp), the four codon features `fv` (GC1/GC2/GC3 + log length) and the label (the candidate is
a RefSeq CDS of the same contig). The cache stores its `halo` and its training genomes (`train_genomes`). The GFF of
`x.fasta` is `x.gff` (or `x.gff.gz`); a genome without one is skipped with a warning. Other options (per-genome
codes with `--genetic-code-map`, `--det-only` / `--group-only`, ...): `gene-finder build-halo-cache --help`.

`--max-group 1383228` keeps the slice's per-genome group budget equal to the base cache's (7 M / 668 genomes).
The speed presets use caches of their own geometry: c048 / c032 `--up 90 --head 60`, c016w24 / c008w24
`--up 24 --head 16`, c008w12 `--up 12 --head 8`, c004w16 `--up 16 --head 8`.

### 2. Merge - `merge-halo-cache`

```bash
gene-finder merge-halo-cache \
    --det cache/sp_up90st60_det.npz cache/slice_up90st60_det.npz --out-det cache/ft_up90st60_det.npz \
    --group cache/sp_up90st60_group.npz cache/slice_up90st60_group.npz --out-group cache/ft_up90st60_group.npz
```

Concatenates caches in the given order; later group ids are offset past the earlier ones. The inputs must share
`--up` / `--head` / halo and must record `halo` and `train_genomes` (every `build-halo-cache` cache does): caches
built with different halos are refused, and the halo is carried into the merged cache, with the union of the inputs'
`train_genomes`.

### 3. Train - `train-two-phase`

The `lean_cl1_edge` command (every other flag at its default, which is the shipped model's setting):

```bash
gene-finder train-two-phase --full-cache cache/ft_up90st60_det.npz --group-cache cache/ft_up90st60_group.npz \
    --seed 1234 --edge-p 0.15 --out outputs/my_model.pt
```

The speed presets change `--tower-dim` / `--up` / `--head` (and c004w16 uses `--pool-heads 4`) with the cache of
the matching geometry.

**The two phases** (`gene_finder/training/recipes/two_phase.py`):

- **Phase 1, detection:** `FocalLoss(alpha=0.75, gamma=2)`, AdamW (`--det-lr`, default 3e-4), cosine over
  `--det-epochs` (default 14), weight EMA (`--ema`, default 0.999), batch `--batch` (default 2048) on the
  detection cache. The EMA weights are carried forward. `--det-ckpt PATH` saves the post-detection model (or loads
  it and skips phase 1), so several listwise settings can be swept on one detector.
- **Phase 2, listwise fine-tune:** focal loss + `--lam` (default 0.5) x the stop-group listwise loss
  (`compute_stop_group_listwise_loss`: the candidates that share a stop are ranked together, so the true start must
  outscore its in-frame alternatives), AdamW (`--lw-lr`, default 1e-4), cosine over `--lw-epochs` (default 6), EMA.
  After every epoch the model is scored with the genome-level exact-match F1 on the last `--val-genomes` (default 8)
  genomes of `--tune-dir`, with thresholds tuned on the `--val-genomes` genomes before them; the best epoch's EMA
  weights are kept, and `--patience` (default 8; <= 0 = off) / `--min-delta` stop early.
- At the end the checkpoint is saved to `--out` (default `outputs/genemodel_two_phase.pt`) and benchmarked on
  `--n-eval` (default 98) genomes of `--eval-dir` (default `$DGF_EVAL_DIR`), with thresholds tuned on 32 genomes of
  `--tune-dir` (default `$DGF_TUNE_DIR`). An HTML training report is written to `--report` (default
  `<out>_report.html`; `--no-report` skips it, `--export-graphs` also saves PNGs).

**Model flags** (all recorded in the checkpoint's `config.model.params`; see
[Model architecture](Model-Architecture.md)):

| flag | default (= `lean_cl1_edge`) | other values |
|---|---|---|
| `--up` / `--head` | 90 / 60 | the speed presets' windows |
| `--tower-dim` | 128 | the speed presets' widths |
| `--coding-layers` | 1 | deeper start tower |
| `--non-coding-dilations` | `1,4,16` | any comma list (one upstream block per dilation) |
| `--se` | off | squeeze-and-excitation in the start tower |
| `--pool-heads` | 8 | 4 for c004w16 |
| `--encoder-norm` | `none` | `layernorm`, `batchnorm` |
| `--coding-norm` | `none` | `groupnorm` |
| `--activation` | `relu` | `silu` |
| `--feat-cols` | all 4 of `GC1,GC2,GC3,loglen` | a subset |

**Halo check.** The trainer (always single-pass) refuses a cache whose stored `halo` differs from the model's
(derived from `--non-coding-dilations`) or whose upstream windows are not `--up + 2*halo` wide.

**Edge-truncation augmentation (`--edge-p P`).** A fraction `P` of training rows is cut as if the contig began
`d ~ U[0, up + halo)` bp upstream of the start codon, exactly as single-pass inference handles a real contig 5' edge
(`gene_finder/training/augment/edge_truncation.py`). It needs the up + start towers and a position-local upstream
encoder (`--encoder-norm none` or `layernorm`; no GroupNorm / BatchNorm). It acts only in training (the checkpoint
format is unchanged), and each row gets its own cut, also within a stop group. `--edge-seed S` gives the cuts their
own RNG (default: torch's global RNG, seeded by `--seed`).

**Holdout check.** Model selection and its threshold tuning use the last 2 x `--val-genomes` genomes of
`--tune-dir`. The trainer refuses to start if any of those genomes is in the caches' `train_genomes`. The group
cache's stop group ids must be ascending.

Other flags: `--full-cache` / `--group-cache` (defaults `cache/ft_up90st60_det.npz` /
`cache/ft_up90st60_group.npz`, the merged caches of steps 1-2), `--seed` (model init + shuffles; default
unseeded, the stop-group order then uses seed 0),
`--max-cands N` (subsample candidates per phase, cut at a stop-group boundary; smoke runs), `--device` (default
`cuda`). `gene-finder train-two-phase --help` lists every flag.

### 4. Re-ranker and thresholds - `tune-reranker`

```bash
gene-finder tune-reranker --ckpt outputs/my_model.pt      # --n-tune 32 --n-gbm 50, --tune-dir $DGF_TUNE_DIR
```

Per checkpoint this writes:

- `<ckpt>.reranker.pkl` + `<ckpt>.reranker.bin` - the re-ranker, a gradient-boosted model over the features
  `[network score, coding_adapt, gc1, gc2, gc3, loglen]`, trained on `--n-gbm` (default 50)
  genomes before the tune set; the `.bin` is the C++ engine's copy;
- `<ckpt>.thresholds.json` - two length-bin threshold sets tuned on the last `--n-tune` (default 32) genomes of
  `--tune-dir`: `length_threshold_bins` (plain scores) and `length_threshold_bins_gbm` (re-ranked scores), plus the
  `gbm_tuning` record of the tuning rule ([CLI reference](CLI-Reference.md#tune-reranker)).

`--auto-gbm-min-len` (default 100000) must match inference's value; contigs shorter than it are not re-ranked.
`predict` reads both files from next to the checkpoint; `dgf_infer` reads the copies that `deploy` puts in and next
to the engine sidecar ([step 6](#6-engines---deploy)).

### 5. Partial-gene assets - `tune-partial`

```bash
gene-finder tune-partial --ckpt outputs/my_model.pt --train-dir work/ncbi_train_v3 --alphabetical-last \
    --genetic-code 11 --lock-min-len 20000 --precision bf16 \
    --hexamer-table models/genemodel/lean_cl1_edge.partial/v3_hexamer.bin
```

Builds `<ckpt-stem>.partial/` (`v3_bundle.json`, `v3_hexamer.bin`): a hexamer table and three GBMs fitted on genome
fragments cut from the tuning genomes, for `--partial-genes` (see [Partial genes](Partial-Genes.md)).

The shipped bundles were made as above: `--alphabetical-last` (the alphabetically last 16 genomes of the training
directory), the shared hexamer table and bf16 raw scores. `--compare-to <shipped>.partial` compares the new bundle
with a shipped one. By default `tune-partial` instead picks 16 genomes the network did not train on. All flags:
[CLI reference](CLI-Reference.md#tune-partial).

### 6. Engines - `deploy`

```bash
gene-finder deploy --ckpt outputs/my_model.pt --genomes my_genomes/
gene-finder deploy --ckpt outputs/my_model.pt --validate     # also runs the 98-genome F1 check (needs $DGF_EVAL_DIR)
```

Builds, tunes and fidelity-checks the C++/TensorRT engines for this GPU into `outputs/rt_engines/<gpu-key>/<stem>/`,
with the thresholds, re-ranker and partial-gene assets (it needs `<ckpt>.thresholds.json`). `--genomes` names a few
genome FASTAs to time the engines on; `--validate` also scores the engine against their annotations (a `{name}.gff`
per genome). Details: [C++ engine](Cpp-Engine.md#deploying-a-model-on-a-gpu-gene-finder-deploy).

### 7. Evaluate

```bash
gene-finder benchmark-genome --ckpt outputs/my_model.pt --n-eval 98 --n-tune 32      # table 11, Python
E=$(ls outputs/rt_engines/*/my_model/my_model.singlepass.json)
gene-finder benchmark-genome --cpp-sidecar "$E" --rerank
gene-finder benchmark-altcode --dir data/full_table/test/t4 --table 4 --ckpt outputs/my_model.pt --out outputs/t4.json
gene-finder regression --full --models my_model --only f1_98genomes   # reports NEW (no baseline; exits 1): compare with the Model card
```

See [Benchmarking](Benchmarking.md). On one RTX 4080 Laptop GPU the whole recipe takes about 6 hours: about 10 min
for the caches, about 5 h of training (4.3 h focal phase, 50 min listwise phase) and under 20 min each for
`tune-reranker`, `tune-partial` and `deploy`. A retrain should land close to the shipped model's numbers on the
[Model card](Model-Card.md); cache sampling and GPU arithmetic are not bit-reproducible across machines and ORF
backends, so expect small differences.
