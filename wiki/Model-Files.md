# Shipped models (`models/genemodel/`)

How each shipped model was made. What each model is for, its accuracy and speed, how to choose one and its
limitations are on the [Model card](Model-Card.md).

The default model (`lean_cl1_edge` and its companion files) is in the repository; the other models are a separate
download ([Getting the models](Installation.md#getting-the-models)). `models/MANIFEST.sha256` records the
sha256 of every shipped file; check the ones you have with
`(cd models && sha256sum -c --ignore-missing MANIFEST.sha256)`.

## Default: `lean_cl1_edge.pt`

- **Architecture:** 0.63M parameters; the 2-tower single-pass architecture ("cl1": up + start towers, `(1,4,16)`
  encoder, 1-layer start tower, `tower_dim=128`, concat head, no-SE, no-norm + ReLU, up 90 / head 60).
- **Recipe:** the production recipe of [Training](Training.md#production-recipe): `train-two-phase --edge-p 0.15` on
  the table-11 + table-4/25 merged cache.
- **Data:** the 668 table-11 training genomes
  ([`scripts/data/genome_sets/train_684.tsv`](../scripts/data/genome_sets/train_684.tsv)) plus 105 RefSeq
  table-4 and 27 GenBank table-25 genomes (`scripts/data/full_table/full_table_genomes.tsv`), species-disjoint from the
  73 + 2 test genomes.
- **Thresholds + re-ranker** (`lean_cl1_edge.thresholds.json`, `.reranker.{pkl,bin}`): `gene-finder tune-reranker`.
  The `gbm_tuning` record in the thresholds file:
  `auto_gbm_min_len 100000, min_contig 20000, n_tune 32, n_gbm 50, tune_dir ncbi_train_v3`.
  The tune genomes are the last 32 of `ncbi_train_v3`; 16 of them are training genomes.
- **Partial-gene bundle** (`lean_cl1_edge.partial/`: `v3_bundle.json` and `v3_hexamer.bin`, read at run time, plus
  `verify_trees.json`, a record of the fitted trees that nothing reads):
  `gene-finder tune-partial --alphabetical-last --genetic-code 11 --lock-min-len 20000`, reusing the production
  hexamer table (150 training genomes, model-independent).
  - Tuning genomes: the alphabetically last 16 of `ncbi_train_v3` (Variovorax paradoxus ... Zymobacter palmae), with
    4 genome folds.
  - Tuned parameters: `tp5 0.5, s5 1.5, dc 0.0, tp3 0.4, use_p3 true, s53 0.5, t53 0.3, lock_min_len 20000`.
  - Out-of-fold AUCs on the tuning set: 5'-open 0.994, 3'-open 0.986.

## Speed presets

The speed presets `lean_cl1_edge_fast_<size>.pt` are the `lean_cl1_edge` recipe at a smaller tower width / window
(dimensions and parameter counts: [Model architecture](Model-Architecture.md#shipped-models)). Each ships GBM-tuned
thresholds, a re-ranker and a partial-gene bundle (`<name>.partial/`).

- **Partial genes:** `gene-finder tune-partial --alphabetical-last --genetic-code 11 --lock-min-len 20000` per preset
  (the production hexamer table, shared by all presets).
