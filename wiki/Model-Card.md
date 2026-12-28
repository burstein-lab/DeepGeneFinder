# Model card

The shipped DeepGeneFinder models: what they are for, what they were trained and tested on, how well they do, where
they fail, and which one to pick. Provenance (training commands, tuning records, sha256 of every file):
[below](#provenance).

## Model details

| | |
|---|---|
| Task | Classify candidate open reading frames (ORFs) of a genome or assembly as protein-coding or not, and pick each gene's start codon |
| Input | Nucleotide FASTA (complete genomes, draft assemblies, metagenome contigs) |
| Output | Gene calls (contig, start, stop, strand, score; optional partial-gene code), see [Output formats](Output-Formats.md) |
| Architecture | `GeneModel`, a CNN with two specialist towers: an upstream tower (ribosome-binding-site region, 90 bp) and a start tower (first 60 bp of the ORF), plus codon-position GC and length features. *cl1* in the file names is this 2-tower design. Details: [How it works](How-It-Works.md#the-network-genemodel) |
| Size | 0.63 M parameters (default); 0.01-0.13 M (speed presets) |
| Post-processing | best start per stop codon, a gradient-boosted re-ranker on contigs >= 100 kb, overlap resolution (weighted interval scheduling, 60 bp overlap budget), length-dependent thresholds; optional partial-gene calling |
| Genetic codes | NCBI translation tables 11, 4, 15 and 25, detected automatically ([Genetic codes](Genetic-Codes.md)) |
| Backends | Python / PyTorch (CPU or GPU) and a C++ / CUDA / TensorRT engine, with practically the same calls ([FAQ](FAQ.md#do-python-and-c-give-the-same-output)) |
| Files | `models/genemodel/<name>.pt` plus `<name>.thresholds.json`, `<name>.reranker.bin` and `<name>.partial/` ([Getting the models](Installation.md#getting-the-models)) |
| License of the weights | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (below) |

The code is GPL-3.0-or-later; the weights (the `.pt` checkpoints and their companion files) are a separate work under
CC BY-NC 4.0 ([models/LICENSE.md](../models/LICENSE.md)): they may be used, shared and adapted for non-commercial
purposes (research, teaching), with attribution (cite DeepGeneFinder). Commercial use of the weights requires
written permission from the copyright holders, Asaf Zorea and David Burstein. The code itself may be used under the
GPL, for example with a model you train yourself ([Training](Training.md)).

## Intended use

- Annotating protein-coding genes in **bacterial** genomes and metagenome assemblies (MAGs, contigs), including
  genes cut by a contig end (partial genes, on by default).
- Genomes using NCBI translation table 11 (most bacteria), 4 (Mycoplasma, Spiroplasma and other Mollicutes) or 25
  (Candidate Division SR1, Gracilibacteria).
- High-throughput annotation on a GPU (the C++ engine), or small jobs on a CPU (the Python backend).

## Out of scope

- **Archaea: not trained on.** Every training genome and every evaluation genome in this repository is bacterial
  (checked with the NCBI taxonomy: every genome descends from Bacteria; lists in [Reproduce](Reproduce.md#data)).
  Archaeal genomes run; the benchmarks here do not measure their accuracy (the paper reports an archaeal evaluation).
- **Eukaryotes** (introns, other start signals) and **organelles**: not supported.
- **Phages and plasmids**: they run like any contig; the genetic-code detector gives table 11 to every one of the 340
  RefSeq phage genomes we tested. Phages on table 15 (TAG = Gln) were not in the training data, and their calls have not been
  checked against curated genes.
- **RNA genes, pseudogenes, frameshifts, selenocysteine / pyrrolysine recoding, non-ATG/GTG/TTG starts**: not
  modeled. A frameshifted gene is called as one or two ORFs or missed.
- Genes shorter than 90 bp, and genes longer than 100,000 bp unless the maximum is raised (`--orf-max`, C++
  `-M`; also with partial genes). No training gene was longer than about 92 kb, so giant genes are untested.

## Training data

| set | genomes | source | use |
|---|---|---|---|
| table 11 | 668 | complete RefSeq bacterial genomes, taxonomically diverse | network training |
| table 4 | 105 | RefSeq Mollicutes | network training |
| table 25 | 27 | GenBank metagenome-assembled genomes (Gracilibacteria / SR1) | network training |
| re-ranker training | 50 | from the 668 above | re-ranker |
| threshold tuning | 32 | 16 of the 668 plus 16 more table-11 genomes | length thresholds |
| partial-gene tuning | 16 | the 16 table-11 genomes the network never saw | partial-gene classifiers |

Labels are the RefSeq (NCBI PGAP) or GenBank CDS annotations: an ORF is positive when its start and stop match an
annotated CDS. Training adds contig-edge truncation augmentation, so genes near a contig end are seen during training.
Genome lists with accessions: [Reproduce](Reproduce.md#data). Recipe: [Training](Training.md).

## Evaluation

**Protocol.** Genome-level exact match: a call is a true positive only when both its start and its stop equal an
annotated CDS on the same contig and strand. Micro F1 pools all genes; macro F1 averages per genome. The reference
annotation is RefSeq / GenBank, so the numbers measure agreement with that annotation (see limitations).

**Benchmark sets** (species-disjoint from the training genomes; [genome sets](Reproduce.md#data)):

- 98 RefSeq bacterial development genomes (table 11), 392,607 annotated genes; they also guided model and
  post-processing choices;
- 73 RefSeq table-4 test genomes and 2 RefSeq table-25 test genomes;
- CAMI II assemblies and synthetic contig fragments for metagenomes
  ([scoring protocols](Reproduce.md#scoring-calls-on-contigs-p0-p1-p2)).

The paper's independent test set is 100 genomes from 58 genera absent from training (genus-disjoint): exact-match
F1 0.884 for the default model; the other results on it are in the paper.

### Results of the default model, `lean_cl1_edge`

| benchmark | F1 |
|---|---|
| 98 genomes, F1 micro / macro (default: re-ranker on) | 0.8901 / 0.8952 |
| 98 genomes, re-ranker off (`--no-gbm`) | 0.8836 / 0.8889 |
| table 4, 73 genomes, micro F1 | 0.9174 |
| table 25, 2 genomes, micro F1 | 0.8522 |
| CAMI II gold-standard assembly, genera not in training, P2 F1, `--partial-genes` | 0.881 |
| CAMI II MEGAHIT assembly, genera not in training, P2 F1, `--partial-genes` | 0.878 |

- The 98-genome numbers are what `gene-finder regression --full` checks (C++ engine; Python
  `benchmark-genome --rerank` gives the same values).
- The table-4 / 25 numbers are `gene-finder benchmark-altcode --default-bins --precision bf16` (the shipped default
  length bins, bf16; [Reproduce](Reproduce.md#tables-4--25)), the setting of the paper. The command's
  defaults (the checkpoint's own length bins, fp16) give 0.9163 / 0.8534. Table 25 has only two test genomes, so
  its numbers are noisy.
- The CAMI II rows are the paper's: contigs of genera absent from training, scored with P2, which also counts genes
  cut by a contig edge ([Reproduce](Reproduce.md#scoring-calls-on-contigs-p0-p1-p2)).

### Speed

C++ / TensorRT fp16 engine on one NVIDIA RTX 4080 Laptop GPU:

- CAMI II assemblies with `--partial-genes`: the MEGAHIT assembly (311 Mbp) in 6.1 s with the default model,
  52.7 Mbp/s without the start-up of 0.16-0.18 s per process; 0.5 s and 903 Mbp/s with `c004w16`. The
  gold-standard assembly (254 Mbp) in 5.0 s and 0.5 s.
- One 2.97 Mbp genome: 60.0 Mbp/s with the default model (re-ranker off); the whole process takes about 0.24 s,
  mostly start-up, which `--manifest` / `--serve` pay once. `--partial-genes` adds 0-17 ms per genome.

Protocol and power settings: [Reproduce](Reproduce.md#speed).

Python backend on a CPU: about 9 s for a 1.4 Mbp genome (*Coprothermobacter proteolyticus*, Intel Core i9-14900HX,
32 threads, default settings; 8.8 s wall time for the whole process, start-up and output files included).
A GPU speeds up the Python backend; for large inputs use the C++ engine.

## Choosing a model

All seven models run on both backends and ship thresholds, a re-ranker and partial-gene assets. They share one recipe
and differ in tower width (`c048` = 48 channels) and window size (`w24` = 24 bp upstream window). All seven are in
the PyPI package (a clone fetches the presets from [Zenodo](Installation.md#getting-the-models) on first use); pick
one by name with `--model` (`predict --model c016w24`, `deploy --model c016w24`; the full name also works).

| `--model` | F1, genomes | F1, metagenome | Mbp/s, metagenome |
|---|---|---|---|
| `lean_cl1_edge` (default) | 0.884 | 0.878 | 52.7 |
| `c048` | 0.881 | 0.874 | 124.0 |
| `c016w24` | 0.871 | 0.861 | 341.5 |
| `c004w16` | 0.853 | 0.837 | 903.0 |

The paper's results: exact-match F1 on 100 RefSeq genomes from genera absent from training; F1 (`--partial-genes`,
genes cut by a contig edge included) on CAMI II MEGAHIT contigs from such genera, and throughput on the whole 311 Mbp
assembly, start-up excluded, on one RTX 4080 Laptop GPU. `c032`, `c008w24` and `c008w12` are shipped too; the paper
does not evaluate them.

How each model was made: [Provenance](#provenance).

- **Annotation:** use the default.
- **Large inputs on a GPU:** `c048` is 2.4x faster for 0.003-0.004 F1; `c016w24` (6.5x) and `c004w16` (17x) trade
  more accuracy for speed.

Speed matters only for the C++ engine on large inputs. In the Python backend and for single genomes, start-up and
ORF extraction dominate and the presets save little.

## Provenance

How each shipped model was made. `models/MANIFEST.sha256` records the sha256 of every shipped file
([Getting the models](Installation.md#getting-the-models)).

### Default: `lean_cl1_edge.pt`

- **Architecture:** 0.63M parameters; the 2-tower single-pass architecture ("cl1": up + start towers, `(1,4,16)`
  encoder, 1-layer start tower, `tower_dim=128`, concat head, no-SE, no-norm + ReLU, up 90 / head 60).
- **Recipe:** the production recipe of [Training](Training.md#production-recipe): `train-two-phase --edge-p 0.15` on
  the table-11 + table-4/25 merged cache.
- **Data:** the 668 table-11 training genomes
  ([`scripts/data/genome_sets/train_684.tsv`](../scripts/data/genome_sets/train_684.tsv)) plus 105 RefSeq
  table-4 and 27 GenBank table-25 genomes (`scripts/data/full_table/full_table_genomes.tsv`), species-disjoint from the
  73 + 2 test genomes.
- **Thresholds + re-ranker** (`lean_cl1_edge.thresholds.json`, `.reranker.bin`): `gene-finder tune-reranker`.
  The `gbm_tuning` record in the thresholds file:
  `auto_gbm_min_len 100000, min_contig 20000, n_tune 32, n_gbm 50, tune_dir ncbi_train_v3`.
  The tune genomes are the last 32 of `ncbi_train_v3`; 16 of them are training genomes.
- **Partial-gene bundle** (`lean_cl1_edge.partial/`: `v3_bundle.json` and `v3_hexamer.bin`, read at run time, plus
  `verify_trees.json`, a record of the fitted trees):
  `gene-finder tune-partial --alphabetical-last --genetic-code 11 --lock-min-len 20000 --precision bf16
  --hexamer-table <the production v3_hexamer.bin>`, reusing the production hexamer table (150 training genomes,
  model-independent).
  - Tuning genomes: the alphabetically last 16 of `ncbi_train_v3` (Variovorax paradoxus ... Zymobacter palmae), with
    4 genome folds.
  - Tuned parameters: `tp5 0.5, s5 1.5, dc 0.0, tp3 0.4, use_p3 true, s53 0.5, t53 0.3, lock_min_len 20000`.
  - Out-of-fold AUCs on the tuning set: 5'-open 0.994, 3'-open 0.986.

### Speed presets

The speed presets `lean_cl1_edge_fast_<size>.pt` are the `lean_cl1_edge` recipe at a smaller tower width / window
(dimensions and parameter counts below). Each ships GBM-tuned thresholds, a re-ranker and a partial-gene bundle
(`<name>.partial/`).

- **Partial genes:** `gene-finder tune-partial --alphabetical-last --genetic-code 11 --lock-min-len 20000 --precision
  bf16 --hexamer-table <the production v3_hexamer.bin>` per preset (the production hexamer table, shared by all
  presets).

The seven models differ only in these dimensions:

| model | `tower_dim` | `upstream_bp` / `orf_head_bp` | `pool_heads` | params |
|---|---|---|---|---|
| `lean_cl1_edge.pt` (default) | 128 | 90 / 60 | 8 | 631,650 |
| `lean_cl1_edge_fast_c048.pt` | 48 | 90 / 60 | 8 | 127,010 |
| `lean_cl1_edge_fast_c032.pt` | 32 | 90 / 60 | 8 | 72,162 |
| `lean_cl1_edge_fast_c016w24.pt` | 16 | 24 / 16 | 8 | 31,394 |
| `lean_cl1_edge_fast_c008w24.pt` | 8 | 24 / 16 | 8 | 18,050 |
| `lean_cl1_edge_fast_c008w12.pt` | 8 | 12 / 8 | 8 | 17,930 |
| `lean_cl1_edge_fast_c004w16.pt` | 4 | 16 / 8 | 4 | 12,606 |

### Files of a model

Files next to a checkpoint `<stem>.pt` that inference picks up automatically:

| file | written by | content |
|---|---|---|
| `<stem>.thresholds.json` | `tune-reranker` (or `benchmark-genome --save-thresholds`) | `len_edges` (`[0, 150, 240, 360, 600, 1e9]`), `length_threshold_bins` (plain scores), `n_tune`, `length_threshold_bins_gbm` (re-ranked scores) and `gbm_tuning` (`auto_gbm_min_len`, `min_contig`, `n_tune`, `n_gbm`, `tune_dir`; `overlaps_training` when recorded) |
| `<stem>.reranker.bin` | `tune-reranker` | the coding-potential GBM as flat trees: what the C++ engine and Python load |
| `<stem>.partial/` | `tune-partial` | partial-gene assets: `v3_bundle.json`, `v3_hexamer.bin` |

## Citation

See [Citing](../README.md#citing) and [`CITATION.cff`](../CITATION.cff).
