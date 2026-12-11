# Model card

The shipped DeepGeneFinder models: what they are for, what they were trained and tested on, how well they do, where
they fail, and which one to pick. Provenance (training commands, tuning records, sha256 of every file):
[Model files and provenance](Model-Files.md).

## Model details

| | |
|---|---|
| Task | Classify candidate open reading frames (ORFs) of a genome or assembly as protein-coding or not, and pick each gene's start codon |
| Input | Nucleotide FASTA (complete genomes, draft assemblies, metagenome contigs) |
| Output | Gene calls (contig, start, stop, strand, score; optional partial-gene code), see [Output formats](Output-Formats.md) |
| Architecture | `GeneModel`, a CNN with two specialist towers: an upstream tower (ribosome-binding-site region, 90 bp) and a start tower (first 60 bp of the ORF), plus codon-position GC and length features. *cl1* in the file names is this 2-tower design. Details: [Model architecture](Model-Architecture.md) |
| Size | 0.63 M parameters (default); 0.01-0.13 M (speed presets) |
| Post-processing | best start per stop codon, a gradient-boosted re-ranker on contigs >= 100 kb, overlap resolution (weighted interval scheduling, 60 bp overlap budget), length-dependent thresholds; optional partial-gene calling |
| Genetic codes | NCBI translation tables 11, 4 and 25, detected automatically ([Genetic codes](Genetic-Codes.md)) |
| Backends | Python / PyTorch (CPU or GPU) and a C++ / CUDA / TensorRT engine, with practically the same calls ([FAQ](FAQ.md#do-python-and-c-give-the-same-output)) |
| Files | `models/genemodel/<name>.pt` plus `<name>.thresholds.json`, `<name>.reranker.{pkl,bin}` and `<name>.partial/` ([Getting the models](Installation.md#getting-the-models)) |
| License of the weights | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (below) |

The code is GPL-3.0-or-later; the weights (the `.pt` checkpoints and their companion files) are a separate work under
CC BY-NC 4.0 ([models/LICENSE.md](../models/LICENSE.md)): they may be used, shared and adapted for non-commercial
purposes (research, teaching), with attribution (cite DeepGeneFinder). Commercial use of the weights requires
written permission from the copyright holders, Asaf Zorea and David Burstein. The code itself may be used under the
GPL, for example with a model you train yourself ([Training](Training.md)).

## Intended use

- Annotating protein-coding genes in **bacterial** genomes and metagenome assemblies (MAGs, contigs), including
  genes cut by a contig end (`--partial-genes`).
- Genomes using NCBI translation table 11 (most bacteria), 4 (Mycoplasma, Spiroplasma and other Mollicutes) or 25
  (Candidate Division SR1, Gracilibacteria).
- High-throughput annotation on a GPU (the C++ engine), or small jobs on a CPU (the Python backend).

## Out of scope

- **Archaea: not trained on.** Every training genome and every evaluation genome in this repository is bacterial
  (checked with the NCBI taxonomy: every genome descends from Bacteria; lists in [Genome sets](Genome-Sets.md)).
  Archaeal genomes run; the benchmarks here do not measure their accuracy (the paper reports an archaeal evaluation).
- **Eukaryotes** (introns, other start signals) and **organelles**: not supported.
- **Phages and plasmids**: they run like any contig; the genetic-code detector gives table 11 to every one of the 340
  RefSeq phage genomes we tested, but no phage-specific accuracy has been measured.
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
Genome lists with accessions: [Genome sets](Genome-Sets.md). Recipe: [Training](Training.md).

## Evaluation

**Protocol.** Genome-level exact match: a call is a true positive only when both its start and its stop equal an
annotated CDS on the same contig and strand. Micro F1 pools all genes; macro F1 averages per genome. The reference
annotation is RefSeq / GenBank, so the numbers measure agreement with that annotation (see limitations).

**Benchmark sets** (species-disjoint from the training genomes; [genome sets](Genome-Sets.md)):

- 98 RefSeq bacterial development genomes (table 11), 392,607 annotated genes; they also guided model and
  post-processing choices;
- 73 RefSeq table-4 test genomes and 2 RefSeq table-25 test genomes;
- CAMI II assemblies and synthetic contig fragments for metagenomes
  ([scoring protocols](Scoring-Protocols.md)).

The paper's independent test set is 100 genomes from 58 genera absent from training (genus-disjoint); its results
are reported in the paper.

### Results of the default model, `lean_cl1_edge`

| benchmark | F1 |
|---|---|
| 98 genomes, F1 micro / macro (default: re-ranker on) | 0.8901 / 0.8952 |
| 98 genomes, re-ranker off (`--no-gbm`) | 0.8836 / 0.8889 |
| table 4, 73 genomes, micro F1 | 0.9174 |
| table 25, 2 genomes, micro F1 | 0.8522 |
| CAMI II gold-standard assembly, species not in training, P2 F1, `--partial-genes` | 0.890 |
| CAMI II MEGAHIT assembly, species not in training, P2 F1, `--partial-genes` | 0.883 |
| 1 kb fragments, P2 F1, `--partial-genes` | 0.909 |

- The 98-genome numbers are what `gene-finder regression --full` checks (C++ engine; Python
  `benchmark-genome --rerank` gives the same values).
- The table-4 / 25 numbers are `gene-finder benchmark-altcode --ckpt models/genemodel/lean_cl1_edge.pt
  --default-bins --precision bf16` (the shipped default length bins, bf16), the setting of the paper. The command's
  defaults (the checkpoint's own length bins, fp16) give 0.9163 / 0.8534. Table 25 has only two test genomes, so
  its numbers are noisy.
- The CAMI II rows (gold standard 64,007 contigs, MEGAHIT 28,123) are scored with P2
  ([Scoring protocols](Scoring-Protocols.md)). The paper reports P1 and P2 on stricter, genus-disjoint subsets of
  the same assemblies, so its CAMI numbers differ.

### Speed

C++ / TensorRT fp16 engine on one NVIDIA RTX 4080 Laptop GPU at 150 W:

- one 2.97 Mbp genome: **60.0 Mbp/s** (`dgf_infer -v` "Total time", model load excluded, re-ranker off); the whole
  process takes about 0.24 s, mostly start-up (CUDA context, engine loading), which `--manifest` / `--serve` pay once;
- CAMI II metagenome sets with `--partial-genes`: gold-standard set (254 Mbp) 5.0 s, MEGAHIT set (311 Mbp) 6.1 s
  (51.2 Mbp/s); 4.8 s / 6.0 s without partial genes
  ([the sets](Scoring-Protocols.md#cami-ii-marine-semi-synthetic-real-genomes-simulated-reads)). The fastest preset,
  `c004w16`, takes 0.5 s on each (621 Mbp/s on MEGAHIT). On a whole genome, `--partial-genes` adds 0-17 ms.
  Protocol: `--genetic-code 11 --no-gbm --partial-genes`, process wall time including start-up, median of three runs
  on an idle machine (32 logical CPUs) after 10 untimed warm-up runs. The paper excludes start-up, so its Mbp/s are
  higher (its Fig. 2a is the [README](../README.md) figure).

Python backend on a CPU: about 9 s for a 1.4 Mbp genome (*Coprothermobacter proteolyticus*, Intel Core i9-14900HX,
32 threads, default settings; 8.8 s process wall time including start-up, GFF3 / TSV / FAA output and the report).
A GPU speeds up the Python backend; for large inputs use the C++ engine.

## Choosing a model

All seven models run on both backends and ship thresholds, a re-ranker and partial-gene assets. They share one
recipe and differ in tower width (`c048` = 48 channels) and window size (`w24` = 24 bp upstream window). The paper's
three faster variants are `c048`, `c016w24` and `c004w16`. The default is in the repository; the six presets are a
separate download ([Getting the models](Installation.md#getting-the-models)).

| model (`models/genemodel/`) | 98-genome F1, micro / macro | table 4 F1 | table 25 F1 | Mbp/s, one genome | speed vs default |
|---|---|---|---|---|---|
| **`lean_cl1_edge.pt`** (default) | **0.8901 / 0.8952** | **0.9174** | **0.8522** | 60.0 | 1.00x |
| `lean_cl1_edge_fast_c048.pt` | 0.8857 / 0.8913 | 0.9141 | 0.8455 | 128.1 | 2.13x |
| `lean_cl1_edge_fast_c032.pt` | 0.8849 / 0.8905 | 0.9128 | 0.8357 | 198.6 | 3.31x |
| `lean_cl1_edge_fast_c016w24.pt` | 0.8752 / 0.8813 | 0.9028 | 0.8151 | 316.5 | 5.27x |
| `lean_cl1_edge_fast_c008w24.pt` | 0.8636 / 0.8703 | 0.8813 | 0.7639 | 479.5 | 7.99x |
| `lean_cl1_edge_fast_c008w12.pt` | 0.8649 / 0.8718 | 0.8821 | 0.7631 | 502.3 | 8.37x |
| `lean_cl1_edge_fast_c004w16.pt` | 0.8522 / 0.8597 | 0.8642 | 0.7260 | 592.7 | 9.88x |

Measured as in the sections above. How each model was made: [Model files](Model-Files.md).

- **Annotation:** use the default.
- **2.1-3.3x faster for half a point of F1:** `c048` or `c032`.
- **Highest throughput:** `c004w16` (about 10x the default); `c008w12` (8x) or `c016w24` (5x) if you want more
  accuracy.
- **`c008w24`** is dominated: `c008w12` is both more accurate and faster. It is shipped for completeness only.

Speed matters only for the C++ engine on large inputs. In the Python backend and for single genomes, start-up and
ORF extraction dominate and the presets save little.

## Citation

See [Citing](../README.md#citing) and [`CITATION.cff`](../CITATION.cff).
