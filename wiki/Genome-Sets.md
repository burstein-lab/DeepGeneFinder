# Genome sets

Accession lists of the genome sets behind the shipped models and the published benchmarks. The genomes themselves
are not in the repository; download them with the commands below, or unzip the copies used here (Download).

| file | genomes | what it is |
|---|---|---|
| [`eval_98.tsv`](../scripts/data/genome_sets/eval_98.tsv) / [`eval_98.json`](../scripts/data/genome_sets/eval_98.json) | 98 | table-11 development genomes (`$DGF_EVAL_DIR`), species-disjoint from the training genomes: every 98-genome F1 |
| [`train_684.tsv`](../scripts/data/genome_sets/train_684.tsv) / [`train_684.json`](../scripts/data/genome_sets/train_684.json) | 684 | table-11 training and tuning genomes (`$DGF_TRAIN_DIR` / `$DGF_TUNE_DIR`) |
| [`full_table_genomes.tsv`](../scripts/data/full_table/full_table_genomes.tsv) | 132 + 75 | table-4 / table-25 genomes: 105 + 27 for training, 73 + 2 test genomes for `benchmark-altcode` |

The TSVs give, per genome, the file-name stem the tools use (`<name>.fasta` + `<name>.gff`), the NCBI assembly
accession (read from each GFF's `#!genome-build-accession` header), the organism (from the FASTA header) and the
md5 of the FASTA and GFF files that were used. Every genome has an accession. The JSON files hold the same genomes
in the catalog format of `scripts/data/download_ncbi_ground_truth.py`.

## Roles in `train_684.tsv`

The tools take the genomes of the training directory in sorted file-name order (the `index` column):

| role | genomes | used by |
|---|---|---|
| `train` | first 668 (index 0-667) | `build-halo-cache --n-genomes 668`: the network's training data |
| `gbm` | 50 (index 602-651) | `tune-reranker --n-gbm 50`: re-ranker training (the 50 before the tune set) |
| `tune` | last 32 (index 652-683) | `benchmark-genome` / `tune-reranker --n-tune 32`: length-threshold tuning |
| `partial_tune` | last 16 (index 668-683) | `tune-partial --alphabetical-last`: partial-gene assets |

The roles overlap, as they did for the shipped models: all 50 `gbm` genomes and 16 of the 32 `tune` genomes are
also training genomes; only the last 16 genomes (`tune,partial_tune`) were never seen by the network. The 98
development genomes and the 75 table-4/25 test genomes are disjoint from all of these.

## Scope

All genomes are bacterial: the species taxon of every genome descends from Bacteria in the NCBI taxonomy. DGF is
therefore not trained on archaea, and these benchmarks do not cover them ([Model card](Model-Card.md#out-of-scope)).

## Download

The download commands, and the Zenodo copy of the files used here: [Reproduce](Reproduce.md#data). The download
script writes `<name>.fasta` + `<name>.gff`, the layout every tool reads. NCBI re-annotates RefSeq assemblies from
time to time, so a fresh download can differ from the files used here. The script checks every file against the
md5 columns of the list's `.tsv` (with `--organisms-json scripts/data/genome_sets/*.json`, or
`--verify-md5 <tsv>`), lists any mismatch and exits with status 1. A re-annotated GFF changes the ground truth and
can move F1 slightly.

The contig and metagenome sets (genome fragments, CAMI II assemblies) are study data, not in this repository. The
runtime genome is a single NCBI download. Both are described in [Reproduce](Reproduce.md).
