# Benchmarking

This page describes how to measure accuracy and speed. The measured numbers for the shipped models are on the
[Model card](Model-Card.md), the contig protocols on [Scoring protocols](Scoring-Protocols.md), and the end-to-end
reproduction of the published numbers is on [Reproduce](Reproduce.md).

| what | command | data |
|---|---|---|
| genome-level exact-match F1, table 11 | `gene-finder benchmark-genome` | 98 RefSeq development genomes (`$DGF_EVAL_DIR`) |
| genome-level F1, tables 4 / 25 | `gene-finder benchmark-altcode` | held-out table-4 / table-25 genomes |
| contigs and metagenomes (P0 / P1 / P2) | `gene_finder.evaluation.fragment_scoring` (Python module) | genome fragments, CAMI II marine assemblies |
| throughput | `dgf_infer -v` | one genome, assemblies |
| regression against committed baselines | `gene-finder regression` ([Testing](Testing.md#regression-suite)) | all of the above |

The benchmark genome sets are listed by accession in [Genome sets](Genome-Sets.md). The default data
directories (`DGF_EVAL_DIR`, `DGF_TUNE_DIR`, ...) can be set once with environment variables:
[Configuration reference](Configuration-Reference.md#environment-variables). Every command also takes the directory
as a flag.

## Genome F1: `benchmark-genome`

```bash
# A checkpoint through the Python inference core, no re-ranker, thresholds tuned on the tune genomes
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt

# At the checkpoint's shipped thresholds (no re-tuning; --tune-dir is not read)
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt \
    --load-thresholds models/genemodel/lean_cl1_edge.thresholds.json

# Python with the re-ranker at the shipped thresholds (what predict does by default)
gene-finder benchmark-genome --ckpt models/genemodel/lean_cl1_edge.pt --rerank

# A deployed C++ engine with its re-ranker (what dgf_infer does by default)
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
gene-finder benchmark-genome --cpp-sidecar "$E" --rerank
```

The last two give the same F1. Without `--rerank`, the C++ run turns the re-ranker off (`dgf_infer --no-gbm`) and
matches the Python run without it.

Protocol: score every candidate ORF with the same scoring core that `predict` uses, keep the best start per stop,
resolve overlaps with WIS (`--overlap-budget`, default 60 bp), apply length-conditional thresholds tuned on the last
`--n-tune` (default 32) genomes of `--tune-dir` (or loaded with `--load-thresholds`), and count exact matches
(start, stop, strand) against the RefSeq CDS of the same contig. Contigs shorter than 20 kb are not scored, but
their reference genes stay in the ground truth (false negatives for every tool). Micro F1 pools all genes; macro F1
averages the per-genome F1.

**Ground truth.** Every `CDS` line of the genome's GFF (`x.fasta` -> `x.gff` or `x.gff.gz`) is a gene, including
`pseudo=true` CDS and each segment of a multi-segment CDS; most of these can never be an exact-match ORF, so they cap
recall equally for every tool. Every published number, the cache builder and the re-ranker tuner use this definition
(`gene_finder.data.ground_truth.read_gff_genes`); `--gt-exclude-pseudo` and `--gt-merge-segments` change it for
analysis only. A genome without a GFF is skipped with a warning; an empty directory, or one without any GFF, is an
error (exit 2). All flags: [CLI reference](CLI-Reference.md#benchmark-genome).

## Tables 4 / 25: `benchmark-altcode`

```bash
gene-finder benchmark-altcode --dir data/full_table/test/t4 --table 4 --out outputs/t4.json
gene-finder benchmark-altcode --dir data/full_table/test/t25 --table 25 --out outputs/t25.json
```

`--dir` holds `{acc}.fna` + `{acc}.gff` pairs (download the held-out test split with
`scripts/data/full_table/download_full_table.sh data/full_table test`). ORFs are extracted with the table's own stop
set, then a protocol like `benchmark-genome`'s runs (no re-ranker), with Prodigal single mode under the same table as
the reference (`--no-prodigal` skips it). It differs in two points: every contig of at least 200 bp is scored (not
only contigs of 20 kb or more), and the "tuned" numbers use bins cross-tuned in two folds over the test genomes.

Defaults: `--ckpt models/genemodel/lean_cl1_edge.pt`, fp16, and the checkpoint's own `<ckpt>.thresholds.json`
bins. `--default-bins --precision bf16` runs with the shipped default bins in bf16. The values of both settings
for the default model are on the [Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge); the
regression check `altcode_cpp` uses its own protocol (values in `tests/regression/baselines.json`).

`--load-thresholds` takes any thresholds file. `--rows-cache PATH` keeps the scored rows (keyed by checkpoint,
genomes, table, device, precision, minimum lengths and WIS budget), so a re-run skips scoring.
`--per-contig-tuning` (opt-in) cross-tunes the "tuned" bins per contig instead of per genome. Table 25 has only two
RefSeq test genomes, so its numbers are noisy.

## Contigs and metagenomes: P0 / P1 / P2

On contigs, genes cut by a contig end have no exact (start, stop). The three scoring protocols P0, P1 and P2
(`gene_finder/evaluation/fragment_scoring.py`) treat them differently; their definitions are in
[Scoring protocols](Scoring-Protocols.md). DGF without `--partial-genes` is built for P0 / P1;
with `--partial-genes` it is built for P2.

Headline numbers: [Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge); every caller, protocol and
subset: the paper. Inputs and the regression re-check: [Reproduce](Reproduce.md#contigs-and-metagenomes-p0--p1--p2).

## Throughput

**`dgf_infer -v`** prints "Total time": the scoring span, engine load excluded. The published speeds and their
protocol: [Model card](Model-Card.md#speed); how to time them (re-ranker off, the GPU power limit):
[Reproduce](Reproduce.md#speed).

## Avoiding leakage

The 98 development genomes and the table-4/25 test genomes are species-disjoint from the training genomes
([Genome sets](Genome-Sets.md) lists every set). When you build your own benchmark set, keep its organisms
out of training (a separate genome directory for `build-halo-cache --train-dir`).
