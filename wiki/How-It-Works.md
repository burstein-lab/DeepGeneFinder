# How it works

How DeepGeneFinder turns a FASTA file into gene calls: the pipeline, the network, the post-processing and the
re-ranker. Both backends run the same steps. The genetic-code detector is on
[Genetic codes](Genetic-Codes.md), the partial-gene calls on
[Metagenomes and partial genes](Partial-Genes.md).

## Pipeline

```text
FASTA -> genetic code (detected: 11 / 4 / 15 / 25) -> ORFs (90-100000 bp, both strands)
      -> single-pass network scoring -> per-stop argmax (best start per stop codon)
      -> re-ranker (contigs >= 100 kb) -> WIS overlap resolution (60 bp budget)
      -> length-bin thresholds -> partial genes -> writers (+ report.html with --report)
```

Every step is on by default (`--no-partial-genes` turns partial genes off), and each uses the checkpoint's tuned
settings: the thresholds from `<ckpt>.thresholds.json`, the re-ranker from `<ckpt>.reranker.bin`, the partial-gene
assets from `<ckpt stem>.partial/`. The C++ engine runs the same steps in the same order.

## The network: `GeneModel`

The network, **`GeneModel`**, is a CNN-MLP binary classifier over candidate ORFs. Two towers read the nucleotide
context at the ORF start: `up`, a single-pass non-coding encoder over the contig upstream of the start codon (encoded
once per contig; each ORF's window is sliced from that map), and `start`, a frame-locked coding encoder over the
first codons of the ORF. Attention pools reduce
each tower to a vector, and an MLP turns the pooled vectors (plus optional codon features) into two logits
(non-coding / coding).

### The shipped architecture

The default model, `models/genemodel/lean_cl1_edge.pt`, and its six speed presets share one shape, the 2-tower
single-pass architecture (internally *cl1*, hence the file names):

```text
            contig (both strands, encoded once per segment)          per candidate ORF
                           |                                                |
                +----------v----------+                         +-----------v----------+
                | Embedding(6 -> 64)  |                         | start window (60 bp) |
                | LocalNonCodingEncoder|                        | Embedding(6 -> 64)   |
                | 3 dilated convs     |                         | CodingRegionEncoder  |
                | k=7, d=(1,4,16)     |                         | 1 conv, k=3 stride 3 |
                | no norm, ReLU,      |                         | (frame-locked),      |
                | residual            |                         | no norm, ReLU, no SE |
                +----------+----------+                         +-----------+----------+
          slice the 90 bp upstream of each start                            |
                +----------v----------+                         +-----------v----------+
                | BoundaryPosEncoding |                         | BoundaryPosEncoding  |
                | AttentionPooling    |                         | AttentionPooling     |
                | (8 heads) -> 128    |                         | (8 heads) -> 128     |
                +----------+----------+                         +-----------+----------+
                           +--------------+----------------------------------+
                                          |   + Linear(4 -> 32) + ReLU over [GC1, GC2, GC3, log len]
                                          v
                         concat (128 + 128 + 32 = 288)
                         LayerNorm -> Linear(288->96) -> ReLU -> Dropout
                         -> Linear(96->48) -> ReLU -> Dropout -> Linear(48->2)
                                          v
                                    logits [B, 2]
```

`lean_cl1_edge` has 631,650 parameters.

### Context windows

| tower | window | encoder | biological role |
|---|---|---|---|
| `up` | `upstream_bp` before the start codon | non-coding (dilated, `k=7`) | promoter, RBS |
| `start` | first `orf_head_bp` of the ORF | coding (stride-3, `k=3`) | N-terminus codons, start context |

Windows are taken on the ORF's own strand (reverse-strand ORFs from the reverse complement), and their sizes are
stored in the checkpoint. The upstream tower is encoded once per contig and each window sliced out of that map.

## Post-processing

How the scored candidates become gene calls, in both backends (`gene-finder predict` and `dgf_infer`). Everything
here is **on by default**; the defaults are the configuration every published F1 is measured with.

| step | what |
|---|---|
| 1 | per-stop argmax: keep the best-scoring start of each (contig, strand, stop) |
| 2 | re-ranker (contigs >= 100 kb only; see [below](#the-re-ranker)) |
| 3 | **genome-wide WIS** over the survivors: weight `score x length`, overlap budget **60 bp**, cross-strand |
| 4 | **length-conditional thresholds** on the WIS survivors |
| 5 | partial genes at contig edges ([Metagenomes and partial genes](Partial-Genes.md)) |

WIS runs before the threshold: it lays out the full argmax-survivor set, then the per-length cutoff trims weak calls
from that layout. The thresholds are tuned in this order (`benchmark-genome` / `tune-reranker` tune on WIS
survivors), so production reproduces the reported F1.

### WIS

Maximum-weight set of calls per contig such that two kept calls overlap by at most 60 bp, which keeps genuinely
overlapping operon genes. Calls on both strands compete.

### Length thresholds

A list of `[max_length, threshold]` bins, the last one `null` (catch-all). A call is kept when its score is >= the
threshold of its length bin. The bins in use are the checkpoint's own: `predict` loads `<ckpt>.thresholds.json`
(written by `tune-reranker`) and `dgf_infer` reads them from the engine sidecar (`gene-finder deploy` copies them).
Two sets are stored: `length_threshold_bins` for calls the re-ranker did not touch and `length_threshold_bins_gbm`
for re-ranked calls (contigs >= 100 kb).

A single scalar threshold replaces the bins: Python `--threshold F` (an error together with a config that turns
the length bins on);
`dgf_infer -t F`, which implies `--no-length-threshold` and is an error together with `--length-threshold`.

### When to turn it off

- Comparing against a tool or protocol without these steps: keep both sides symmetric.
- Studying raw score calibration: `--threshold 0` (`dgf_infer -t 0`) replaces the bins and keeps every WIS
  survivor, exposing the scores the bins hide.

## The re-ranker

The re-ranker is a small gradient-boosted tree model (GBM) that rescores the network's surviving ORF candidates using
six cheap per-candidate features, the important one being a **genome-adapted hexamer coding potential**:
whole-ORF interior evidence that GeneModel's boundary towers structurally cannot see. It is on by default
whenever a `<ckpt>.reranker.bin` companion file sits next to the checkpoint.

### Where it sits

Only the per-stop **argmax survivors** are rescored - one candidate per stop coordinate, so ~1 row per
potential gene rather than the full enumeration. The GBM-tuned length thresholds gate the contigs the re-ranker
re-scored, the plain ones the contigs it skipped (contigs < 100 kb keep the network score). It never touches
start selection: the argmax within a stop group is still GeneModel's call, so every gain is in gene
**detection**, not start accuracy.

### What the GBM is

A gradient-boosted tree classifier (400 trees of depth 4) trained to predict an exact (start, stop, strand) match
with the RefSeq annotation. Its probability replaces the network's score for the threshold and WIS stages. It
ships as `<ckpt>.reranker.bin`; its thresholds are in `<ckpt>.thresholds.json`.

### The six features

| # | feature | what it contributes |
|---|---|---|
| 0 | network score | the boundary towers' evidence; the GBM corrects it |
| 1 | genome-adapted coding potential | whole-ORF hexamer signal ([below](#feature-1-genome-adapted-coding-potential)), the key one |
| 2-4 | GC at codon positions 1, 2, 3 | GC fraction at each codon position across the ORF |
| 5 | log length | length-conditional decision boundaries |

Features 1-5 are sequence statistics, so the whole stage is cheap.

### Feature 1: genome-adapted coding potential

An in-frame hexamer (dicodon) log-likelihood ratio, trained per contig from the sequence alone: the frequencies of
the 4096 hexamers in the codon register of long ORFs (>= 900 bp, almost all real genes) against those over the whole
contig. A candidate's feature is the mean of this table over its own in-frame hexamers. With fewer than 1000 hexamers
from long ORFs the table is all zero and the feature goes silent (the flat-table guard).

### Training and tuning data

`gene-finder tune-reranker --ckpt outputs/my_model.pt` does both stages per checkpoint, taking genomes from the
tail of `--tune-dir` (default `$DGF_TUNE_DIR`): the GBM fit on `--n-reranker 50` genomes, then the length-threshold
tuning of both threshold sets on the last `--n-tune 32`. Which genomes these are, and their overlap with the
network's training genomes: [Reproduce](Reproduce.md#roles-in-train_684tsv).

**Caveat.** The GBM-fit genomes are training genomes of the network, whose scores are optimistic there: a
train/serve calibration mismatch, not evaluation leakage. F1 with and without the re-ranker:
[Model card](Model-Card.md).

### Where it fails: metagenomic fragments

On fragmented genomes the re-ranker lowers F1 at mid contig lengths (about 2-20 kb), because such a fragment has
enough long ORFs to clear the flat-table guard but too few to estimate 4096 bins reliably. On 1 kb fragments the guard
keeps it silent, and at >= 100 kb it is neutral to positive. This is why the re-ranker is **adaptive**: by default both backends run it only on contigs >= 100 kb (`--reranker-min-len` in
`predict`), so fragmented metagenomic input keeps the network score with no flag. `gene-finder predict --reranker off` /
`dgf_infer --no-gbm` turn it off on every contig and fall back to the base (no-GBM) length thresholds.
