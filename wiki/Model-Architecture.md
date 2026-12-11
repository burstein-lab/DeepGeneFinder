# Model architecture

## Overview

There is one model class, **`GeneModel`** (`gene_finder/model.py`, registered as `"GeneModel"`): a CNN-MLP binary
classifier over candidate ORFs. Two towers read the nucleotide context at the ORF start: `up`, a single-pass
non-coding encoder over the contig upstream of the start codon (encoded once per contig; each ORF's window is sliced
from that map), and `start`, a frame-locked coding encoder over the first codons of the ORF. Attention pools reduce
each tower to a vector, and an MLP turns the pooled vectors (plus optional codon features) into two logits
(non-coding / coding).

Checkpoints store the [parameters](#genemodel-parameters) under `config.model.params` with
`config.model.name = "GeneModel"`; `gene_finder.inference.checkpoint_loader.load_model` rebuilds the model from them
(`GeneModel.from_checkpoint`, strict load).

## The shipped architecture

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

`lean_cl1_edge` uses the [constructor defaults](#genemodel-parameters) with `prior_positive_rate=0.02` (halo 64;
631,650 parameters).

### Shipped models

All seven are trained with the same recipe ([Training](Training.md)) and differ only in the columns below.
Accuracy and speed of each: [Model card](Model-Card.md).

| model | `tower_dim` | `upstream_bp` / `orf_head_bp` | `pool_heads` | params |
|---|---|---|---|---|
| `lean_cl1_edge.pt` (default) | 128 | 90 / 60 | 8 | 631,650 |
| `lean_cl1_edge_fast_c048.pt` | 48 | 90 / 60 | 8 | 127,010 |
| `lean_cl1_edge_fast_c032.pt` | 32 | 90 / 60 | 8 | 72,162 |
| `lean_cl1_edge_fast_c016w24.pt` | 16 | 24 / 16 | 8 | 31,394 |
| `lean_cl1_edge_fast_c008w24.pt` | 8 | 24 / 16 | 8 | 18,050 |
| `lean_cl1_edge_fast_c008w12.pt` | 8 | 12 / 8 | 8 | 17,930 |
| `lean_cl1_edge_fast_c004w16.pt` | 4 | 16 / 8 | 4 | 12,606 |

## Sequence encoding (k=1)

Both backends use the same single-nucleotide tokens (`bioenc`, `VOCAB_SIZE = bioenc.vocab_size(k=1) = 6`;
constants in `gene_finder/preprocess/sequence_encoder.py`, C++ `NucleotideEncoder`):

| token | id |
|---|---|
| PAD | 0 |
| N / any other byte | 1 |
| A | 2 |
| C | 3 |
| G | 4 |
| T | 5 |

`nn.Embedding(6, embedding_dim, padding_idx=0)`; PAD positions are masked out of the attention pools. This mapping
is a hard invariant between Python and C++ (`gene_finder_cpp/tests/test_cpp_python_comparison.py`).

## Context windows

| tower | window | encoder | biological role |
|---|---|---|---|
| `up` | `upstream_bp` before the start codon | non-coding (dilated, `k=7`) | promoter, RBS |
| `start` | first `orf_head_bp` of the ORF | coding (stride-3, `k=3`) | N-terminus codons, start context |

Windows are taken on the ORF's own strand (reverse-strand ORFs from the reverse complement). The geometry is in
`gene_finder/inference/single_pass.py` and `gene_finder/preprocess/candidate_windows.py` (training caches), mirrored
by the C++ single-pass scorer; the window sizes are stored in the checkpoint so training and inference agree.
`BoundaryPositionalEncoding` adds a learnable encoding measured from the ORF boundary (right-aligned for `up`,
left-aligned for `start`).

## Tower internals

**Upstream tower** (`LocalNonCodingEncoder`): position-local residual dilated convolutions (`_LocalConvBlock`: conv ->
optional norm (`encoder_norm`: `none` / `layernorm` / `batchnorm`) -> activation -> dropout, + residual) with "same"
padding and no SE. Because every output position depends only on a fixed neighborhood, a whole contig can be encoded
once and the per-ORF upstream window sliced out. The **halo** is the extra context each side needs so the kept region is
free of padding effects: `required_halo(kernel, dilations)` = ceil(receptive field / 2) rounded up to a multiple of 8 (64
for `(1,4,16)` with `k=7`). Training windows are therefore `upstream_bp + 2*halo` wide (built by `build-halo-cache`);
the model refuses windows of any other width.

**Start tower** (`CodingRegionEncoder`): the first block has kernel 3 and stride 3 (one output per codon, so
the reading frame is locked), the remaining `coding_layers - 1` blocks kernel 3 stride 1; left-aligned padding;
normalization `coding_norm` (`none`, or `groupnorm`); optional SE (`use_se`, `se_reduction`; off in the shipped
models).

**Attention pooling** (`AttentionPooling`): a linear layer gives `pool_heads` attention logits per position;
padding positions get `-inf`; softmax over positions; each head's weighted sum is concatenated and projected back
to `tower_dim` (`head_proj`).

**Head.** The pooled tower vectors are concatenated (`tower_dim x n_towers`). With `n_features > 0` a
`Linear(n_features -> 32)` + activation of the codon features is appended. The classifier is
`LayerNorm -> Linear(-> classifier_hidden_dim) -> act -> Dropout -> Linear(-> hidden/2) -> act -> Dropout -> Linear(-> 2)`;
`prior_positive_rate` initializes the output bias to the log prior.

## `GeneModel` parameters

Constructor defaults (`gene_finder/model.py`) are the shape of the shipped default `lean_cl1_edge`; a checkpoint's
`config.model.params` is what counts when it is loaded, and `train-two-phase` passes its own values (see
[Training](Training.md)).

| parameter | default | description |
|---|---|---|
| `towers` | `("up","start")` | active towers |
| `embedding_dim` | 64 | token embedding width |
| `tower_dim` | 128 | tower channel width `C` (also the pooled vector width) |
| `classifier_hidden_dim` | 96 | first MLP hidden width (second = half) |
| `dropout` | 0.15 | dropout in towers and MLP |
| `n_features` | 4 | codon-feature count (0 or 4) |
| `head_type` | `concat` | recorded in checkpoints; the only supported value |
| `single_pass` | True | recorded in checkpoints; the only supported value |
| `non_coding_dilations` | `(1,4,16)` | one upstream-tower block per dilation |
| `coding_layers` | 1 | start-tower depth |
| `non_coding_kernel` | 7 | upstream-tower kernel size (the start tower's is 3) |
| `encoder_norm` | `none` | upstream-tower norm: `none` / `layernorm` / `batchnorm` |
| `coding_norm` | `none` | start-tower norm: `none` / `groupnorm` |
| `activation` | `relu` | `relu` / `silu` |
| `norm_num_groups` | 8 | GroupNorm groups |
| `upstream_bp` / `orf_head_bp` | 90 / 60 | window lengths |
| `use_se` / `se_reduction` | False / 4 | squeeze-and-excitation in the start tower |
| `pool_heads` | 8 | attention-pool heads |
| `prior_positive_rate` | None | output-bias prior (0.02 in the shipped models) |
| `halo` | None | single-pass halo; `None` = `required_halo(...)` |

The loader rejects unknown parameter keys.

## From scores to genes

`GeneModel` only scores candidates. The rest of the pipeline: [Python inference](Inference-Python.md#pipeline),
[Post-processing](Post-Processing.md). Edge-truncation augmentation, which teaches the model contigs that start
close to a gene: [Training](Training.md#3-train---train-two-phase). Adding a model class:
[Development](Development.md#adding-a-model-architecture).
