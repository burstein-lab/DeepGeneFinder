# Metagenomes, short contigs and partial genes

For a metagenome assembly, a MAG or any input with short contigs, run the defaults, on both backends:

```bash
gene-finder predict contigs.fasta --out-format gff3,faa -o results/
```

`predict` runs it on the C++ engine when one is deployed ([C++ engine](Cpp-Engine.md#from-gene-finder-predict)).

There is no separate metagenome mode: the re-ranker runs only on contigs of at least 100 kb, so it is already off
on short contigs. `predict --reranker off` / `dgf_infer --no-gbm` switches it off everywhere; use it only for the no-re-ranker numbers
or small-protein discovery ([FAQ](FAQ.md#does-it-find-small-proteins-sorfs)).

For assemblies of hundreds of Mbp use the C++ engine: Python `predict` holds all candidates of one FASTA in memory
([Quick start](Quick-Start.md#memory)).

## What a partial gene is

A gene caller normally reports complete genes: a start codon through an in-frame stop codon, both inside the
contig. On a short contig many genes run off one end, or both, so they have no start codon or no stop codon on the
contig. DeepGeneFinder reports them too (`--no-partial-genes`: complete genes only):

| kind | GFF3 `partial=` (`+` strand / `-` strand) | what is on the contig | scored by |
|---|---|---|---|
| complete | `00` | start codon .. stop codon | the network (or the re-ranker) |
| **5'-open** (`p5`, start off the contig) | `10` / `01` | from the frame-aligned contig edge to the first in-frame stop (>= 90 bp); no start codon | GBM over sequence features + nearby raw network scores |
| **3'-open** (`p3`, stop off the contig) | `01` / `10` | a start codon with no in-frame stop before the contig edge (>= 90 bp); the best start per edge | a new **network-scored** candidate type; GBM over the raw network score + sequence features |
| **both open** (`p53`, the gene spans the contig) | `11` | a frame with no stop codon at all | GBM over sequence features |

In the `partial=XY` code, X / Y is `1` when the left / right end, in **forward** contig coordinates, is open.

How the calls are made: 3'-open candidates are scored by the network (their start and upstream region are on the
contig). 5'-open and both-open calls come from small gradient-boosted classifiers over a GC-binned in-frame hexamer
statistic and nearby network scores. All partial calls then compete with the complete calls in the usual
weighted-interval scheduling (WIS), so a cut gene's partial call can also displace a wrong-frame complete call.

The features are fixed GC-binned in-frame hexamer log-likelihood ratios, GC, codon counts and the raw network scores;
the three GBMs and the hexamer table are the method's **assets** (`v3_bundle.json` + `v3_hexamer.bin`). The Python
reference is `gene_finder.inference.post_processing.partial_genes`; the C++ code reproduces it bit-for-bit on
identical raw rows (features exact, probabilities identical, identical call lists).

## What it changes

- **Short contigs:** at 1 kb most genes are cut, and with `--no-partial-genes` they are missing from the output.
- **Finished genomes: next to nothing.** On contigs of 20 kb or more (`lock_min_len`), on every contig the re-ranker
  re-scored and on a short contig without eligible partial calls, the complete calls are exactly those you get with
  `--no-partial-genes`; only partial calls at the contig ends are added (54 on the 98 development genomes in total).

How much it helps depends on how calls on contigs are scored; the three protocols P0, P1 and P2 are defined in
[Reproduce](Reproduce.md#scoring-calls-on-contigs-p0-p1-p2). P2 F1 of the default model with partial genes:
[Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge) (contigs of genera not in
DGF's training data). Under P0 partial genes lower F1 (every partial call counts as an error; use `--no-partial-genes`
to compare complete genes only); under P1 they raise F1 slightly.

Cost: [Model card](Model-Card.md#speed).

## Options

| flag | default | meaning |
|---|---|---|
| `--partial-genes` / `--no-partial-genes` | on | also call 5'-open, 3'-open and both-open genes at contig ends |
| `--partial-genes-bundle PATH` | `<ckpt stem>.partial/v3_bundle.json` | the assets: a `v3_bundle.json` or the directory holding it |

The same switch is `"partial_genes"` (and `"partial_genes_bundle"`) in a `--config` JSON or `InferenceConfig`, where
it is off by default: `GenePredictionPipeline.predict` returns another type with it ([CLI
reference](CLI-Reference.md#settings-file--c-and-inferenceconfig)). The C++ engine takes the same two flags and
`--partial-assets DIR` ([below](#c-engine)).

**Settings the assets require.** The classifiers were fitted on the model's raw scores under the default
post-processing. Under other settings, or without assets, both backends turn partial genes off with a warning. With
`--partial-genes` given, `predict` refuses them instead, with `partial genes: incompatible inference configuration`, and
`dgf_infer` refuses them too (for other length bins its error prints both sets). Keep:

- the model the classifiers were fitted on (the bundle's `base_model`): assets fitted for another checkpoint are
  refused when that model's length bins differ (as between the shipped models), else load with a warning; refit
  them (below) instead;
- length-conditional thresholds on, with the model's own bins (from `<ckpt>.thresholds.json`);
- the per-stop argmax on, and `--top-k-per-stop-frame 0` (`dgf_infer`: no `--all-orfs` / `--top-k-per-stop-frame`);
- WIS on, cross-strand, weight `score_x_length`, overlap budget 60;
- `--orf-min 90` (the default); `--orf-max` at its default 100000 or larger (to call giant genes); in `dgf_infer`
  `-m 90` and `-M` >= 100000.

The re-ranker (on or off) and every `--genetic-code` work as usual, and so do `dgf_infer`'s `--manifest`, `--serve`
and `--pipelines`.

## Output

Partial calls carry `partial=XY` (GFF3; plus `start_type=Edge` when the 5' end is open), a `partial` column (TSV /
CSV / Parquet / BED) and `partial=XY` in the `.faa` / `.ffn` headers. Their `score` is the partial classifier's
probability, and a 5'-open protein does not start with Met. With `--no-partial-genes` none of these marks
are written. Details:
[Output formats](Output-Formats.md#partial-genes).

## Partial-gene assets: `<stem>.partial/`

Each checkpoint needs its own assets, because the classifiers use that model's raw scores:

```text
models/genemodel/lean_cl1_edge.partial/
    v3_bundle.json      # the three classifiers (flattened trees), tuned parameters, provenance
    v3_hexamer.bin      # GC-binned in-frame hexamer table (model-independent)
```

`predict` and `gene-finder deploy` look for `<ckpt stem>.partial/` next to the checkpoint; every shipped model has
one. For your own checkpoint fit them with `gene-finder tune-partial --ckpt outputs/my_model.pt --train-dir DIR` on
genomes the network did not train on ([Training](Training.md#5-partial-gene-assets---tune-partial),
[CLI reference](CLI-Reference.md#tune-partial)).

## C++ engine

The engine gives the same partial calls as Python from the same raw scores. `predict` uses it once the
engine is deployed together with the assets (see "Deployment" below), with the command at the top of this page.

- **On by default,** as in `predict`. With `--no-partial-genes` the output is byte-identical to a run without
  partial-gene support.
- **Asset lookup:** the assets `gene-finder deploy` recorded next to the engine; `dgf_infer --partial-assets DIR`
  overrides them.

Developer options (`--partial-param`, which changes the calls, `--partial-dump`, `--partial-backend`) are in the
`--help` text ([CLI reference](CLI-Reference.md#c-cli)).

**Deployment.** `gene-finder deploy` copies the model's `<name>.partial/` next to the engine (`--partial-assets DIR`
takes another; `none` skips) after checking that the engine's partial calls equal Python's, and fails otherwise.

**Cost and accuracy.** End to end the two backends differ only by the fp16 engine vs PyTorch scores.
Most of the cost is network scoring of the extra 3'-open candidates ([Model card](Model-Card.md#speed)).

## Limitations

- The classifiers were fitted on table-11 genomes. Tables 4, 25 and 15 follow the method (TGA or TAG read through) but are
  not validated.
- 5'-open and both-open calls rest mostly on the hexamer statistic, not the network.
