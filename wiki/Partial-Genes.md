# Metagenomes, short contigs and partial genes

For a metagenome assembly, a MAG or any input with short contigs, run the defaults and add `--partial-genes`. The
same rule holds for both backends:

```bash
# Python
gene-finder predict contigs.fasta --ckpt models/genemodel/lean_cl1_edge.pt --partial-genes \
    --out-format gff3 --faa -o results/

# C++ engine (after gene-finder deploy, see the C++ engine page)
E=$(ls outputs/rt_engines/*/lean_cl1_edge/lean_cl1_edge.singlepass.json)
gene_finder_cpp/build/dgf_infer --partial-genes contigs.fa "$E" genes.gff3
```

There is no separate metagenome mode: the re-ranker runs only on contigs of at least 100 kb, so it is already off
on short contigs. `--no-gbm` (both backends) switches it off everywhere; use it only for the no-re-ranker numbers
or small-protein discovery ([FAQ](FAQ.md#does-it-find-small-proteins-sorfs)).

For assemblies of hundreds of Mbp use the C++ engine: Python `predict` holds all candidates of one FASTA in memory
([Python inference](Inference-Python.md#memory)).

## What a partial gene is

A gene caller normally reports complete genes: a start codon through an in-frame stop codon, both inside the
contig. On a short contig many genes run off one end, or both, so they have no start codon or no stop codon on the
contig. With `--partial-genes`, DeepGeneFinder also reports them:

| kind | GFF3 `partial=` (`+` strand / `-` strand) | what is on the contig |
|---|---|---|
| complete | `00` | start codon .. stop codon |
| **5'-open** (start off the contig) | `10` / `01` | from the frame-aligned contig edge to the first in-frame stop (>= 90 bp); no start codon |
| **3'-open** (stop off the contig) | `01` / `10` | a start codon with no in-frame stop before the contig edge (>= 90 bp); the best start per edge |
| **both open** (the gene spans the contig) | `11` | a frame with no stop codon at all |

In the `partial=XY` code, X / Y is `1` when the left / right end, in **forward** contig coordinates, is open.

How the calls are made: 3'-open candidates are scored by the network (their start and upstream region are on the
contig). 5'-open and both-open calls come from small gradient-boosted classifiers over a GC-binned in-frame hexamer
statistic and nearby network scores. All partial calls then compete with the complete calls in the usual
weighted-interval scheduling (WIS), so a cut gene's partial call can also displace a wrong-frame complete call.

## What it changes

- **Short contigs:** at 1 kb most genes are cut, and without the flag they are missing from the output.
- **Finished genomes: nothing.** On contigs of 20 kb or more the complete calls are exactly those you get without
  the flag; only partial calls at the contig ends are added (54 on the 98 development genomes in total).

How much it helps depends on how calls on contigs are scored; the three protocols P0, P1 and P2 are defined in
[Scoring protocols](Scoring-Protocols.md). P2 F1 of the default model with the flag:
[Model card](Model-Card.md#results-of-the-default-model-lean_cl1_edge) (contigs of species not in
DGF's training data). Under P0 the flag lowers F1 (every partial call counts as an error); under P1 it raises F1
slightly.

Cost: [Model card](Model-Card.md#speed).

## Python options

| flag | default | meaning |
|---|---|---|
| `--partial-genes` | off | also call 5'-open, 3'-open and both-open genes at contig ends |
| `--partial-genes-bundle PATH` | `<ckpt stem>.partial/v3_bundle.json` | the assets: a `v3_bundle.json` or the directory holding it |

The same switch is `"partial_genes": true` (and `"partial_genes_bundle"`) in a `--config` JSON or `InferenceConfig`
([Configuration reference](Configuration-Reference.md)). The C++ flags are `--partial-genes` and
`--partial-assets DIR` ([C++ engine](Cpp-Engine.md#partial-genes)).

**Settings the assets require.** The classifiers were fitted on the model's raw scores under the default
post-processing, so `predict` refuses other settings with `partial genes: incompatible inference configuration`.
Keep:

- length-conditional thresholds on, with the model's own bins (from `<ckpt>.thresholds.json`);
- the per-stop argmax on, and `--top-k-per-stop-frame 0`;
- WIS on, cross-strand, weight `score_x_length`, overlap budget 60;
- `--orf-min 90` (the default); `--orf-max` at its default 100000 or larger (to call giant genes).

The re-ranker (default) and `--genetic-code` work as usual. Assets fitted for another checkpoint load with a
warning; refit them (below) instead.

## Output

Partial calls carry `partial=XY` (GFF3; plus `start_type=Edge` when the 5' end is open), a `partial` column (TSV /
CSV / Parquet / BED) and `partial=XY` in the `.faa` / `.ffn` headers. Their `score` is the partial classifier's
probability, and a 5'-open protein does not start with Met. Without the flag the output is unchanged. Details:
[Output formats](Output-Formats.md#partial-genes).

## Partial-gene assets: `<stem>.partial/`

Each checkpoint needs its own assets, because the classifiers use that model's raw scores:

```text
models/genemodel/lean_cl1_edge.partial/
    v3_bundle.json      # the three classifiers (flattened trees), tuned parameters, provenance
    v3_hexamer.bin      # GC-binned in-frame hexamer table (model-independent)
    verify_trees.json   # check that the exported trees reproduce scikit-learn on every tuning row
```

`predict` and `gene-finder deploy` look for `<ckpt stem>.partial/` next to the checkpoint; every shipped model has
one. For your own checkpoint fit them with `gene-finder tune-partial --ckpt outputs/my_model.pt --train-dir DIR` on
genomes the network did not train on ([Training](Training.md#5-partial-gene-assets---tune-partial),
[CLI reference](CLI-Reference.md#tune-partial)).

## C++ engine

`dgf_infer --partial-genes` gives the same calls as Python. `gene-finder deploy` copies `<stem>.partial/` next to the
engine, records it in the engine sidecar and checks the engine's partial calls against Python. Design and file format:
[Partial genes in the C++ engine](Partial-Genes-Cpp.md).

## Limitations

- The classifiers were fitted on table-11 genomes. Tables 4 and 25 follow the method (TGA read through) but are not
  validated.
- 5'-open and both-open calls rest mostly on the hexamer statistic, not the network.
