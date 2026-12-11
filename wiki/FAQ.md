# FAQ

## Do I need a GPU?

No. The Python backend (`gene-finder predict`) runs on a CPU ([speed](Model-Card.md#speed)). A GPU makes the
Python backend faster, and the C++ engine (the fastest option) needs an NVIDIA GPU with CUDA 12 and TensorRT 10.
Both backends make practically the same calls ([below](#do-python-and-c-give-the-same-output)).

## How fast is it?

See [Model card -> Speed](Model-Card.md#speed): seconds per genome on a CPU, a fraction of a second with the C++
engine. For many genomes use one `dgf_infer --manifest` run, which loads the engine once.

## How does it compare with other gene callers?

The paper compares DGF with eight other gene callers on bacterial genomes, *E. coli* references and CAMI II
metagenome assemblies; its F1-against-throughput plot on CAMI II is the [README](../README.md) figure. DGF's own
numbers and the protocols: [Model card](Model-Card.md#evaluation).

## Is there a metagenome mode?

No. Use the defaults and add `--partial-genes` for assemblies, MAGs and short contigs; `--no-gbm` is not a
metagenome mode ([Partial genes](Partial-Genes.md) explains why).

## Does it work on archaea, eukaryotes, phages or plasmids?

Archaea run but were not trained on, and their accuracy is not measured here; eukaryotes are not supported (no
intron model); phages and plasmids run like any contig (phages get table 11), without separate accuracy figures.
See [Model card -> Out of scope](Model-Card.md#out-of-scope).

## Which genetic codes are supported?

NCBI tables 11, 4 (Mycoplasma, Spiroplasma) and 25 (SR1, Gracilibacteria), detected automatically. Pin
`--genetic-code 25` for Gracilibacteria / SR1 MAGs, which the detector sometimes misses. See
[Genetic codes](Genetic-Codes.md).

## Does it find small proteins (sORFs)?

ORFs from 90 bp (29 amino acids plus the stop codon) are considered. The re-ranker, which runs on contigs of 100 kb
or more, can remove a real small protein with unusual codon usage. For small-protein discovery run with the
re-ranker off (`predict --no-gbm`, `dgf_infer --no-gbm`), lower `--orf-min` if needed, and validate the extra calls
(homology, Ribo-seq, mass spectrometry).

## Why is my gene missing?

Common reasons, roughly in order:

1. The genome uses a different genetic code and the gene is cut at TGA: check with `gene-finder identify-table`.
2. The gene is cut by a contig end: add `--partial-genes`.
3. It overlaps a higher-weighted call (score x length) by more than 60 bp and lost the overlap resolution
   (`--overlap-budget`).
4. It scored below the threshold of its length bin: the call set is tuned for F1 against RefSeq, not for recall.
   `--threshold 0.3 --no-gbm` shows lower-scoring calls; keep `--no-gbm`, since on contigs of 100 kb or more the
   tuned re-ranker bins are already below 0.3.
5. It is shorter than 90 bp (`--orf-min`) or uses a start codon other than ATG / GTG / TTG.

## What does the `score` column mean?

A probability-like value from the network, the re-ranker or the partial-gene classifier, depending on the call.
Scores from different sources are not on one scale. See [Output formats -> Score](Output-Formats.md#score).

## Do Python and C++ give the same output?

The same calls, up to about 0.1 % of calls whose score sits on a threshold: the backends share the token encoding,
the model weights, every post-processing rule and the writers, but fp16 TensorRT and PyTorch scores differ
slightly. You can develop with `predict` and run production with `dgf_infer`. The files can still differ in row
order and so in the run-wide `gene_N` ids: [Compatibility](Compatibility.md#byte-identity-and-the-regression-suite).

## Are the outputs 0-based or 1-based?

Files written by the CLIs (GFF3, TSV, CSV, Parquet, FASTA headers) are 1-based; BED and the Python library writers
are 0-based. See [Output formats -> Coordinates](Output-Formats.md#coordinates).

## Where do I get the models?

[Installation -> Getting the models](Installation.md#getting-the-models).

## Is it safe to load a model from someone else?

Load only files you trust. In detail:

- **Checkpoints (`.pt`)** are read with `torch.load(weights_only=True)`, which refuses arbitrary pickled objects.
  Check the shipped models against `models/MANIFEST.sha256` ([Getting the models](Installation.md#getting-the-models)).
- **`<ckpt>.reranker.pkl`, `benchmark-altcode --rows-cache` files and the `tune-partial` raw caches are full Python
  pickles:** loading one can run arbitrary code. Use only the shipped files or files you wrote yourself.
- By default the re-ranker is read from its pickle-free flat-tree file `<ckpt>.reranker.bin`; the `.pkl` is
  unpickled only with `predict --gbm-format pickle`, with `--gbm-model <file>.pkl`, or for a checkpoint that ships
  no `.bin`.
- The C++ engine reads TensorRT engines, JSON files and the flat-tree re-ranker, not pickles, but a TensorRT engine
  is executable GPU code: use engines you built with `gene-finder deploy`.
- Input FASTA files are parsed as data and never evaluated; very large inputs cost memory.

To report a security problem, see [CONTRIBUTING.md](../CONTRIBUTING.md#reporting-bugs-and-security-issues).

## How do I cite it?

See [Citing](../README.md#citing) and [`CITATION.cff`](../CITATION.cff).
