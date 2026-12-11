# DeepGeneFinder

[![CI](https://github.com/burstein-lab/DeepGeneFinder/actions/workflows/ci.yml/badge.svg)](https://github.com/burstein-lab/DeepGeneFinder/actions/workflows/ci.yml)
![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg)](models/LICENSE.md)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Version 0.2.4](https://img.shields.io/badge/version-0.2.4-blue.svg)

Deep-learning gene finder for bacterial genomes and metagenomes. DeepGeneFinder (DGF) calls genes with exact starts
and stops, detects genetic codes 11 / 4 / 25 automatically, calls genes cut by contig ends, and with its GPU engine
annotates a 3 Mbp genome in a fraction of a second.

## Why DeepGeneFinder

- **Accurate:** in the paper's benchmarks, the highest F1 of the gene callers evaluated on start sites of curated
  Swiss-Prot proteins, two *E. coli* references and CAMI II metagenome assemblies. Exact-match F1 0.890 on 98 RefSeq
  development genomes of species not in training (micro F1; start and stop must both match the annotation).
- **Metagenomes:** with `--partial-genes`, F1 0.890 on CAMI II gold-standard contigs of species not in training
  (scoring complete and cut genes).
- **Alternative genetic codes:** Mycoplasma (table 4) and SR1 / Gracilibacteria (table 25) are detected
  automatically; table-4 F1 0.917.
- **Fast:** 60 Mbp/s on one RTX 4080 Laptop GPU (150 W) with the C++ / TensorRT engine; the CAMI II gold-standard set
  (254 Mbp; [what it is](wiki/Scoring-Protocols.md#cami-ii-marine-semi-synthetic-real-genomes-simulated-reads))
  in 5.0 s. All numbers: [model card](wiki/Model-Card.md#results-of-the-default-model-lean_cl1_edge).

![F1 against throughput of DeepGeneFinder and eight other gene callers on CAMI II assemblies](wiki/images/cami_f1_vs_throughput.png)

*F1 against throughput on CAMI II marine MEGAHIT contigs from genera absent from DGF's training data, counting genes
cut at one contig edge (Fig. 2a of the paper). The star is the default model; the connected points are the speed
presets, labeled by encoder width. All callers ran on one laptop (RTX 4080 Laptop GPU, Intel Core i9-14900HX).*

Scope: trained and benchmarked here on bacteria (archaea were not in training); the paper also evaluates archaea.
Details and limitations: [model card](wiki/Model-Card.md).

## Install

Linux, Python 3.10+; a GPU is optional for the Python backend.

```bash
git clone https://github.com/burstein-lab/DeepGeneFinder && cd DeepGeneFinder
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
(cd models && sha256sum -c --ignore-missing MANIFEST.sha256)   # check the model files
```

On a machine without an NVIDIA GPU, use `--extra-index-url https://download.pytorch.org/whl/cpu` instead
([Installation](wiki/Installation.md)).

The default model is in the repository; the speed presets are a separate download: see
[Getting the models](wiki/Installation.md#getting-the-models).

## Annotate a genome

```bash
gene-finder predict genome.fasta --ckpt models/genemodel/lean_cl1_edge.pt --out-format gff3,tsv --faa -o results/
```

```text
$ head -3 results/predictions.gff3
##gff-version 3
NC_011295.1	DeepGeneFinder	CDS	28	774	927.2729	+	0	ID=gene_1;score=0.927273;frame=0
NC_011295.1	DeepGeneFinder	CDS	937	1782	743.5014	+	0	ID=gene_2;score=0.743501;frame=0
```

On a laptop CPU this takes seconds ([speed](wiki/Model-Card.md#speed)). The run writes `results/predictions.gff3`,
`predictions.tsv`, `predictions.faa` (proteins) and `report.html`; formats: [Output formats](wiki/Output-Formats.md).

- Metagenome assembly or MAG: add `--partial-genes`.
- Which translation table does a genome use? `gene-finder identify-table genome.fasta`.

## Faster: the C++ engine

For many genomes or large assemblies, build the C++ / TensorRT engine (CUDA 12, TensorRT 10) and run `dgf_infer`;
it makes the same calls as `predict` (up to about 0.1 % of calls whose score sits on a threshold; see
[FAQ](wiki/FAQ.md#do-python-and-c-give-the-same-output)). See [C++ engine](wiki/Cpp-Engine.md).

## Models

| model | 98-genome F1 (micro) | Mbp/s on one GPU |
|---|---|---|
| `lean_cl1_edge.pt` (default) | 0.890 | 60 |
| `lean_cl1_edge_fast_c032.pt` | 0.885 | 199 |
| `lean_cl1_edge_fast_c004w16.pt` | 0.852 | 593 |

All seven models, how to choose, and their limitations: [model card](wiki/Model-Card.md).

## Documentation

- **Start:** [Installation](wiki/Installation.md), [Quick start](wiki/Quick-Start.md),
  [Model card](wiki/Model-Card.md), [FAQ](wiki/FAQ.md)
- **Look up:** [CLI reference](wiki/CLI-Reference.md), [Output formats](wiki/Output-Formats.md),
  [C++ engine](wiki/Cpp-Engine.md) for large inputs
- **Reproduce the paper:** [Reproduce](wiki/Reproduce.md)
- **Contribute:** [CONTRIBUTING.md](CONTRIBUTING.md)

All pages: the [wiki](wiki/Home.md).

Release notes: [CHANGELOG.md](CHANGELOG.md).

## Citing

A paper describing DeepGeneFinder is in preparation. Until it is published, please cite the software
([`CITATION.cff`](CITATION.cff)):

```bibtex
@software{deepgenefinder,
  author  = {Zorea, Asaf and Burstein, David},
  title   = {DeepGeneFinder: a fast, accurate gene caller for prokaryotes and metagenomes},
  version = {0.2.4},
  url     = {https://github.com/burstein-lab/DeepGeneFinder},
  doi     = {[AUTHOR: Zenodo software DOI]}
}
```

Paper code, figures and Source Data: https://github.com/burstein-lab/DeepGeneFinder_Paper; study data: [AUTHOR: Zenodo data DOI]
([Reproduce](wiki/Reproduce.md#paper-figures-and-tables)).

## License

Copyright (C) 2024-2026 Asaf Zorea and David Burstein. The code is released under the [GNU General Public License v3.0
or later](LICENSE), with an additional permission to link it with NVIDIA CUDA, cuDNN and TensorRT ([NOTICE](NOTICE)).
The trained model weights (`models/`, [Getting the models](wiki/Installation.md#getting-the-models)) are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([models/LICENSE.md](models/LICENSE.md)).
