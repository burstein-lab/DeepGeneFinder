<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="wiki/images/dgf_logo_dark.png">
    <img src="wiki/images/dgf_logo.png" alt="DeepGeneFinder" width="263">
  </picture>
</p>

<p align="center">Accurate, fast gene calling for bacterial genomes and metagenomes</p>

<p align="center">
  <a href="https://github.com/burstein-lab/DeepGeneFinder/actions/workflows/ci.yml"><img src="https://github.com/burstein-lab/DeepGeneFinder/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/deepgenefinder/"><img src="https://img.shields.io/pypi/v/deepgenefinder.svg" alt="PyPI"></a>
  <a href="https://pypi.org/project/deepgenefinder/"><img src="https://img.shields.io/pypi/pyversions/deepgenefinder.svg" alt="Python versions"></a>
  <a href="https://doi.org/10.64898/2026.12.12.773494"><img src="https://img.shields.io/badge/bioRxiv-2026.12.12.773494-b31b1b.svg" alt="bioRxiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-GPLv3-blue.svg" alt="Code: GPL v3"></a>
  <a href="models/LICENSE.md"><img src="https://img.shields.io/badge/weights-CC%20BY--NC%204.0-lightgrey.svg" alt="Weights: CC BY-NC 4.0"></a>
</p>

DeepGeneFinder (DGF) calls genes with exact starts and stops, detects genetic codes 11, 4, 15 and 25 automatically, calls
genes cut by contig ends, and with its GPU engine annotates a 3 Mbp genome in a fraction of a second.

## Highlights

- **Accurate.** The highest F1 among the gene callers compared in the
  [paper](https://doi.org/10.64898/2026.12.12.773494), on curated start sites (Swiss-Prot), two *E. coli* references
  and CAMI II assemblies.
- **Built for metagenomes.** Genes cut by a contig end are called by default: F1 0.881 on the CAMI II gold-standard
  assembly, scoring complete and cut genes.
- **Alternative genetic codes.** Mycoplasma (table 4), SR1 / Gracilibacteria (table 25) and phages that read TAG as
  glutamine (table 15) are detected automatically, also single recoded contigs in a metagenome (from about 10 kb;
  phages from about 20 kb).
- **Fast.** The 254 Mbp CAMI II gold-standard assembly in 5.0 s on one RTX 4080 Laptop GPU with the C++ / TensorRT engine.

![F1 against throughput of DeepGeneFinder and seven other gene callers on CAMI II assemblies](wiki/images/cami_f1_vs_throughput.png)

*F1 against throughput on CAMI II MEGAHIT contigs from genera not in DGF's training data (Fig. 2a of the paper).
Star: the default model; connected points: three of the speed presets, labeled by encoder width.*

DGF was trained and benchmarked on bacteria; the paper also evaluates archaea. All numbers, and the limitations: the
[model card](wiki/Model-Card.md#results-of-the-default-model-lean_cl1_edge).

## Install

Linux x86-64 and Python 3.10 to 3.14 (3.10 to 3.13 with the GPU engine). With an NVIDIA GPU (Turing or newer), the
`[cuda13]` or `[cuda12]` extra installs the engine; pip brings CUDA and TensorRT, so only the driver is needed.

```bash
# NVIDIA driver 580 or newer
pip install "deepgenefinder[cuda13]"
gene-finder deploy

# NVIDIA driver 525 or newer: PyTorch's CUDA 12 build first (PyPI's is built for CUDA 13)
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install "deepgenefinder[cuda12]"
gene-finder deploy

# No NVIDIA GPU
pip install deepgenefinder --extra-index-url https://download.pytorch.org/whl/cpu
```

`gene-finder deploy` runs once per GPU: it builds the C++ engine and tunes it (several minutes). Until then,
`predict` runs on PyTorch, which is much slower.

The package includes all seven models. Other ways to install, on the [Installation](wiki/Installation.md) page:
Docker images, and from a git clone.

## Quick start

```bash
gene-finder predict genome.fasta --out-format gff3,tsv --faa -o results/
```

```text
$ head -3 results/predictions.gff3
##gff-version 3
NC_011295.1	DeepGeneFinder	CDS	28	774	927.2729	+	0	ID=gene_1;score=0.927273;frame=0;transl_table=11
NC_011295.1	DeepGeneFinder	CDS	937	1782	743.5014	+	0	ID=gene_2;score=0.743501;frame=0;transl_table=11
```

The run writes `predictions.gff3`, `predictions.tsv` and `predictions.faa` (proteins); `--report` adds
`report.html`, summary plots ([output formats](wiki/Output-Formats.md)).

- Metagenome assembly or MAG: the same command; genes cut by a contig end are included, `--no-partial-genes` leaves
  them out ([partial genes](wiki/Partial-Genes.md)).
- Which translation table does a genome use? `gene-finder identify-table genome.fasta`
  ([genetic codes](wiki/Genetic-Codes.md)).

## Models

The default model is the one to use for annotation; the speed presets trade some accuracy for throughput. Pick one
with `--model`, for both `deploy` and `predict`:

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

How to choose, results on genetic codes 4 and 25, and the models' limitations: [model card](wiki/Model-Card.md).

## Documentation

- **Start:** [Installation](wiki/Installation.md), [Quick start](wiki/Quick-Start.md),
  [Model card](wiki/Model-Card.md), [FAQ and troubleshooting](wiki/FAQ.md)
- **Look up:** [CLI reference](wiki/CLI-Reference.md), [Output formats](wiki/Output-Formats.md),
  [C++ engine](wiki/Cpp-Engine.md), [How it works](wiki/How-It-Works.md)
- **Reproduce the paper:** [Reproduce](wiki/Reproduce.md)
- **Release notes:** [CHANGELOG.md](CHANGELOG.md)

Bugs: [GitHub issues](https://github.com/burstein-lab/DeepGeneFinder/issues). The project does not accept pull
requests.

All pages: the [wiki](wiki/Home.md).

## Citing

If you use DeepGeneFinder, please cite the preprint:

> Zorea, A. & Burstein, D. DeepGeneFinder: a fast, accurate gene caller for prokaryotes and metagenomes. *bioRxiv*
> (2026). https://doi.org/10.64898/2026.12.12.773494

```bibtex
@article{zorea2026deepgenefinder,
  author  = {Zorea, Asaf and Burstein, David},
  title   = {DeepGeneFinder: a fast, accurate gene caller for prokaryotes and metagenomes},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.12.12.773494}
}
```

The paper's code, figures and Source Data are in
[DeepGeneFinder_Paper](https://github.com/burstein-lab/DeepGeneFinder_Paper); its data and model files on
[Zenodo](https://doi.org/10.5281/zenodo.25100477) ([Reproduce](wiki/Reproduce.md#paper-figures-and-tables)).

## License

Copyright (C) 2024-2026 Asaf Zorea and David Burstein. The code is released under the [GNU General Public License v3.0
or later](LICENSE), with an additional permission to link it with NVIDIA CUDA, cuDNN and TensorRT ([NOTICE](NOTICE)).
The trained model weights (`models/`, [Getting the models](wiki/Installation.md#getting-the-models)) are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) ([models/LICENSE.md](models/LICENSE.md)).
