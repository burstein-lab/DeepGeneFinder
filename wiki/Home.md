# DeepGeneFinder

DeepGeneFinder (DGF) is a deep-learning gene finder for bacterial genomes and metagenomes. It scores every
candidate open reading frame (ORF) with a small convolutional network that reads the sequence around the ORF's
start, then resolves starts, overlaps and thresholds into a set of gene calls. It detects genetic codes 11, 4, 15
and 25 automatically, can call genes cut by contig ends, and runs in Python (CPU or GPU) or in a C++ / TensorRT engine
that makes practically the same calls much faster.

The project is DeepGeneFinder (DGF); the PyPI package is `deepgenefinder`, the command `gene-finder` (also
`deepgenefinder`) and the import name `gene_finder`.

## Where to start

| I want to... | read |
|---|---|
| install it and get the models | [Installation](Installation.md) |
| annotate my first genome | [Quick start](Quick-Start.md) |
| know how accurate it is, and which model to use | [Model card](Model-Card.md) |
| annotate a metagenome assembly or MAGs | [Metagenomes and partial genes](Partial-Genes.md) |
| understand the output files | [Output formats](Output-Formats.md) |
| look up a command or flag | [CLI reference](CLI-Reference.md) |
| annotate thousands of genomes, fast | [C++ engine](Cpp-Engine.md) |
| reproduce the published numbers or retrain | [Reproduce](Reproduce.md) |
| fix a problem | [FAQ and troubleshooting](FAQ.md) |
| understand how it works | [How it works](How-It-Works.md) |

Release notes: [CHANGELOG.md](../CHANGELOG.md).

## Glossary

| term | meaning |
|---|---|
| ORF / candidate | a stretch from a start codon (ATG, GTG, TTG) to the next in-frame stop codon; every one of 90-100,000 bp is scored |
| GeneModel | the neural network class; every shipped model is a configuration of it ([How it works](How-It-Works.md#the-network-genemodel)) |
| single-pass | the shipped models encode each contig's upstream sequence once and reuse it for every ORF, instead of re-encoding a window per ORF |
| re-ranker | a gradient-boosted model over coding-potential features that re-scores calls on contigs >= 100 kb (the paper's "coding-potential rescoring"); off with `predict --reranker off` or `dgf_infer --no-gbm` |
| WIS | weighted interval scheduling: resolves overlapping calls (60 bp overlap allowed) |
| length bins | the tuned, length-dependent score thresholds stored in `<model>.thresholds.json` |
| partial gene | a gene cut by a contig end (5' end, 3' end or both open), called unless `--no-partial-genes` is given; marked `partial=XY` |
| partial-gene assets | the classifiers that call partial genes, in `<model>.partial/` (also called the bundle) |
| companion files | a checkpoint's `<model>.thresholds.json`, `<model>.reranker.bin` and `<model>.partial/`, kept next to the `.pt` |
| C++ engine, C++ backend | the whole `dgf_infer` backend (`gene_finder_cpp/`: the `dgf_infer` CLI and, in a source build, the `dgf_cpp` Python module), as opposed to the Python (PyTorch) backend; `gene-finder predict` runs either |
| engine | the C++ engine; also the TensorRT plan files `gene-finder deploy` builds for one GPU model, with their engine sidecar |
| engine sidecar | `<model>.singlepass.json`, the file `dgf_infer` loads: it names the engine files and carries thresholds, re-ranker and tuned settings |
| P0 / P1 / P2 | contig scoring protocols: P0 = strict exact match on genes contained in the contig, partial calls count as false positives; P1 = complete genes only, partial calls ignored; P2 = partial-aware, complete and cut genes both scored |
| genetic code / table | the NCBI translation table (11, 4, 15 or 25) ([Genetic codes](Genetic-Codes.md)) |

## License

The code is licensed under the GNU GPL v3.0 or later ([LICENSE](../LICENSE)); the trained model weights are
licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
([models/LICENSE.md](../models/LICENSE.md)).
