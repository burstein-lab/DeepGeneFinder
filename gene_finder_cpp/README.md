# deepgenefinder-cpp

The C++/TensorRT inference engine of [DeepGeneFinder](https://github.com/burstein-lab/DeepGeneFinder),
a deep-learning gene finder for prokaryotic genomes. Install it with DeepGeneFinder, not on its own:

```bash
pip install "deepgenefinder[cuda13]"   # NVIDIA driver 580 or newer
# NVIDIA driver 525 or newer: PyTorch's CUDA 12 build first, then the package
pip install torch --index-url https://download.pytorch.org/whl/cu126 && pip install "deepgenefinder[cuda12]"
gene-finder deploy                     # once per GPU: builds and tunes the TensorRT engines
gene-finder predict genome.fasta -o results/
```

Linux x86-64, Python 3.10-3.13. CUDA and TensorRT come from pip; only the NVIDIA driver is needed.
It provides the `dgf_infer` command.
