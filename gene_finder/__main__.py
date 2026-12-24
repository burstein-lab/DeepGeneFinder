"""
Unified CLI entry point for the gene_finder package.

Usage:
    gene-finder <command> [args...]        (installed entry point)
    python -m gene_finder <command> [args...]
    gene-finder --version

Commands (`gene-finder --help` prints the same groups):
  Annotate genomes:
    predict           Run inference on a FASTA file
    identify-table    Predict NCBI translation table (11/4/25) for a genome FASTA
    deploy            Build + tune + verify the C++/TensorRT engines of a checkpoint for this GPU
    check-gpu         Check GPU, CUDA, cupy, and TensorRT availability
    export-tensorrt   Export a checkpoint to ONNX + TensorRT engines (the step deploy runs)
  Benchmark and audit:
    benchmark-genome  Genome-level exact-match F1 benchmark of a checkpoint vs RefSeq GFF
    benchmark-altcode Exact-match benchmark on NCBI table-4/25 genomes (correct stop set) vs Prodigal
    regression        Accuracy / output-identity / runtime regression checks vs committed baselines
    interpret         Figures of a checkpoint's learned weights and mechanism
  Train and tune (production recipe):
    build-halo-cache  Build halo-extended candidate .npz caches for single-pass training
    merge-halo-cache  Concatenate halo candidate caches (table-11 base + table-4/25 slice)
    train-two-phase   From-scratch two-phase (focal detection -> +listwise) GeneModel trainer
    tune-reranker     Train the GBM re-ranker + tune both length-threshold sets per checkpoint
    tune-partial      Fit + export a checkpoint's partial-gene assets from genome fragments
  Data utilities:
    taxonomy          Build/update the local taxonomy JSON cache from FASTA headers (NCBI lookups)

Examples:
    python -m gene_finder predict genome.fasta --ckpt models/genemodel/lean_cl1_edge.pt -o results/
    python -m gene_finder identify-table genome.fasta
    python -m gene_finder check-gpu
    python -m gene_finder regression --quick
    python -m gene_finder taxonomy --input-dir /data/fasta/ --output-path cache.json
"""

import os
import sys

COMMANDS = {
    # ---- Annotate genomes ----
    "predict": {
        "group": "Annotate genomes",
        "module": "gene_finder.inference.run",
        "entry": "cli",
        "help": "Run inference on a FASTA file",
    },
    "identify-table": {
        "group": "Annotate genomes",
        "module": "gene_finder.codon_table.cli",
        "help": "Predict NCBI translation table (11/4/25) for a genome FASTA",
    },
    "deploy": {
        "group": "Annotate genomes",
        "module": "gene_finder.inference.deploy",
        "help": "Build, tune (tile/batch/pipelines) and verify the C++/TensorRT engines of a checkpoint for this GPU",
    },
    "check-gpu": {
        "group": "Annotate genomes",
        "module": "gene_finder.utils.gpu_check",
        "help": "Check GPU, CUDA, cupy, and TensorRT availability",
    },
    "export-tensorrt": {
        "group": "Annotate genomes",
        "module": "gene_finder.inference.export.export_tensorrt",
        "help": "Export a checkpoint to ONNX + TensorRT engines (the step deploy runs)",
    },
    # ---- Benchmark and audit ----
    "benchmark-genome": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.genome_eval",
        "help": "Genome-level exact-match F1 benchmark of a checkpoint vs RefSeq GFF",
    },
    "benchmark-altcode": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.altcode_eval",
        "help": "Alternative-genetic-code (table 4/25) exact-match benchmark with the table's stop set, "
        "vs Prodigal single mode",
    },
    "regression": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.regression.cli",
        "help": "Accuracy / output-identity / runtime regression checks vs committed baselines (--quick / --full)",
    },
    "interpret": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.interpret",
        "help": "Interpretability report: visualize a checkpoint's learned weights + confirm mechanism",
    },
    # ---- Train and tune (production recipe) ----
    "build-halo-cache": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.data.build_halo_cache",
        "help": "Build halo-extended up+start .npz candidate caches for single-pass training",
    },
    "merge-halo-cache": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.data.merge_halo_cache",
        "help": "Concatenate halo .npz candidate caches (e.g. table-11 base + table-4/25 slice), offsetting gids",
    },
    "train-two-phase": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.training.recipes.two_phase",
        "help": "From-scratch two-phase (focal detection -> +listwise) GeneModel trainer",
    },
    "tune-reranker": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.inference.reranker",
        "help": "Train the coding-potential GBM re-ranker + tune length thresholds (with/without GBM), "
        "saving per-checkpoint sidecars that inference auto-loads",
    },
    "tune-partial": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.inference.post_processing.partial_genes.tune",
        "help": "Build a checkpoint's partial-gene assets: hexamer table + 3 GBMs fitted/tuned on genome "
        "fragments, exported as v3_bundle.json + v3_hexamer.bin",
    },
    # ---- Data utilities ----
    "taxonomy": {
        "group": "Data utilities",
        "module": "gene_finder.data.taxonomy",
        "help": "Build/update the local taxonomy JSON cache from FASTA headers (NCBI lookups)",
    },
}


CREDIT = """
Cite:    Zorea, A. & Burstein, D. DeepGeneFinder: a fast, accurate gene caller for prokaryotes and metagenomes.
         bioRxiv (2026). https://doi.org/10.64898/2026.12.12.773494
Docs:    https://github.com/burstein-lab/DeepGeneFinder/wiki
License: code GPL-3.0-or-later; model files CC BY-NC 4.0 (non-commercial use)"""


def _print_usage(file=None):
    file = file or sys.stdout
    print("usage: gene-finder <command> [args...]   (or: python -m gene_finder <command> [args...])\n", file=file)
    max_name = max(len(name) for name in COMMANDS)
    group = None
    for name, info in COMMANDS.items():
        if info["group"] != group:
            if group is not None:
                print(file=file)
            group = info["group"]
            print(f"{group}:", file=file)
        print(f"  {name:<{max_name + 2}} {info['help']}", file=file)
    print("\nRun 'gene-finder <command> --help' for command-specific options; 'gene-finder --version'.", file=file)


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        from gene_finder import __version__

        print(f"DeepGeneFinder {__version__}: deep-learning gene prediction for prokaryotic genomes and metagenomes\n")
        _print_usage()
        print(CREDIT)
        sys.exit(0)
    if sys.argv[1] in ("-V", "--version"):
        from gene_finder import __version__

        print(f"gene-finder {__version__}")
        sys.exit(0)

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"gene-finder: unknown command '{command}'\n", file=sys.stderr)
        _print_usage(sys.stderr)
        sys.exit(1)

    info = COMMANDS[command]

    # Rewrite sys.argv so the subcommand's argparse sees the right args
    # e.g. "python -m gene_finder predict foo.fa" -> argv = ["gene-finder predict", "foo.fa"]: argparse's usage line
    # then reads "usage: gene-finder predict ...", the installed entry point's name, for every command
    sys.argv = [f"gene-finder {command}"] + sys.argv[2:]

    # Import and run
    from importlib import import_module

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    mod = import_module(info["module"])
    entry = info.get("entry", "main")
    rc = getattr(mod, entry)()
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
    main()
