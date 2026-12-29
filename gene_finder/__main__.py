"""
Unified CLI entry point for the gene_finder package.

Usage:
    gene-finder <command> [args...]        (installed entry point)
    python -m gene_finder <command> [args...]
    gene-finder --version

Commands: `gene-finder --help` lists them, grouped by what they are for.

Examples:
    python -m gene_finder predict genome.fasta --ckpt models/genemodel/lean_cl1_edge.pt -o results/
    python -m gene_finder identify-table genome.fasta
    python -m gene_finder check-gpu
    python -m gene_finder regression --quick
    python -m gene_finder taxonomy --input-dir /data/fasta/ -o cache.json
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
        "help": "Predict the genetic code (4/11/15/25) of a genome",
    },
    "deploy": {
        "group": "Annotate genomes",
        "module": "gene_finder.inference.deploy",
        "help": "Build and tune this GPU's C++/TensorRT engines",
    },
    "check-gpu": {
        "group": "Annotate genomes",
        "module": "gene_finder.utils.gpu_check",
        "help": "Check GPU, CUDA, cupy, and TensorRT availability",
    },
    "export-tensorrt": {
        "group": "Annotate genomes",
        "module": "gene_finder.inference.export.export_tensorrt",
        "help": "Export a checkpoint to ONNX + TensorRT engines",
    },
    # ---- Benchmark and audit ----
    "benchmark-genome": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.genome_eval",
        "help": "Exact-match F1 against RefSeq, genome by genome",
    },
    "benchmark-altcode": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.altcode_eval",
        "help": "The same for table 4/25 genomes, against Prodigal",
    },
    "regression": {
        "group": "Benchmark and audit",
        "module": "gene_finder.evaluation.regression.cli",
        "help": "Accuracy, output and runtime against the baselines",
    },
    # ---- Train and tune (production recipe) ----
    "build-halo-cache": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.data.build_halo_cache",
        "help": "Build the .npz candidate caches training reads",
    },
    "merge-halo-cache": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.data.merge_halo_cache",
        "help": "Concatenate candidate caches, offsetting gene ids",
    },
    "train-two-phase": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.training.recipes.two_phase",
        "help": "Train a model from scratch, in its two phases",
    },
    "tune-reranker": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.inference.reranker",
        "help": "Fit the re-ranker and the length thresholds",
    },
    "tune-partial": {
        "group": "Train and tune (production recipe)",
        "module": "gene_finder.inference.post_processing.partial_genes.tune",
        "help": "Fit a model's partial-gene assets",
    },
    # ---- Data utilities ----
    "taxonomy": {
        "group": "Data utilities",
        "module": "gene_finder.data.taxonomy",
        "help": "Build the local taxonomy cache from FASTA headers",
    },
}


CREDIT = """
Cite:    Zorea, A. & Burstein, D. DeepGeneFinder: a fast, accurate gene
         caller for prokaryotes and metagenomes. bioRxiv (2026).
         https://doi.org/10.64898/2026.12.12.773494
Docs:    https://github.com/burstein-lab/DeepGeneFinder/wiki
License: code GPL-3.0-or-later; model files CC BY-NC 4.0 (non-commercial use)"""


def _print_usage(file=None):
    file = file or sys.stdout
    print("usage: gene-finder <command> [args...]", file=file)
    print("       python -m gene_finder <command> [args...]", file=file)
    print("\nquick start: gene-finder predict genome.fasta\n", file=file)
    max_name = max(len(name) for name in COMMANDS)
    group = None
    for name, info in COMMANDS.items():
        if info["group"] != group:
            if group is not None:
                print(file=file)
            group = info["group"]
            print(f"{group}:", file=file)
        print(f"  {name:<{max_name + 2}} {info['help']}", file=file)
    print("\nRun 'gene-finder <command> --help' for a command's own options.", file=file)
    print("'gene-finder --version' prints the version.", file=file)


def _hint(command: str) -> str | None:
    """What was probably meant by something that is no command: a close name, or a genome with ``predict`` left out."""
    import difflib

    close = difflib.get_close_matches(command, COMMANDS, n=1)
    if close:
        return f"gene-finder {close[0]}"
    return f"gene-finder predict {command}" if os.path.exists(command) else None


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        from gene_finder import __version__

        print(f"DeepGeneFinder {__version__}: deep-learning gene prediction for prokaryotes\n")
        _print_usage()
        print(CREDIT)
        sys.exit(0)
    if sys.argv[1] in ("-V", "--version"):
        from gene_finder import __version__

        print(f"gene-finder {__version__}")
        sys.exit(0)

    if sys.argv[1] == "help":  # `gene-finder help predict`, as git and pip spell it
        sys.argv = [sys.argv[0], *sys.argv[2:3], "--help"]
        return main()

    command = sys.argv[1]
    if command not in COMMANDS:
        print(f"gene-finder: unknown command '{command}'", file=sys.stderr)
        hint = _hint(command)
        if hint:
            print(f"Did you mean: {hint}\nAll commands: gene-finder --help", file=sys.stderr)
        else:
            print(file=sys.stderr)
            _print_usage(sys.stderr)
        sys.exit(1)

    info = COMMANDS[command]

    # Rewrite sys.argv so the subcommand's argparse sees the right args
    # e.g. "python -m gene_finder predict foo.fa" -> argv = ["gene-finder predict", "foo.fa"]: argparse's usage line
    # then reads "usage: gene-finder predict ...", the installed entry point's name, for every command
    sys.argv = [f"gene-finder {command}"] + sys.argv[2:]

    # Import and run
    from importlib import import_module

    from gene_finder.utils.errors import CheckpointFormatError

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    try:
        mod = import_module(info["module"])
        rc = getattr(mod, info.get("entry", "main"))()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)  # 128 + SIGINT, as a shell reports it
    except CheckpointFormatError as e:  # whichever command was given the file
        sys.exit(f"Error: {e}")
    sys.exit(rc if isinstance(rc, int) else 0)


if __name__ == "__main__":
    main()
