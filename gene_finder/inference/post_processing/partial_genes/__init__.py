"""Partial genes: genes cut by a contig end, called next to the complete ones.

* :mod:`.assets` -- the hexamer table + bundle loader / writer (format shared with the C++ engine), flat GBMs.
* :mod:`.core` -- 5'-open groups, both-open frames, features, numpy tree inference, the call logic (incl. the
  complete-call lock), :class:`PartialCall` / :class:`PartialGeneCaller`.
* :mod:`.candidates` -- 3'-open candidate enumeration and the per-key argmax producing the raw ``C`` / ``P3`` rows
  from the shared scoring core.
* :mod:`.predict` -- the ``predict --partial-genes`` glue: config checks, bundle lookup, :class:`PartialGenesOutput`.
* :mod:`.tune` -- ``gene-finder tune-partial``: fits a checkpoint's assets (sklearn; not used at inference).

Opt-in (``predict --partial-genes`` / ``InferenceConfig.partial_genes``); the C++ engine mirrors it
(``wiki/Partial-Genes-Cpp.md``, user guide ``wiki/Partial-Genes.md``).
Submodules load lazily (numpy only; torch only inside :func:`candidates.score_rows`).
"""

from gene_finder._lazy_imports import make_lazy_getattr

_SUBMODULES = {
    "assets": "gene_finder.inference.post_processing.partial_genes.assets",
    "core": "gene_finder.inference.post_processing.partial_genes.core",
    "candidates": "gene_finder.inference.post_processing.partial_genes.candidates",
    "predict": "gene_finder.inference.post_processing.partial_genes.predict",
    "tune": "gene_finder.inference.post_processing.partial_genes.tune",
}

__all__ = [
    "PartialGeneBundle",
    "PartialGeneCaller",
    "PartialCall",
    "HexTable",
    "Forest",
    "open3_candidates",
    "open3_orf_data",
    "split_rows",
    "score_rows",
    "assets_dir_for_checkpoint",
    "bundle_path_for_checkpoint",
    "PartialGenesOutput",
    "call_partial_genes",
    "check_config",
    "resolve_bundle_path",
]

__getattr__ = make_lazy_getattr(__name__, _SUBMODULES)
