"""Accuracy / output-identity / runtime regression suite (CLI ``gene-finder regression``).

Runs fixed checks against the shipped models and deployed C++ engines and compares every number to a committed
baselines file (``tests/regression/baselines.json``) with explicit tolerances. Not part of the unit tests: it needs
the evaluation data, the engines and a GPU. See ``wiki/Code-and-Tests.md#regression-suite``.

``core``    baselines, comparison, provenance, the GPU lock, the ``dgf_infer`` runner
``checks``  the individual checks (each returns measured metrics)
``cli``     the ``gene-finder regression`` entry point (tiers, ``--record``, summary table)
"""
