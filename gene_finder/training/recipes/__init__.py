"""Training recipes - self-contained training entry points built on the shared training pieces
(losses, EMA, seeding, reports).

* ``two_phase`` - from-scratch focal-detection -> +listwise fine-tune on ``.npz`` candidate
  caches (CLI: ``gene-finder train-two-phase``); the production recipe.
"""
