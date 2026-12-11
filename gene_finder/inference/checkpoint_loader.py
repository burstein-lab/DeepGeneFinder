"""The one checkpoint -> model loader for inference, benchmarks and tuning CLIs.

Every loader goes through the model class's ``from_checkpoint`` (params validated against the model, strict
state-dict load). Do not re-implement ``torch.load`` + ``cls(**params)`` + ``load_state_dict`` at a call site.

Checkpoints hold only ``{"config": <plain dict>, "model_state_dict": <tensors>}`` (what ``train-two-phase`` writes)
and are read with ``torch.load(weights_only=True)``, which refuses arbitrary pickled objects. The
``<ckpt stem>.reranker.pkl`` sidecar is a full pickle: load it from trusted sources only (the default
``reranker.FlatForest`` reads the pickle-free ``.bin``).
"""

__all__ = ["load_checkpoint", "load_model", "model_params"]

import torch

from gene_finder.utils.model_utils import get_model_class


def load_checkpoint(ckpt_path: str) -> dict:
    """``torch.load`` a checkpoint on the CPU (``weights_only=True``: tensors and plain containers only)."""
    return torch.load(ckpt_path, map_location="cpu", weights_only=True)


def model_params(ckpt: dict) -> dict:
    """The saved model hyper-parameters (``config.model.params``; {} when absent)."""
    return dict(ckpt.get("config", {}).get("model", {}).get("params", {}) or {})


def load_model(ckpt_path: str, device="cpu", model_name: str = "GeneModel", ckpt: dict = None):
    """Build the checkpoint's model (strict load) on ``device``, in eval mode.

    ``model_name`` is the registry name used when the checkpoint does not record one. Pass an already-loaded
    ``ckpt`` dict (of ``ckpt_path``) to skip a second ``torch.load``; the checkpoint is read once either way.
    """
    if ckpt is None:
        ckpt = load_checkpoint(ckpt_path)
    name = ckpt.get("config", {}).get("model", {}).get("name", model_name) or model_name
    cls = get_model_class(name)
    return cls.from_checkpoint(str(ckpt_path), device=str(device), checkpoint=ckpt)
