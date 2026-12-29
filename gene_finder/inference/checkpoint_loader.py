"""The one checkpoint -> model loader for inference, benchmarks and tuning CLIs.

Every loader goes through the model class's ``from_checkpoint`` (params validated against the model, strict
state-dict load). Do not re-implement ``torch.load`` + ``cls(**params)`` + ``load_state_dict`` at a call site.

Checkpoints hold only ``{"config": <plain dict>, "model_state_dict": <tensors>}`` (what ``train-two-phase`` writes)
and are read with ``torch.load(weights_only=True)``, which refuses arbitrary pickled objects.
"""

__all__ = ["load_checkpoint", "load_model", "model_params"]

import pickle

import torch

from gene_finder.utils.errors import CheckpointFormatError
from gene_finder.utils.model_utils import get_model_class


def load_checkpoint(ckpt_path: str) -> dict:
    """``torch.load`` a checkpoint on the CPU (``weights_only=True``: tensors and plain containers only)."""
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError, RuntimeError) as e:  # torch's own text suggests weights_only=False
        raise CheckpointFormatError(f"{ckpt_path}: not a model checkpoint, or a damaged one") from e
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise CheckpointFormatError(f"{ckpt_path}: not a model checkpoint (it holds no model_state_dict)")
    return ckpt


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
