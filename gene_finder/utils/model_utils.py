"""Model-agnostic utilities: registry, checkpoint params validation, state dict extraction."""

__all__ = [
    "MODEL_REGISTRY",
    "get_model_class",
    "register_model",
    "filter_model_kwargs",
    "extract_state_dict",
]

import inspect
from typing import Any, Dict, Type

import torch
import torch.nn as nn

# =============================================================================
# Model Registry
# =============================================================================

MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def get_model_class(name: str) -> Type[nn.Module]:
    """Get a model class by name from the registry."""
    if not MODEL_REGISTRY:
        import gene_finder.model  # noqa: F401 - triggers @register_model
    if name not in MODEL_REGISTRY:
        available = list(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model: '{name}'. Available models: {available}")
    return MODEL_REGISTRY[name]


def register_model(cls: Type[nn.Module]) -> Type[nn.Module]:
    """Decorator to register a model class in the registry."""
    MODEL_REGISTRY[cls.__name__] = cls
    return cls


# =============================================================================
# Kwargs / state dict helpers
# =============================================================================


def filter_model_kwargs(cls: Type[nn.Module], kwargs: Dict[str, object]) -> Dict[str, object]:
    """Validate checkpoint params against the model ``__init__``: unknown keys and missing required ones raise."""
    sig = inspect.signature(cls.__init__)
    allowed = set(sig.parameters.keys())
    allowed.discard("self")

    unknown = set(kwargs.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} parameters: {sorted(unknown)}")

    required = {
        p.name
        for p in sig.parameters.values()
        if p.kind == p.POSITIONAL_OR_KEYWORD and p.default is inspect.Parameter.empty and p.name != "self"
    }
    missing = required - set(kwargs.keys())
    if missing:
        raise ValueError(f"Missing required parameters for {cls.__name__}: {sorted(missing)}")

    return dict(kwargs)


def extract_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    """The model weights of a loaded checkpoint (its ``model_state_dict``)."""
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError("checkpoint has no model_state_dict")
    return ckpt["model_state_dict"]
