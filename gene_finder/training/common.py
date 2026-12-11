"""Training helpers shared by ``train-two-phase``: seeding and the weight EMA.

Exponential moving average (EMA) of model weights - training only.

Averaging the weights smooths the high-variance updates that come from sparse
positive gradients under heavy class imbalance and typically improves the
deployed model at no inference cost. The EMA ("shadow") weights are evaluated
and saved as the deployed checkpoint, while the live weights keep training.
"""

from __future__ import annotations

import logging
import random
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility across all relevant libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Seed set to {seed}")


class ModelEMA:
    """Maintains an EMA copy of a model's floating-point parameters and buffers.

    Non-float buffers (e.g. integer counters) are not averaged; ``state_dict_for``
    copies them straight from the live model. Pass the plain module (not a
    torch.compile wrapper) so the state-dict keys stay stable.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True):
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in the open interval (0, 1), got {decay}")
        self.decay = decay
        self.warmup = warmup
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()
        }

    def _current_decay(self) -> float:
        if not self.warmup:
            return self.decay
        # Ramp the effective decay up early so the cold shadow tracks the live
        # weights quickly at first, then settles to the target decay.
        return min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Pull the shadow toward the live weights by one EMA step."""
        self.num_updates += 1
        d = self._current_decay()
        live = model.state_dict()
        for k, shadow in self.shadow.items():
            shadow.mul_(d).add_(live[k].detach().float(), alpha=1.0 - d)

    def state_dict_for(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """Full state_dict: EMA floats (cast to the model's dtypes) + live non-float buffers."""
        out: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            # copy=True: a snapshot, never a view of the shadow (later update() calls mutate it in place)
            out[k] = self.shadow[k].to(v.dtype, copy=True) if k in self.shadow else v.detach().clone()
        return out
