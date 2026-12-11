"""
Focal Loss implementation for handling class imbalance.

Focal Loss was introduced in "Focal Loss for Dense Object Detection" by Lin et al.
https://arxiv.org/abs/1708.02002

It down-weights easy examples and focuses training on hard examples.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for binary and multi-class classification.

    Focal Loss = -alpha * (1 - pt)^gamma * log(pt)

    where:
    - pt is the model's estimated probability for the correct class
    - alpha is a balancing factor for class imbalance
    - gamma is the focusing parameter (gamma > 0 reduces loss for well-classified examples)

    Args:
        alpha: Weighting factor in range [0, 1] to balance positive/negative examples.
               For binary classification:
                 - alpha weights the positive class (label=1)
                 - (1-alpha) weights the negative class (label=0)
               For multi-class, can be a list of per-class weights.
               Default: None (no class weighting; alpha=0.5 halves the loss)
        gamma: Focusing parameter >= 0. Higher gamma => more focus on hard examples.
               gamma=0 is equivalent to CrossEntropyLoss.
               Typical values: 2.0 (default), range [0.5, 5.0]
        reduction: 'none' | 'mean' | 'sum'. Default: 'none' (per-sample losses).
        label_smoothing: Label smoothing factor in [0, 1). Default: 0.0 (no smoothing)

    Examples:
        >>> # Binary classification with strong focus on hard examples
        >>> loss_fn = FocalLoss(alpha=0.25, gamma=2.0)
        >>>
        >>> # Multi-class with per-class weights
        >>> loss_fn = FocalLoss(alpha=[0.5, 1.0, 1.5], gamma=2.0)
        >>>
        >>> # Equivalent to CrossEntropyLoss with label smoothing
        >>> loss_fn = FocalLoss(gamma=0.0, label_smoothing=0.1)
    """

    def __init__(
        self,
        alpha=None,
        gamma: float = 2.0,
        reduction: str = "none",
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if not 0 <= label_smoothing < 1:
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
        if reduction not in ["none", "mean", "sum"]:
            raise ValueError(f"reduction must be 'none', 'mean', or 'sum', got {reduction}")

        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

        # Convert alpha to tensor if provided
        if alpha is not None:
            if isinstance(alpha, (list, tuple)):
                self.alpha = torch.tensor(alpha, dtype=torch.float32)
            elif isinstance(alpha, (int, float)):
                self.alpha = torch.tensor([alpha], dtype=torch.float32)

    def _get_multiclass_alpha(
        self,
        inputs: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Normalize alpha for the multi-class path.

        A scalar alpha retains its binary meaning for two-logit classifiers:
        class 0 gets ``1 - alpha`` and class 1 gets ``alpha``.
        """
        alpha = self.alpha
        if alpha is None:
            return None

        num_classes = inputs.size(1)
        if not isinstance(alpha, torch.Tensor):
            alpha = torch.tensor(alpha, dtype=torch.float32, device=inputs.device)
        else:
            alpha = alpha.to(inputs.device)

        if alpha.ndim == 0:
            alpha = alpha.unsqueeze(0)

        if alpha.numel() == 1:
            if num_classes != 2:
                raise ValueError(
                    f"Scalar alpha is only valid for binary classification, but received {num_classes} output classes."
                )
            pos_alpha = alpha.reshape(1)
            alpha = torch.cat((1 - pos_alpha, pos_alpha))
        elif alpha.numel() != num_classes:
            raise ValueError(f"Alpha length must match number of classes ({num_classes}), got {alpha.numel()}.")

        return alpha

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Model predictions (logits), shape (N, C) for multi-class or (N,) for binary
            targets: Ground truth labels, shape (N,), values in [0, C-1]

        Returns:
            Loss tensor with shape (N,) if reduction='none', else scalar
        """
        # Handle binary classification case (single output)
        if inputs.ndim == 1 or (inputs.ndim == 2 and inputs.size(1) == 1):
            return self._binary_focal_loss(inputs, targets)
        else:
            return self._multiclass_focal_loss(inputs, targets)

    def _binary_focal_loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Focal loss for binary classification."""
        if inputs.ndim == 2:
            inputs = inputs.squeeze(1)

        p = torch.sigmoid(inputs)

        # Use hard targets for focal modulation (p_t), apply smoothing only to CE loss
        hard_targets = targets.float()

        # Compute CE loss with optional label smoothing
        if self.label_smoothing > 0:
            smooth_targets = hard_targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
            ce_loss = F.binary_cross_entropy_with_logits(inputs, smooth_targets, reduction="none")
        else:
            ce_loss = F.binary_cross_entropy_with_logits(inputs, hard_targets, reduction="none")

        # p_t: probability of the true class (always from hard labels)
        p_t = p * hard_targets + (1 - p) * (1 - hard_targets)

        # Focal term: (1 - p_t)^gamma.
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weighting
        alpha = self.alpha
        if alpha is not None:
            alpha = alpha.to(inputs.device) if isinstance(alpha, torch.Tensor) else alpha
            alpha_t = alpha * hard_targets + (1 - alpha) * (1 - hard_targets)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * ce_loss
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss

    def _multiclass_focal_loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Focal loss for multi-class classification."""
        num_classes = inputs.size(1)

        # Clamp inputs to prevent overflow/underflow in softmax
        inputs = torch.clamp(inputs, min=-100, max=100)

        log_p = F.log_softmax(inputs, dim=1)
        p = torch.exp(log_p)

        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            # Smooth labels: true class gets 1 - epsilon + epsilon / num_classes, others epsilon / num_classes
            smoothing_value = self.label_smoothing / num_classes
            one_hot = torch.zeros_like(inputs)
            one_hot.scatter_(1, targets.unsqueeze(1), 1.0)
            one_hot = one_hot * (1 - self.label_smoothing) + smoothing_value

            # Use smooth labels for loss calculation
            ce_loss = -(one_hot * log_p).sum(dim=1)
            p_t = (one_hot * p).sum(dim=1)
        else:
            # Standard case: gather log prob and prob for true class
            log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
            p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
            ce_loss = -log_p_t

        # Focal term: (1 - p_t)^gamma.
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weighting
        alpha = self._get_multiclass_alpha(inputs)
        if alpha is not None:
            if self.label_smoothing > 0:
                # For label smoothing, apply alpha to all classes
                alpha_t = (one_hot * alpha.unsqueeze(0)).sum(dim=1)
            else:
                # Standard case: use alpha for the true class
                alpha_t = alpha.gather(0, targets)
            focal_weight = alpha_t * focal_weight

        loss = focal_weight * ce_loss
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
