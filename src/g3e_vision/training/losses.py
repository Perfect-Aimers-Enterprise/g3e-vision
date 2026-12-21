"""G3E Vision
Loss functions.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

from collections import Counter

import torch
from torch import nn


def inverse_frequency_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """w_c = N / (K * n_c); computed from the TRAINING split only."""
    counts = Counter(labels)
    n = len(labels)
    w = [n / (num_classes * counts[c]) if counts.get(c) else 0.0 for c in range(num_classes)]
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """FL = -(1 - p_t)^gamma * log(p_t); gamma=0 recovers cross-entropy."""

    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = torch.log_softmax(logits, dim=-1)
        logpt = logp.gather(1, target[:, None]).squeeze(1)
        pt = logpt.exp()
        loss = -((1 - pt) ** self.gamma) * logpt
        if self.weight is not None:
            loss = loss * self.weight[target]  # type: ignore[index]
        return loss.mean()


def build_loss(
    name: str = "cross_entropy",
    class_weights: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
) -> nn.Module:
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if name == "focal":
        return FocalLoss(focal_gamma, class_weights)
    raise ValueError(f"Unknown loss '{name}'")
