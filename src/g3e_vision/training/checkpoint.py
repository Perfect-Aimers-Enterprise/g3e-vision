"""G3E Vision
Resumable TRAINING checkpoints.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Two different files exist in G3E Vision:

* checkpoint (this module) - everything needed to RESUME training: optimizer, scheduler,
  epoch, history. Not meant for deployment.
* artifact (``g3e_vision.artifact``) - everything needed to REBUILD AND USE the model
  elsewhere. Re-exported here for backwards-compatible imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from g3e_vision.artifact import (  # noqa: F401  (re-exported)
    ARTIFACT_FORMAT,
    ARTIFACT_FORMAT_VERSION,
    attach_metrics,
    build_provenance,
    now_iso,
    read_artifact,
    save_artifact,
)
from g3e_vision.models.classifier import ModelConfig


def save_checkpoint(
    path: str | Path,
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    model_config: ModelConfig,
    history: list[dict],
    best_metric: float,
    best_epoch: int,
    epochs_without_improvement: int,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "scaler_state": scaler.state_dict() if scaler and scaler.is_enabled() else None,
            "model_config": model_config.to_dict(),
            "history": history,
            "best_metric": best_metric,
            "best_epoch": best_epoch,
            "epochs_without_improvement": epochs_without_improvement,
        },
        tmp,
    )
    tmp.replace(p)  # atomic: an interrupted write never corrupts the previous checkpoint


def load_checkpoint(path: str | Path) -> dict:
    return torch.load(str(path), map_location="cpu", weights_only=True)
