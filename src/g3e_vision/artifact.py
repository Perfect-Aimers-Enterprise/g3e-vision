"""G3E Vision
Portable model artifact: the file format shared by training (writer) and inference (reader).

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

This module deliberately depends on neither the training nor the inference package, so a
trained model can be used without importing any training code.

An artifact is a ``torch.save`` dict holding only tensors and plain Python containers, so
it loads with ``torch.load(..., weights_only=True)`` and never executes pickled code:

    format / format_version   identifies the file
    provenance                project, author, version, architecture, class names, input size,
                              training configuration, dataset information, metrics, timestamp
    model_config              everything needed to rebuild the network
    preprocessing             input size, mean/std, colour order
    state_dict                weights
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

import g3e_vision
from g3e_vision.models.classifier import ARCHITECTURE_ID, ARCHITECTURE_VERSION, ModelConfig

ARTIFACT_FORMAT = "g3e-vision-artifact"
ARTIFACT_FORMAT_VERSION = 1


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_provenance(
    model_config: ModelConfig,
    training_configuration: dict | None = None,
    dataset_information: dict | None = None,
    evaluation_metrics: dict | None = None,
) -> dict:
    return {
        "project": g3e_vision.PROJECT_NAME,
        "author": g3e_vision.__author__,
        "copyright": g3e_vision.__copyright__,
        "version": g3e_vision.__version__,
        "architecture": ARCHITECTURE_ID,
        "architecture_version": ARCHITECTURE_VERSION,
        "class_names": list(model_config.class_names),
        "input_size": list(model_config.input_size),
        "training_configuration": training_configuration or {},
        "dataset_information": dataset_information or {},
        "evaluation_metrics": evaluation_metrics or {},
        "created_at": now_iso(),
    }


def save_artifact(
    path: str | Path,
    model: torch.nn.Module,
    model_config: ModelConfig,
    preprocessing: dict,
    provenance: dict | None = None,
    **provenance_fields: Any,
) -> Path:
    """Save a self-describing, portable model artifact."""
    prov = provenance or build_provenance(model_config, **provenance_fields)
    payload = {
        "format": ARTIFACT_FORMAT,
        "format_version": ARTIFACT_FORMAT_VERSION,
        "provenance": prov,
        "model_config": model_config.to_dict(),
        "preprocessing": preprocessing,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)
    return p


def read_artifact(path: str | Path) -> dict:
    """Load and validate an artifact payload (safe: weights_only=True)."""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != ARTIFACT_FORMAT:
        raise ValueError(
            f"{path} is not a G3E Vision model artifact (missing format='{ARTIFACT_FORMAT}')."
        )
    if payload.get("format_version", 0) > ARTIFACT_FORMAT_VERSION:
        raise ValueError(
            f"Artifact format v{payload['format_version']} is newer than this library "
            f"supports (v{ARTIFACT_FORMAT_VERSION}). Upgrade g3e-vision."
        )
    return payload


def attach_metrics(src: str | Path, dst: str | Path, key: str, metrics: dict) -> Path:
    """Copy an artifact adding ``metrics`` under provenance.evaluation_metrics[key].

    Original author, version and training information are preserved untouched.
    """
    payload = read_artifact(src)
    payload["provenance"].setdefault("evaluation_metrics", {})[key] = metrics
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dst)
    return Path(dst)
