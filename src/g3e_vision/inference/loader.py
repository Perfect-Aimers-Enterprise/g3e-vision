"""G3E Vision
Model loading: local artifacts (.pt), ONNX exports (.onnx) and optional Hugging Face Hub.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Local loading always works and never needs the network. Remote hosting is optional.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from g3e_vision.artifact import read_artifact
from g3e_vision.data.preprocessing import frames_to_tensor
from g3e_vision.models.classifier import G3EVisionModel, ModelConfig
from g3e_vision.utils.device import resolve_device


@dataclass
class LoadedModel:
    """A ready-to-run model plus everything needed to use it correctly."""

    model: Any  # torch.nn.Module, or an ONNX runtime wrapper
    config: ModelConfig
    preprocessing: dict
    provenance: dict
    device: torch.device
    path: str
    backend: str = "pytorch"

    @property
    def class_names(self) -> list[str]:
        return list(self.config.class_names)

    @property
    def num_frames(self) -> int:
        return self.config.num_frames

    @property
    def input_size(self) -> tuple[int, int]:
        h, w = self.config.input_size
        return (int(h), int(w))

    def provenance_summary(self) -> str:
        p = self.provenance
        keys = ("project", "author", "version", "architecture", "created_at")
        lines = [f"{k}: {p.get(k)}" for k in keys]
        lines.append(f"classes: {p.get('class_names')}")
        lines.append(f"input_size: {p.get('input_size')}")
        lines.append(f"backend: {self.backend}")
        return "\n".join(lines)

    def predict_clip(self, clip: torch.Tensor | np.ndarray) -> np.ndarray:
        """Class probabilities (C,) for one clip of shape (T, 3, H, W), already normalised."""
        x = torch.as_tensor(clip, dtype=torch.float32).unsqueeze(0)
        if self.backend == "onnx":
            return self.model.predict(x.numpy())[0]
        with torch.no_grad():
            logits = self.model(x.to(self.device))
        return torch.softmax(logits.float(), dim=-1)[0].cpu().numpy()

    def predict_frames(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        """Convenience: BGR uint8 frames (len == num_frames) -> probabilities (C,)."""
        if len(frames_bgr) != self.num_frames:
            raise ValueError(f"Expected {self.num_frames} frames, got {len(frames_bgr)}.")
        clip = frames_to_tensor(
            frames_bgr, self.input_size, self.preprocessing["mean"], self.preprocessing["std"]
        )
        return self.predict_clip(clip)


def _load_pt(path: Path, device: torch.device) -> LoadedModel:
    payload = read_artifact(path)
    cfg = ModelConfig.from_dict(payload["model_config"])
    # The saved weights already contain the (fine-tuned) backbone. Never ask torchvision to
    # download ImageNet weights here: loading must work offline.
    model = G3EVisionModel(replace(cfg, pretrained_backbone=False))
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return LoadedModel(model, cfg, payload["preprocessing"], payload["provenance"], device, str(path))


def load_model(
    source: str | Path,
    device: str = "auto",
    *,
    model_id: str | None = None,
    filename: str = "best_model.pt",
    revision: str | None = None,
) -> LoadedModel:
    """Load a trained G3E Vision model from a local path or (optionally) Hugging Face.

    Examples::

        load_model("models/best_model.pt", device="auto")
        load_model(source="huggingface", model_id="username/model-name")
    """
    dev = resolve_device(device)
    if str(source) == "huggingface":
        if not model_id:
            raise ValueError("model_id is required when source='huggingface'.")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:
            raise ImportError(
                "Hugging Face loading is optional. Install with: pip install huggingface_hub"
            ) from e
        local = hf_hub_download(repo_id=model_id, filename=filename, revision=revision)
        return load_model(local, device)  # still loaded with weights_only=True
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.suffix.lower() == ".onnx":
        from g3e_vision.deployment.runtime import load_onnx_model

        return load_onnx_model(path)
    return _load_pt(path, dev)


def inspect_model(path: str | Path) -> dict:
    """Read provenance/config from an artifact without building the network."""
    path = Path(path)
    if path.suffix.lower() == ".onnx":
        from g3e_vision.deployment.runtime import read_onnx_metadata

        return read_onnx_metadata(path)
    p = read_artifact(path)
    return {"provenance": p["provenance"], "model_config": p["model_config"],
            "preprocessing": p["preprocessing"], "format_version": p["format_version"]}


def dumps_inspection(path: str | Path) -> str:
    return json.dumps(inspect_model(path), indent=2, default=str)
