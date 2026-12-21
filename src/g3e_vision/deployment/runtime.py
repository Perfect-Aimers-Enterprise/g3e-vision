"""G3E Vision
ONNX Runtime backend exposing the same interface as a PyTorch LoadedModel.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

For use WITHOUT g3e-vision, see docs/DEPLOYMENT.md (plain onnxruntime + numpy).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from g3e_vision.models.classifier import ModelConfig


class OnnxModel:
    def __init__(self, path: str | Path, providers: list[str] | None = None) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(
            str(path), providers=providers or ["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, clip_batch: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: clip_batch.astype(np.float32)})[0]
        e = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)


def read_onnx_metadata(path: str | Path) -> dict:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    m = sess.get_modelmeta().custom_metadata_map
    if "g3e_model_config" not in m:
        raise ValueError(f"{path} has no G3E Vision metadata; was it exported by g3e-vision?")
    return {
        "model_config": json.loads(m["g3e_model_config"]),
        "preprocessing": json.loads(m["g3e_preprocessing"]),
        "provenance": json.loads(m["g3e_provenance"]),
        "exported_from": json.loads(m.get("g3e_exported_from", "{}")),
    }


def load_onnx_model(path: str | Path):
    from g3e_vision.inference.loader import LoadedModel

    meta = read_onnx_metadata(path)
    cfg = ModelConfig.from_dict(meta["model_config"])
    return LoadedModel(
        OnnxModel(path), cfg, meta["preprocessing"], meta["provenance"],
        torch.device("cpu"), str(path), backend="onnx",
    )
