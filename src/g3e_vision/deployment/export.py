"""G3E Vision
ONNX export that preserves the original author and training provenance.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from g3e_vision.inference.loader import load_model


def export_onnx(
    model_path: str | Path,
    out_path: str | Path | None = None,
    opset: int = 17,
    verify: bool = True,
    atol: float = 1e-3,
) -> Path:
    """Export a .pt artifact to ONNX (fixed batch=1) with provenance in metadata_props.

    The original provenance (author, version, training info) is copied unchanged and an
    ``exported_from`` note is added; nothing is overwritten.
    """
    import onnx

    lm = load_model(model_path, device="cpu")
    model = lm.model.eval()
    cfg = lm.config
    out = Path(out_path) if out_path else Path(model_path).with_suffix(".onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    h, w = cfg.input_size
    dummy = torch.randn(1, cfg.num_frames, 3, h, w)
    kwargs = dict(input_names=["clip"], output_names=["logits"], opset_version=opset)
    try:
        torch.onnx.export(model, (dummy,), str(out), dynamo=False, **kwargs)  # type: ignore[arg-type]
    except TypeError:  # older torch has no `dynamo` argument (it always used TorchScript)
        torch.onnx.export(model, (dummy,), str(out), **kwargs)  # type: ignore[arg-type]
    proto = onnx.load(str(out))
    meta = {
        "g3e_model_config": json.dumps(cfg.to_dict()),
        "g3e_preprocessing": json.dumps(lm.preprocessing),
        "g3e_provenance": json.dumps(lm.provenance, default=str),
        "g3e_exported_from": json.dumps({"source_file": Path(model_path).name, "format": "onnx",
                                         "opset": opset}),
    }
    for k, v in meta.items():
        e = proto.metadata_props.add()
        e.key, e.value = k, v
    onnx.save(proto, str(out))

    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        got = sess.run(None, {"clip": dummy.numpy()})[0]
        with torch.no_grad():
            ref = model(dummy).numpy()
        err = float(np.abs(got - ref).max())
        if err > atol:
            raise RuntimeError(f"ONNX output differs from PyTorch by {err:.2e} (> {atol}).")
    return out
