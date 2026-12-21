"""G3E Vision
Device selection with automatic CPU fallback.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import torch


def resolve_device(device: str = "auto") -> torch.device:
    """Return a torch.device. ``auto`` picks CUDA when it really works, else CPU."""
    if device == "auto":
        try:
            if torch.cuda.is_available():
                torch.zeros(1, device="cuda")
                return torch.device("cuda")
        except Exception:  # noqa: BLE001 - any CUDA failure falls back to CPU
            pass
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev
