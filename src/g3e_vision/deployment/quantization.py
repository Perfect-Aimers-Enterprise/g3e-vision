"""G3E Vision
Post-training dynamic quantisation (EXPERIMENTAL) and size/speed measurement.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

PyTorch dynamic quantisation only converts Linear/GRU layers to int8, so for a
convolution-dominated MobileNet backbone the gain is expected to be small. Whether it
helps is an empirical question; use ``benchmark`` to measure it on your hardware.
Static (full int8) quantisation is NOT implemented.
"""

from __future__ import annotations

import copy
import io

import torch
from torch import nn


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    m = copy.deepcopy(model).cpu().eval()
    return torch.ao.quantization.quantize_dynamic(m, {nn.Linear, nn.GRU}, dtype=torch.qint8)


def state_dict_size_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 1e6
