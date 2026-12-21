"""G3E Vision
Efficiency benchmarking: parameters, size, MACs, latency, FPS, memory, quantisation.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Every number is MEASURED on the machine running the benchmark. Results describe that
hardware only; they say nothing about other devices (e.g. embedded boards).
"""

from __future__ import annotations

import os
import platform
import resource
import statistics
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from g3e_vision.deployment.quantization import quantize_dynamic_int8
from g3e_vision.inference.loader import LoadedModel, load_model
from g3e_vision.models.classifier import count_parameters


def _latency(fn, warmup: int, runs: int, sync=None) -> dict:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(runs):
        if sync:
            sync()
        t = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    mean = statistics.fmean(times)
    return {
        "mean_ms": mean, "median_ms": statistics.median(times),
        "p95_ms": times[min(len(times) - 1, int(0.95 * len(times)))],
        "clips_per_second": 1000.0 / mean,
    }


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # Linux: KB -> MB


def macs(model: torch.nn.Module, clip_shape: tuple[int, ...]) -> float | None:
    try:
        with FlopCounterMode(display=False) as fc:
            model(torch.randn(1, *clip_shape))
        return fc.get_total_flops() / 2.0  # FLOPs counted as 2*MAC
    except Exception:  # noqa: BLE001
        return None


def benchmark_model(
    model_path: str | Path, warmup: int = 3, runs: int = 20, include_quantised: bool = True,
    num_threads: int | None = None,
) -> dict:
    if num_threads:
        torch.set_num_threads(num_threads)
    lm: LoadedModel = load_model(model_path, device="cpu")
    cfg = lm.config
    shape = (cfg.num_frames, 3, *cfg.input_size)
    x = torch.randn(1, *shape)
    model = lm.model.eval()
    out: dict = {
        "hardware": {"platform": platform.platform(), "processor": platform.processor(),
                     "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                     "torch": torch.__version__},
        "parameters": count_parameters(model),
        "model_file_mb": Path(model_path).stat().st_size / 1e6,
        "clip_shape": list(shape),
        "macs_per_clip": macs(model, shape),
    }
    with torch.no_grad():
        out["cpu"] = _latency(lambda: model(x), warmup, runs)
    out["cpu"]["note"] = "one clip = num_frames frames; a clip is classified per inference"
    out["peak_rss_mb_process"] = _peak_rss_mb()
    if torch.cuda.is_available():
        gm = lm.model.to("cuda").eval()
        xg = x.to("cuda")
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            out["gpu"] = _latency(lambda: gm(xg), warmup, runs, sync=torch.cuda.synchronize)
        out["gpu"]["peak_memory_mb"] = torch.cuda.max_memory_allocated() / 1e6
    else:
        out["gpu"] = None
    if include_quantised:
        try:
            q = quantize_dynamic_int8(lm.model.cpu())
            import io

            buf = io.BytesIO()
            torch.save(q.state_dict(), buf)
            with torch.no_grad():
                out["quantised_dynamic_int8"] = {
                    "state_dict_mb": buf.getbuffer().nbytes / 1e6,
                    **_latency(lambda: q(x), warmup, runs),
                    "note": "dynamic int8 on Linear/GRU only; accuracy NOT evaluated here",
                }
        except Exception as e:  # noqa: BLE001
            out["quantised_dynamic_int8"] = {"error": str(e)}
    return out
