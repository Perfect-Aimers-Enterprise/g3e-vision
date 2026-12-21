"""Measure parameters / MACs / CPU latency of every temporal variant (no dataset needed).

Efficiency does not depend on trained weights, so randomly initialised models are
benchmarked. Numbers describe ONLY the machine this runs on.

Usage: python scripts/efficiency_table.py --out results/efficiency_001 [--size 112] [--frames 8]

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from g3e_vision.data.preprocessing import default_preprocessing
from g3e_vision.evaluation.benchmark import benchmark_model
from g3e_vision.models import G3EVisionModel, ModelConfig
from g3e_vision.training.checkpoint import save_artifact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/efficiency_001")
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--runs", type=int, default=30)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for mode in ("mean", "gru", "tconv", "tsm"):
        cfg = ModelConfig(temporal_mode=mode, num_frames=a.frames, input_size=(a.size, a.size),
                          class_names=["normal", "event"])
        path = save_artifact(out / f"{mode}.pt", G3EVisionModel(cfg), cfg,
                             default_preprocessing(cfg.input_size),
                             training_configuration={"note": "random init, efficiency only"})
        b = benchmark_model(path, runs=a.runs)
        rows[mode] = b
        print(f"{mode:6s} params={b['parameters']:>9,} MACs={b['macs_per_clip'] / 1e6:8.1f}M "
              f"cpu_mean={b['cpu']['mean_ms']:7.1f}ms p95={b['cpu']['p95_ms']:7.1f}ms "
              f"file={b['model_file_mb']:.2f}MB")
    (out / "efficiency.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
