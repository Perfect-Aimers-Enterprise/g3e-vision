"""Shared fixtures. Uses a tiny SYNTHETIC dataset so no real data is needed.

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import pytest

from g3e_vision.data.synthetic import make_synthetic_dataset
from g3e_vision.training.trainer import train


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    return make_synthetic_dataset(root, videos_per_class=6, n_frames=12, size=32)


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory, synth_root):
    out = tmp_path_factory.mktemp("results")
    cfg = {
        "experiment_name": "unit",
        "output_dir": str(out),
        "dataset": {"manifest": None, "config": {
            "adapters": [{"type": "folder", "root": str(synth_root), "source": "synthetic"}],
            "split": {"ratios": [0.7, 0.15, 0.15], "seed": 1},
            "dataset_info": {"name": "synthetic", "license": "generated"},
        }},
        "model": {"temporal_mode": "gru", "num_frames": 4, "input_size": [32, 32],
                  "hidden_dim": 16},
        "training": {"epochs": 2, "batch_size": 6, "lr": 1e-3, "early_stopping_patience": 0,
                     "tensorboard": False, "amp": False},
    }
    from g3e_vision.training.trainer import DEFAULT_TRAIN_CONFIG
    from g3e_vision.utils.config import deep_update

    result = train(config=deep_update(DEFAULT_TRAIN_CONFIG, cfg))
    result["cfg"] = cfg
    return result


@pytest.fixture(scope="session")
def video_path(synth_root):
    return next((synth_root / "violence").glob("*.avi"))
