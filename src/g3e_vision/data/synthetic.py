"""G3E Vision
Tiny SYNTHETIC video dataset generator for tests and smoke runs.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Results obtained on this data only demonstrate that the code runs. They say
nothing about real-world detection performance and must never be reported as
research results.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from g3e_vision.inference.video import fourcc

CLASSES = ("normal", "violence", "fire_smoke")


def _frame(cls: str, t: int, n: int, rng: np.random.Generator, size: int) -> np.ndarray:
    img = np.full((size, size, 3), 40, np.uint8)
    if cls == "normal":  # slow-moving grey square
        x = int(10 + 0.5 * t) % (size - 20)
        cv2.rectangle(img, (x, size // 2 - 8), (x + 16, size // 2 + 8), (160, 160, 160), -1)
    elif cls == "violence":  # fast, jerky, high-contrast motion
        for _ in range(3):
            x, y = rng.integers(0, size - 16, 2)
            cv2.rectangle(img, (int(x), int(y)), (int(x) + 16, int(y) + 16), (255, 255, 255), -1)
    else:  # fire_smoke: growing orange/grey blob
        r = 6 + int(14 * t / max(n - 1, 1))
        cv2.circle(img, (size // 2, size - 20), r, (30, 120, 255), -1)
        cv2.circle(img, (size // 2, size // 2 - 10), r, (150, 150, 150), -1)
    noise = rng.integers(0, 12, img.shape, dtype=np.uint8)
    return cv2.add(img, noise)


def make_synthetic_dataset(
    root: str | Path,
    videos_per_class: int = 8,
    n_frames: int = 24,
    size: int = 64,
    seed: int = 0,
    classes: tuple[str, ...] = CLASSES,
) -> Path:
    root = Path(root)
    rng = np.random.default_rng(seed)
    for cls in classes:
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        for v in range(videos_per_class):
            path = d / f"{cls}_{v:03d}.avi"
            w = cv2.VideoWriter(str(path), fourcc("MJPG"), 12, (size, size))
            for t in range(n_frames):
                w.write(_frame(cls, t, n_frames, rng, size))
            w.release()
    return root
