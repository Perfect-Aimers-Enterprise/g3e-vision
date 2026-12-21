"""G3E Vision
Frame sampling and preprocessing shared by training AND inference, so that the
same normalisation is applied in both stages.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def default_preprocessing(input_size: Sequence[int]) -> dict:
    return {
        "input_size": [int(input_size[0]), int(input_size[1])],
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "color_order": "RGB",
        "value_range": "0-1 then mean/std normalisation",
    }


def uniform_indices(
    n_total: int, n_frames: int, jitter: bool = False, rng: np.random.Generator | None = None
) -> list[int]:
    """Pick ``n_frames`` indices spread over ``n_total`` frames.

    With ``jitter`` one index is drawn randomly inside each equal segment
    (training-time temporal augmentation); otherwise segment centres are used.
    """
    if n_total <= 0:
        return [0] * n_frames
    edges = np.linspace(0, n_total, n_frames + 1)
    out = []
    for i in range(n_frames):
        lo, hi = edges[i], edges[i + 1]
        if jitter:
            r = rng if rng is not None else np.random.default_rng()
            idx = int(r.uniform(lo, max(hi, lo + 1e-6)))
        else:
            idx = int((lo + hi) / 2)
        out.append(min(max(idx, 0), n_total - 1))
    return out


def count_video_frames(path: str) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n > 0:
            return n
        n = 0
        while cap.grab():
            n += 1
        return n
    finally:
        cap.release()


def read_video_frames(
    path: str,
    num_frames: int,
    jitter: bool = False,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Read ``num_frames`` BGR frames sampled uniformly from a video file."""
    total = count_video_frames(path)
    if total <= 0:
        raise OSError(f"Cannot read video (no frames): {path}")
    wanted = uniform_indices(total, num_frames, jitter, rng)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {path}")
    frames: list[np.ndarray] = []
    try:
        for idx in wanted:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                if frames:
                    frame = frames[-1]
                else:
                    raise OSError(f"Failed to decode frame {idx} of {path}")
            frames.append(frame)
    finally:
        cap.release()
    return frames


def read_image(path: str) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"Cannot read image: {path}")
    return img


def frames_to_tensor(
    frames_bgr: Sequence[np.ndarray],
    input_size: Sequence[int],
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """List of BGR uint8 frames -> float tensor (T, 3, H, W), normalised."""
    h, w = int(input_size[0]), int(input_size[1])
    arr = np.stack(
        [cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
         for f in frames_bgr]
    ).astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(0, 3, 1, 2)
    m = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return (t - m) / s
