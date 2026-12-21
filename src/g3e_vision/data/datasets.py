"""G3E Vision
PyTorch Dataset over a split manifest.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from g3e_vision.data.preprocessing import (
    frames_to_tensor,
    read_image,
    read_video_frames,
)


class ClipDataset(Dataset):
    """Yields (clip[T,3,H,W], label_index). Images become static clips (frame repeated T times)."""

    def __init__(
        self,
        samples: list[dict],
        class_names: list[str],
        num_frames: int,
        input_size: tuple[int, int],
        mean: list[float],
        std: list[float],
        train: bool = False,
        seed: int = 0,
    ) -> None:
        self.samples = samples
        self.class_to_idx = {c: i for i, c in enumerate(class_names)}
        self.num_frames, self.input_size = num_frames, tuple(input_size)
        self.mean, self.std, self.train, self.seed = mean, std, train, seed
        missing = {s["label"] for s in samples} - set(self.class_to_idx)
        if missing:
            raise ValueError(f"Samples contain labels not in class_names: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.samples)

    def _augment(self, frames: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
        flip = rng.random() < 0.5
        gain = float(rng.uniform(0.8, 1.2))
        out = []
        for f in frames:
            if flip:
                f = cv2.flip(f, 1)
            f = np.clip(f.astype(np.float32) * gain, 0, 255).astype(np.uint8)
            out.append(f)
        return out

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        s = self.samples[i]
        rng = np.random.default_rng(None if self.train else self.seed + i)
        if s["kind"] == "video":
            frames = read_video_frames(s["path"], self.num_frames, jitter=self.train, rng=rng)
        else:
            frames = [read_image(s["path"])] * self.num_frames
        if self.train:
            frames = self._augment(frames, rng)
        clip = frames_to_tensor(frames, self.input_size, self.mean, self.std)
        return clip, self.class_to_idx[s["label"]]
