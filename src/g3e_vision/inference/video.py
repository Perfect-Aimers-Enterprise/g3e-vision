"""G3E Vision
Frame sources: common interface plus the video-file source.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def fourcc(code: str) -> int:
    """FourCC integer; works across OpenCV versions."""
    fn = getattr(cv2, "VideoWriter_fourcc", None) or cv2.VideoWriter.fourcc  # type: ignore[attr-defined]
    return int(fn(*code))


class SourceError(RuntimeError):
    """Raised when a camera, stream or video file cannot be opened or read."""


class FrameSource:
    """Minimal interface the detector needs from any video source."""

    description: str = "unknown source"
    is_live: bool = False
    fps: float = 25.0
    size: tuple[int, int] = (0, 0)  # (width, height)

    def read(self) -> tuple[bool, np.ndarray | None]:  # pragma: no cover - interface
        raise NotImplementedError

    def release(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def __enter__(self) -> FrameSource:
        return self

    def __exit__(self, *exc) -> None:
        self.release()


class CVSource(FrameSource):
    """Wraps ``cv2.VideoCapture``."""

    def __init__(self, cap: cv2.VideoCapture, description: str, is_live: bool) -> None:
        if not cap.isOpened():
            raise SourceError(f"Could not open {description}.")
        self.cap, self.description, self.is_live = cap, description, is_live
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and fps > 1e-3 and fps < 1000 else 25.0
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self.cap.read()
        return (True, frame) if ok and frame is not None else (False, None)

    def release(self) -> None:
        self.cap.release()


class VideoFileSource(CVSource):
    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            raise SourceError(f"Video file not found: {p}")
        try:
            super().__init__(cv2.VideoCapture(str(p)), f"video file '{p.name}'", is_live=False)
        except SourceError as e:
            raise SourceError(
                f"Could not decode '{p}'. The file may be corrupted or use a codec this "
                f"OpenCV build does not support."
            ) from e
        self.path = p
