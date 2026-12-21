"""G3E Vision
Network video stream source (RTSP / HTTP(S) / RTMP) with reconnection.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Status: EXPERIMENTAL. Implemented through OpenCV's FFmpeg backend and unit-tested
only for argument handling; it has not been validated against real cameras.
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

from g3e_vision.inference.video import CVSource, SourceError

STREAM_PREFIXES = ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "tcp://")


def is_stream_url(source: str) -> bool:
    return str(source).lower().startswith(STREAM_PREFIXES)


def _redact(url: str) -> str:
    """Hide credentials (rtsp://user:pass@host -> rtsp://***@host) in logs and errors."""
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        return f"{scheme}://***@{rest.split('@', 1)[1]}"
    return url


class StreamSource(CVSource):
    def __init__(self, url: str, max_reconnects: int = 3, reconnect_delay_s: float = 2.0) -> None:
        self.url = url
        self.max_reconnects, self.reconnect_delay_s = max_reconnects, reconnect_delay_s
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        try:
            super().__init__(cap, f"stream {_redact(url)}", is_live=True)
        except SourceError as e:
            cap.release()
            raise SourceError(
                f"Could not connect to {_redact(url)}. Check the address, credentials and "
                f"network reachability."
            ) from e

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = super().read()
        if ok:
            return ok, frame
        for _ in range(self.max_reconnects):  # try to recover a dropped connection
            time.sleep(self.reconnect_delay_s)
            self.cap.release()
            self.cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if self.cap.isOpened():
                ok, frame = super().read()
                if ok:
                    return ok, frame
        return False, None
