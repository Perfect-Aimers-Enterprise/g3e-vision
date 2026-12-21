"""G3E Vision
Local webcam source.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import cv2

from g3e_vision.inference.video import CVSource, SourceError


class WebcamSource(CVSource):
    def __init__(self, index: int = 0) -> None:
        cap = cv2.VideoCapture(int(index))
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
        except Exception:  # noqa: BLE001 - not all backends support it
            pass
        try:
            super().__init__(cap, f"webcam index {index}", is_live=True)
        except SourceError as e:
            cap.release()
            raise SourceError(
                f"Webcam index {index} is unavailable. Check that a camera is connected, not "
                f"in use by another application, and that you have permission to use it."
            ) from e
