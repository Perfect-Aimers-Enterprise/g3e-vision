"""G3E Vision
VideoDetector: runs a previously trained model over a video file, webcam or stream.
No training happens here; the model is loaded once and reused for any source.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Outputs are model PREDICTIONS that require human review.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from g3e_vision.alerts.logging import EventLogger
from g3e_vision.alerts.manager import AlertManager
from g3e_vision.inference.loader import LoadedModel
from g3e_vision.inference.stream import StreamSource, is_stream_url
from g3e_vision.inference.video import FrameSource, SourceError, VideoFileSource, fourcc
from g3e_vision.inference.webcam import WebcamSource
from g3e_vision.utils.logging import get_logger

REVIEW_NOTE = "Model prediction - requires human review"


def open_source(source: int | str | Path | FrameSource) -> FrameSource:
    """Dispatch to webcam (int / digit string), network stream (URL) or video file."""
    if isinstance(source, FrameSource):
        return source
    if isinstance(source, int) or (isinstance(source, str) and source.strip().isdigit()):
        return WebcamSource(int(source))
    if isinstance(source, str) and is_stream_url(source):
        return StreamSource(source)
    return VideoFileSource(source)


class VideoDetector:
    """Sliding-window clip classifier with temporal verification.

    Latency/accuracy trade-off controls:
      * ``frame_stride``: keep every Nth source frame in the temporal buffer. Larger values
        widen the time span a clip covers (more temporal context, coarser motion).
      * ``infer_stride``: run the model every Nth buffered frame. Larger values lower compute
        and raise detection latency.
      * ``persistence``: consecutive positive inferences needed to confirm an event. Larger
        values reduce false alerts at the price of delay.
    """

    def __init__(
        self,
        model: LoadedModel,
        *,
        threshold: float = 0.6,
        persistence: int = 2,
        frame_stride: int = 2,
        infer_stride: int = 2,
        normal_class: str = "normal",
        alert_manager: AlertManager | None = None,
        event_log: str | Path | None = None,
    ) -> None:
        self.set_model(model)
        self.threshold, self.persistence = threshold, persistence
        self.frame_stride, self.infer_stride = max(1, frame_stride), max(1, infer_stride)
        self.normal_class = normal_class
        self.alert_manager = alert_manager
        self.event_log = event_log
        self._stop = False
        self.log = get_logger()

    def set_model(self, model: LoadedModel) -> None:
        """Swap in a different trained model without recreating the detector."""
        self.model = model

    def stop(self) -> None:
        self._stop = True

    # ------------------------------------------------------------------
    def iter_detections(
        self, source: int | str | Path | FrameSource, max_frames: int | None = None
    ) -> Iterator[dict]:
        self._stop = False
        src = open_source(source)
        names = self.model.class_names
        h, w = self.model.input_size
        buffer: deque[np.ndarray] = deque(maxlen=self.model.num_frames)
        added = 0
        label, conf, status = names[0] if names else "?", 0.0, "warming_up"
        probs: dict[str, float] = {}
        candidate, consec = None, 0
        fps_ema, t_prev, start = 0.0, time.perf_counter(), time.perf_counter()
        try:
            idx = 0
            while not self._stop and (max_frames is None or idx < max_frames):
                ok, frame = src.read()
                if not ok or frame is None:
                    break
                media_t = (time.perf_counter() - start) if src.is_live else idx / src.fps
                inferred = False
                if idx % self.frame_stride == 0:
                    buffer.append(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA))
                    added += 1
                    if len(buffer) == buffer.maxlen and added % self.infer_stride == 0:
                        p = self.model.predict_frames(list(buffer))
                        top = int(np.argmax(p))
                        label, conf = names[top], float(p[top])
                        probs = {n: float(v) for n, v in zip(names, p)}
                        inferred = True
                        positive = label != self.normal_class and conf >= self.threshold
                        if positive:
                            consec = consec + 1 if label == candidate else 1
                            candidate = label
                            status = "EVENT" if consec >= self.persistence else "candidate"
                        else:
                            candidate, consec, status = None, 0, "normal"
                alert = None
                if inferred and status == "EVENT" and self.alert_manager is not None:
                    alert = self.alert_manager.handle(label, conf, media_t, frame)
                now = time.perf_counter()
                inst = 1.0 / max(now - t_prev, 1e-6)
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
                t_prev = now
                yield {
                    "frame_index": idx, "media_time_s": media_t, "label": label,
                    "confidence": conf, "status": status, "probs": probs,
                    "processing_fps": fps_ema, "inferred": inferred, "alert": alert,
                    "source_fps": src.fps,
                    "frame": frame,
                }
                idx += 1
        finally:
            src.release()

    # ------------------------------------------------------------------
    @staticmethod
    def annotate(frame: np.ndarray, det: dict) -> np.ndarray:
        out = frame.copy()
        color = {"EVENT": (0, 0, 255), "candidate": (0, 165, 255)}.get(det["status"], (0, 200, 0))
        lines = [
            f"{det['label']}  {det['confidence']:.2f}  [{det['status']}]",
            f"FPS {det['processing_fps']:.1f}   t={det['media_time_s']:.1f}s",
            "ALERT" if det.get("alert") else "no alert",
            REVIEW_NOTE,
        ]
        cv2.rectangle(out, (0, 0), (out.shape[1], 22 * len(lines) + 8), (0, 0, 0), -1)
        for i, t in enumerate(lines):
            c = color if i == 0 else (255, 255, 255)
            cv2.putText(out, t, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1, cv2.LINE_AA)
        if det["status"] == "EVENT":
            cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), color, 4)
        return out

    def run(
        self,
        source: int | str | Path | FrameSource,
        *,
        display: bool = False,
        save_video: str | Path | None = None,
        event_log: str | Path | None = None,
        max_frames: int | None = None,
        window_name: str = "G3E Vision",
    ) -> dict:
        """Process a source to the end (or until stopped / 'q' pressed). Returns a summary."""
        log_path = event_log or self.event_log
        logger = EventLogger(log_path) if log_path else None
        if logger and self.alert_manager is not None and self.alert_manager.logger is None:
            self.alert_manager.logger = logger
        writer, n, n_infer, alerts, t0 = None, 0, 0, [], time.perf_counter()
        show = display
        try:
            for det in self.iter_detections(source, max_frames):
                n += 1
                n_infer += int(det["inferred"])
                if det["alert"]:
                    alerts.append(det["alert"])
                if logger and det["inferred"] and det["label"] != self.normal_class:
                    logger.write({
                        "type": "detection", "frame_index": det["frame_index"],
                        "media_time_s": round(det["media_time_s"], 3), "label": det["label"],
                        "confidence": round(det["confidence"], 4), "status": det["status"],
                    })
                if save_video or show:
                    shown = self.annotate(det["frame"], det)
                    if save_video and writer is None:
                        hh, ww = shown.shape[:2]
                        Path(save_video).parent.mkdir(parents=True, exist_ok=True)
                        writer = cv2.VideoWriter(
                            str(save_video), fourcc("mp4v"),
                            float(det["source_fps"]), (ww, hh))
                    if writer is not None:
                        writer.write(shown)
                    if show:
                        try:
                            cv2.imshow(window_name, shown)
                            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                                self.stop()
                        except cv2.error:
                            self.log.warning("No display available; continuing headless.")
                            show = False
        finally:
            if writer is not None:
                writer.release()
            if show:
                try:
                    cv2.destroyAllWindows()
                except cv2.error:
                    pass
            if logger:
                logger.write({"type": "summary", "frames": n, "inferences": n_infer,
                              "alerts": len(alerts), "note": REVIEW_NOTE})
                logger.close()
        elapsed = time.perf_counter() - t0
        return {"frames": n, "inferences": n_infer, "alerts": alerts,
                "seconds": elapsed, "fps": n / elapsed if elapsed > 0 else 0.0}


__all__ = ["VideoDetector", "open_source", "SourceError", "REVIEW_NOTE"]
