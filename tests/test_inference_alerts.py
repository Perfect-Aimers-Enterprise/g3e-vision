import json

import numpy as np
import pytest

from g3e_vision import VideoDetector, load_model
from g3e_vision.alerts import AlertConfig, AlertManager, EventLogger, FileNotifier, read_events
from g3e_vision.inference import SourceError, open_source
from g3e_vision.inference.stream import _redact, is_stream_url
from g3e_vision.inference.video import VideoFileSource


@pytest.fixture(scope="module")
def lm(trained_run):
    return load_model(trained_run["best_model"], device="cpu")


def test_detector_accepts_video_and_returns_valid_output(lm, video_path):
    det = VideoDetector(lm, frame_stride=1, infer_stride=1)
    rows = list(det.iter_detections(str(video_path)))
    assert len(rows) == 12
    inferred = [r for r in rows if r["inferred"]]
    assert inferred and all(r["label"] in lm.class_names for r in inferred)
    for r in inferred:
        assert 0.0 <= r["confidence"] <= 1.0
        assert abs(sum(r["probs"].values()) - 1.0) < 1e-4
        assert r["status"] in ("normal", "candidate", "EVENT")
    assert rows[0]["status"] == "warming_up"


def test_run_saves_annotated_video_and_log(lm, video_path, tmp_path):
    det = VideoDetector(lm, frame_stride=1, infer_stride=1)
    s = det.run(str(video_path), save_video=tmp_path / "o.mp4", event_log=tmp_path / "e.jsonl")
    assert s["frames"] == 12 and (tmp_path / "o.mp4").stat().st_size > 0
    events = read_events(tmp_path / "e.jsonl")
    assert events[-1]["type"] == "summary"
    assert "human review" in events[-1]["note"]


def test_same_loaded_model_serves_many_sources_without_retraining(lm, synth_root):
    det = VideoDetector(lm, frame_stride=1, infer_stride=1)
    for cls in ("normal", "fire_smoke"):
        v = next((synth_root / cls).glob("*.avi"))
        assert det.run(str(v))["frames"] == 12


def test_error_handling_for_bad_sources(tmp_path):
    with pytest.raises(SourceError):
        open_source(str(tmp_path / "missing.mp4"))
    corrupt = tmp_path / "c.mp4"
    corrupt.write_bytes(b"garbage")
    with pytest.raises(SourceError):
        VideoFileSource(corrupt)
    with pytest.raises(SourceError):
        open_source(9)  # no webcam at index 9


def test_source_dispatch_helpers():
    assert is_stream_url("rtsp://cam/stream") and not is_stream_url("video.mp4")
    assert "secret" not in _redact("rtsp://user:secret@10.0.0.5/s")


def test_alert_cooldown_and_filtering(tmp_path):
    notified = tmp_path / "n.txt"
    log = EventLogger(tmp_path / "log.jsonl")
    mgr = AlertManager(
        AlertConfig(camera_id="C1", location_name="Lab", threshold=0.6, cooldown_seconds=10,
                    monitored_categories=["violence"], evidence_dir=str(tmp_path / "ev")),
        [FileNotifier(notified)], log)
    frame = np.zeros((20, 20, 3), np.uint8)
    assert mgr.handle("normal", 0.99, 0.0, frame) is None           # normal never alerts
    assert mgr.handle("violence", 0.3, 0.0, frame) is None          # below threshold
    assert mgr.handle("fire_smoke", 0.9, 0.0, frame) is None        # not monitored
    first = mgr.handle("violence", 0.9, 1.0, frame)
    assert first and first["camera_id"] == "C1" and first["evidence"]
    assert mgr.handle("violence", 0.95, 5.0, frame) is None         # inside cooldown
    assert mgr.handle("violence", 0.95, 12.0, frame) is not None    # after cooldown
    log.close()
    text = notified.read_text()
    assert "Potential security event detected" in text and "Please review the camera feed" in text
    assert [e["type"] for e in read_events(tmp_path / "log.jsonl")] == ["alert", "alert"]


def test_failing_notifier_does_not_stop_detection(tmp_path):
    class Boom:
        name = "boom"

        def send(self, *_):
            raise RuntimeError("down")

    log = EventLogger(tmp_path / "l.jsonl")
    mgr = AlertManager(AlertConfig(), [Boom()], log)
    assert mgr.handle("violence", 0.9, 0.0) is not None
    log.close()
    assert any(json.loads(x)["type"] == "notifier_error"
               for x in (tmp_path / "l.jsonl").read_text().splitlines())
