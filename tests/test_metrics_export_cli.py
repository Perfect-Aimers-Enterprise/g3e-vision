import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from g3e_vision import load_model
from g3e_vision.cli.main import main
from g3e_vision.evaluation.metrics import (
    binary_events,
    classification_metrics,
    event_level_metrics,
    expected_calibration_error,
    frame_level_auc_ap,
)

NAMES = ["a", "b", "c"]


def test_classification_metrics_perfect_and_known_values():
    y = np.array([0, 1, 2, 0, 1, 2])
    m = classification_metrics(y, y, NAMES)
    assert m["accuracy"] == m["f1_macro"] == m["mcc"] == m["cohen_kappa"] == 1.0
    assert m["specificity_macro"] == 1.0
    p = np.array([0, 0, 2, 0, 1, 2])  # one 'b' predicted as 'a'
    m = classification_metrics(y, p, NAMES)
    assert m["accuracy"] == pytest.approx(5 / 6)
    assert m["per_class"]["a"]["precision"] == pytest.approx(2 / 3)
    assert m["per_class"]["b"]["recall"] == pytest.approx(1 / 2)
    assert m["confusion_matrix"][1] == [1, 1, 0]


def test_event_metrics_on_hand_computed_example():
    fps = 1.0
    gt = np.zeros(100, int)
    gt[20:30] = 1
    gt[60:70] = 1
    alarm = np.zeros(100, int)
    alarm[25:35] = 1   # detects event 1 with 5 s delay
    alarm[80:85] = 1   # false alert; event 2 missed
    m = event_level_metrics(gt, alarm, fps)
    assert m["event_recall"] == 0.5 and m["event_precision"] == 0.5
    assert m["false_alerts"] == 1
    assert m["mean_detection_delay_s"] == pytest.approx(5.0)
    assert m["false_alerts_per_hour"] == pytest.approx(1 / (100 / 3600))
    assert binary_events(np.array([0, 1, 1, 0, 1])) == [(1, 3), (4, 5)]


def test_frame_level_auc_requires_both_classes():
    assert frame_level_auc_ap(np.zeros(5), np.random.rand(5))["roc_auc"] is None
    r = frame_level_auc_ap(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert r["roc_auc"] == 1.0


def test_ece_zero_for_perfectly_calibrated_certain_model():
    probs = np.eye(3)[[0, 1, 2, 0]]
    ece, _ = expected_calibration_error(np.array([0, 1, 2, 0]), probs)
    assert ece == pytest.approx(0.0)


def test_onnx_export_matches_pytorch_and_keeps_provenance(trained_run, tmp_path):
    pytest.importorskip("onnxruntime")
    from g3e_vision.deployment.export import export_onnx

    out = export_onnx(trained_run["best_model"], tmp_path / "m.onnx")
    pt, ox = load_model(trained_run["best_model"], "cpu"), load_model(out)
    assert ox.backend == "onnx" and ox.provenance["author"] == "Godsave Ogbidor Kawurem"
    assert ox.provenance["created_at"] == pt.provenance["created_at"]
    clip = torch.randn(pt.num_frames, 3, *pt.input_size)
    assert np.allclose(pt.predict_clip(clip), ox.predict_clip(clip), atol=1e-3)


def test_plain_onnxruntime_use_without_g3e_vision(trained_run, tmp_path):
    """Documented in docs/DEPLOYMENT.md: another app needs only onnxruntime + numpy."""
    pytest.importorskip("onnxruntime")
    from g3e_vision.deployment.export import export_onnx

    out = export_onnx(trained_run["best_model"], tmp_path / "m.onnx")
    code = (
        "import numpy as np, onnxruntime as ort;"
        f"s = ort.InferenceSession(r'{out}', providers=['CPUExecutionProvider']);"
        "x = np.random.rand(1,4,3,32,32).astype('float32');"
        "print(s.run(None, {'clip': x})[0].shape)"
    )
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "(1, 3)" in r.stdout


def test_quantised_model_runs(trained_run):
    from g3e_vision.deployment.quantization import quantize_dynamic_int8

    lm = load_model(trained_run["best_model"], "cpu")
    q = quantize_dynamic_int8(lm.model)
    out = q(torch.randn(1, lm.num_frames, 3, *lm.input_size))
    assert out.shape == (1, 3)


def test_evaluate_writes_results_structure(trained_run, tmp_path):
    from g3e_vision.evaluation.reports import evaluate_model

    run = Path(trained_run["run_dir"])
    evaluate_model(run / "best_model.pt", run / "split_manifest.json", tmp_path / "eval",
                       history_path=run / "history.json", benchmark_runs=2)
    for name in ("metrics.json", "predictions.csv", "confusion_matrix.png", "confusion_matrix.csv",
                 "training_curves.png", "roc_curve.png", "precision_recall.png",
                 "benchmark.json", "report.md", "reliability_diagram.png"):
        assert (tmp_path / "eval" / name).exists(), name
    assert json.loads((tmp_path / "eval" / "metrics.json").read_text())["split_evaluated"] == "test"


def test_cli_version_inspect_and_errors(trained_run, capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "Godsave Ogbidor Kawurem" in capsys.readouterr().out
    assert main(["inspect", "--model", trained_run["best_model"]]) == 0
    assert "Godsave Ogbidor Kawurem" in capsys.readouterr().out
    assert main(["detect", "--model", trained_run["best_model"], "--source", "nope.mp4"]) == 1


def test_cli_dataset_prepare_and_detect(synth_root, trained_run, video_path, tmp_path, capsys):
    cfg = tmp_path / "d.yaml"
    cfg.write_text(
        f"adapters:\n  - {{type: folder, root: '{synth_root}'}}\n"
        f"split: {{ratios: [0.7, 0.15, 0.15], seed: 5}}\noutput_dir: '{tmp_path / 'prep'}'\n")
    assert main(["dataset", "prepare", "--config", str(cfg)]) == 0
    assert (tmp_path / "prep" / "split_manifest.json").exists()
    assert (tmp_path / "prep" / "dataset_report.md").exists()
    capsys.readouterr()
    rc = main(["detect", "--model", trained_run["best_model"], "--source", str(video_path),
               "--event-log", str(tmp_path / "ev.jsonl")])
    assert rc == 0 and "human review" in capsys.readouterr().out
