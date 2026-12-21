import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import g3e_vision
from g3e_vision import load_model
from g3e_vision.data.splitting import load_manifest
from g3e_vision.training.checkpoint import attach_metrics, load_checkpoint, read_artifact
from g3e_vision.training.trainer import DEFAULT_TRAIN_CONFIG, train
from g3e_vision.utils.config import deep_update


def test_training_writes_all_expected_files(trained_run):
    run = Path(trained_run["run_dir"])
    for name in ("best_model.pt", "config.json", "history.json", "split_manifest.json",
                 "checkpoints/last.pt", "checkpoints/latest.pt"):
        assert (run / name).exists(), name
    assert len(json.loads((run / "history.json").read_text())) == 2


def test_test_split_never_used_for_training_or_selection(trained_run):
    m = load_manifest(Path(trained_run["run_dir"]) / "split_manifest.json")
    train_paths = {s["path"] for s in m["splits"]["train"]}
    assert not train_paths & {s["path"] for s in m["splits"]["test"]}
    assert not train_paths & {s["path"] for s in m["splits"]["val"]}
    prov = read_artifact(trained_run["best_model"])["provenance"]
    assert "validation" in prov["evaluation_metrics"]
    assert "test" not in prov["evaluation_metrics"]


def test_artifact_contains_provenance_and_reconstruction_info(trained_run):
    p = read_artifact(trained_run["best_model"])
    prov = p["provenance"]
    assert prov["project"] == "G3E Vision"
    assert prov["author"] == "Godsave Ogbidor Kawurem"
    assert prov["version"] == g3e_vision.__version__
    assert prov["class_names"] == ["fire_smoke", "normal", "violence"]
    assert p["model_config"]["temporal_mode"] == "gru"
    assert p["preprocessing"]["input_size"] == [32, 32]
    assert prov["created_at"] and prov["training_configuration"]


def test_load_in_fresh_process_from_other_directory(trained_run, tmp_path):
    dst = tmp_path / "elsewhere" / "model.pt"
    dst.parent.mkdir()
    dst.write_bytes(Path(trained_run["best_model"]).read_bytes())
    code = (
        "import torch; from g3e_vision import load_model;"
        f"m = load_model(r'{dst}', device='cpu');"
        "p = m.predict_clip(torch.randn(m.num_frames,3,*m.input_size));"
        "print(round(float(p.sum()),4), len(p), m.provenance['author'])"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["1.0", "3", "Godsave", "Ogbidor", "Kawurem"]


def test_non_artifact_file_is_rejected(tmp_path):
    bad = tmp_path / "x.pt"
    torch.save({"hello": 1}, bad)
    with pytest.raises(ValueError):
        load_model(bad)
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pt")


def test_attach_metrics_preserves_original_provenance(trained_run, tmp_path):
    out = attach_metrics(trained_run["best_model"], tmp_path / "m2.pt", "test", {"accuracy": 0.5})
    a, b = read_artifact(trained_run["best_model"]), read_artifact(out)
    assert b["provenance"]["author"] == a["provenance"]["author"]
    assert b["provenance"]["created_at"] == a["provenance"]["created_at"]
    assert b["provenance"]["evaluation_metrics"]["test"] == {"accuracy": 0.5}
    assert "validation" in b["provenance"]["evaluation_metrics"]


def test_resume_continues_from_saved_epoch(trained_run, tmp_path):
    cfg = deep_update(DEFAULT_TRAIN_CONFIG, trained_run["cfg"])
    cfg["output_dir"] = str(tmp_path)
    cfg["experiment_name"] = "resume_demo"
    cfg["dataset"]["manifest"] = str(Path(trained_run["run_dir"]) / "split_manifest.json")
    cfg["training"]["epochs"] = 1
    train(config=cfg)  # runs epoch 0 only, writes last.pt
    ck = load_checkpoint(tmp_path / "resume_demo" / "checkpoints" / "last.pt")
    assert ck["epoch"] == 0
    cfg["training"]["epochs"] = 3
    cfg["training"]["resume"] = "auto"
    res = train(config=cfg)
    assert [h["epoch"] for h in res["history"]] == [0, 1, 2]  # continued, not restarted


def test_cuda_failure_falls_back_to_cpu():
    from g3e_vision.utils.device import resolve_device

    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in ("cpu", "cuda")
    if not torch.cuda.is_available():
        assert resolve_device("cuda").type == "cpu"


def test_inference_does_not_import_training_code():
    """Using a trained model must not pull in the training stack."""
    code = (
        "import sys; import g3e_vision;"
        "from g3e_vision import load_model, VideoDetector;"
        "bad = [m for m in sys.modules if m.startswith('g3e_vision.training')];"
        "print('OK' if not bad else bad)"
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         check=False)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "OK", out.stdout
