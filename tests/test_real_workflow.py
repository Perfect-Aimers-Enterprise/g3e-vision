"""Tests for the real-dataset workflow (adapters, validation, provenance, notebook guards).

IMPORTANT: the "real" datasets here are MOCK trees of generated files that copy the
folder structure of UCF-Crime / D-Fire. They test structure, mapping and error handling.
They are not real data and prove nothing about real-data training.

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from g3e_vision import load_model
from g3e_vision.artifact import read_artifact
from g3e_vision.data.adapters import DatasetConfigError, FolderAdapter, YoloImageAdapter
from g3e_vision.data.prepare import check_dataset_config, prepare_dataset
from g3e_vision.data.splitting import load_manifest
from g3e_vision.data.synthetic import _frame
from g3e_vision.inference.video import fourcc
from g3e_vision.models import G3EVisionModel, ModelConfig
from g3e_vision.training.trainer import DEFAULT_TRAIN_CONFIG, train
from g3e_vision.utils.config import deep_update

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "G3E_Vision_Colab.ipynb"
UCF_PARTS = {
    "Anomaly-Videos-Part-1": ["Abuse", "Arrest", "Arson", "Assault"],
    "Anomaly-Videos-Part-2": ["Burglary", "Explosion", "Fighting"],
    "Anomaly-Videos-Part-3": ["RoadAccidents", "Robbery", "Shooting"],
    "Anomaly-Videos-Part-4": ["Shoplifting", "Stealing", "Vandalism"],
}
INFO_OK = {"name": "MockSet", "source_url": "https://example.invalid/page",
           "license": "test fixture", "citation": "none"}


def _videos(folder: Path, prefix: str, n: int = 4) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for i in range(n):
        w = cv2.VideoWriter(str(folder / f"{prefix}_{i:03d}.avi"), fourcc("MJPG"), 10, (32, 32))
        for t in range(6):
            w.write(_frame("violence" if i % 2 else "normal", t, 6, rng, 32))
        w.release()


@pytest.fixture(scope="module")
def mock_ucf(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    for part, classes in UCF_PARTS.items():
        for c in classes:
            _videos(root / "UCF-Crime" / part / c, c)
    for i in (1, 2):
        _videos(root / "UCF-Crime" / f"Training-Normal-Videos-Part-{i}", f"Normal_{i}", 8)
    return root


def _images(root: Path, labelled_negatives: bool = True, n: int = 8) -> None:
    rng = np.random.default_rng(1)
    for part in ("train", "test"):
        (root / "D-Fire" / part / "images").mkdir(parents=True, exist_ok=True)
        (root / "D-Fire" / part / "labels").mkdir(parents=True, exist_ok=True)
        for kind in ("pos", "neg"):
            for i in range(n):
                name = f"{part}_{kind}_{i:03d}"
                cv2.imwrite(str(root / "D-Fire" / part / "images" / f"{name}.jpg"),
                            rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
                lab = root / "D-Fire" / part / "labels" / f"{name}.txt"
                if kind == "pos":
                    lab.write_text("1 0.5 0.5 0.2 0.2\n")
                elif labelled_negatives:
                    lab.write_text("")


@pytest.fixture(scope="module")
def mock_dfire(tmp_path_factory):
    root = tmp_path_factory.mktemp("images")
    _images(root)
    return root


def _nb_cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _exec_notebook_dataset_cells(root: Path, with_license: bool = True) -> dict:
    """Run the notebook's own 4b / 4b-images cells against a mock tree."""
    ns: dict = {}
    ucf = next(c for c in _nb_cells() if "UCF_CLASS_MAP" in c)
    dfire = next(c for c in _nb_cells() if "DFIRE_INFO" in c)
    ucf = re.sub(r'DATASET_ROOT = ".*?"', f'DATASET_ROOT = r"{root}"', ucf, count=1)
    exec(ucf, ns)  # noqa: S102
    exec(dfire, ns)  # noqa: S102
    if with_license:
        ns["UCF_INFO"]["license"] = "test fixture"
        ns["DFIRE_INFO"]["license"] = "test fixture"
    return ns


def _config(entries: list[dict], out: Path, **extra) -> dict:
    return {"adapters": entries, "split": {"ratios": [0.7, 0.15, 0.15], "seed": 3},
            "output_dir": str(out), "require_dataset_info": True, **extra}


def _train_cfg(tmp_path: Path, manifest: str, mode: str = "mean") -> dict:
    return deep_update(DEFAULT_TRAIN_CONFIG, {
        "experiment_name": "t", "output_dir": str(tmp_path / "runs"),
        "dataset": {"manifest": manifest},
        "model": {"temporal_mode": mode, "num_frames": 4, "input_size": [32, 32], "hidden_dim": 16},
        "training": {"epochs": 1, "batch_size": 8, "early_stopping_patience": 0,
                     "tensorboard": False, "amp": False}})


# ----------------------------------------------------------------------------- UCF-style mapping
def test_notebook_ucf_example_maps_classes_on_mock_tree(mock_ucf, tmp_path):
    ns = _exec_notebook_dataset_cells(mock_ucf)
    cfg = _config(ns["REAL_VIDEO_DATASETS"], tmp_path / "prep")
    cfg["adapters"] = [dict(d) for d in cfg["adapters"] if d.get("enabled", True)]
    for d in cfg["adapters"]:
        d.pop("enabled", None)
    res = prepare_dataset(config=cfg)
    man = res["manifest"]
    assert man["modality"] == "video"
    assert man["classes"] == ["abnormal_activity", "normal", "violence"]
    every = [s for part in man["splits"].values() for s in part]
    for s in every:
        folder = Path(s["path"]).parent.name
        if "Normal" in folder or "Normal" in s["path"]:
            assert s["label"] == "normal"
        elif folder in ("Abuse", "Assault", "Fighting", "Shooting"):
            assert s["label"] == "violence"
        else:
            assert s["label"] == "abnormal_activity", s
    assert sum(1 for s in every if "/Fighting/" in s["path"]) == 4
    assert {d["source"] for d in man["datasets"]} >= {"ucf-anomalies-part1", "ucf-normal-2"}
    assert all(d["info"]["license"] == "test fixture" for d in man["datasets"])
    used = set().union(*(set(d["folders_used"]) for d in man["datasets"]))
    assert set(ns["UCF_CLASS_MAP"]) <= used
    report = (tmp_path / "prep" / "dataset_report.md").read_text()
    assert "UCF-Crime" in report and "test fixture" in report and "modality: video" in report


def test_notebook_placeholder_licence_is_rejected(mock_ucf, tmp_path):
    ns = _exec_notebook_dataset_cells(mock_ucf, with_license=False)
    entries = [dict(d) for d in ns["REAL_VIDEO_DATASETS"] if d.get("enabled", True)]
    for d in entries:
        d.pop("enabled", None)
    with pytest.raises(DatasetConfigError, match="license"):
        check_dataset_config(config=_config(entries, tmp_path))


def test_class_map_none_excludes_folder_and_unmapped_modes(mock_ucf, tmp_path):
    root = mock_ucf / "UCF-Crime" / "Anomaly-Videos-Part-2"
    a = FolderAdapter(root, class_map={"Fighting": "violence", "Burglary": None},
                      unmapped="skip", source="x")
    got = a.load()
    assert {s.label for s in got} == {"violence"}
    assert any("excluded" in w for w in a.warnings) and any("skipped" in w for w in a.warnings)
    with pytest.raises(DatasetConfigError, match="not in class_map"):
        FolderAdapter(root, class_map={"Fighting": "violence"}, unmapped="error", source="x").load()


# ----------------------------------------------------------------------------- validation errors
def test_error_missing_path_mentions_drive(tmp_path):
    with pytest.raises(FileNotFoundError, match="Drive"):
        FolderAdapter(tmp_path / "nope", source="x").load()


def test_error_class_map_typo_lists_real_folders(mock_ucf):
    root = mock_ucf / "UCF-Crime" / "Anomaly-Videos-Part-2"
    with pytest.raises(DatasetConfigError, match="Folders found") as e:
        FolderAdapter(root, class_map={"Fightng": "violence"}, source="x").load()
    assert "Fighting" in str(e.value)
    ok = FolderAdapter(root, class_map={"Fightng": "violence", "Fighting": "violence"},
                       missing_classes_ok=True, source="x")
    ok.load()
    assert any("Fightng" in w for w in ok.warnings)


def test_error_empty_dir_and_unsupported_layout(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(DatasetConfigError, match="Unsupported layout"):
        FolderAdapter(empty, source="x").load()
    (empty / "cls").mkdir()
    (empty / "cls" / "notes.txt").write_text("hi")
    with pytest.raises(DatasetConfigError, match="No usable files"):
        FolderAdapter(empty, source="x").load()
    loose = tmp_path / "loose"
    _videos(loose, "v", 2)  # videos directly in the root, no class folders
    with pytest.raises(DatasetConfigError, match="flat_label"):
        FolderAdapter(loose, source="x").load()
    assert len(FolderAdapter(loose, flat_label="normal", source="x").load()) == 2
    with pytest.raises(DatasetConfigError, match="not both"):
        FolderAdapter(loose, class_map={"a": "b"}, flat_label="n")


def test_error_no_adapters_means_no_silent_default(tmp_path):
    with pytest.raises(DatasetConfigError, match="never falls back"):
        prepare_dataset(config={"output_dir": str(tmp_path)})


def test_error_single_class_and_small_classes(mock_ucf, tmp_path):
    one = {"type": "folder", "source": "n", "root": str(mock_ucf / "UCF-Crime" / "Training-Normal-Videos-Part-1"),
           "flat_label": "normal", "info": INFO_OK}
    with pytest.raises(DatasetConfigError, match="Only one class"):
        check_dataset_config(config=_config([one], tmp_path))
    tiny = tmp_path / "tiny"
    _videos(tiny / "a", "a", 2)
    _videos(tiny / "b", "b", 2)
    with pytest.raises(DatasetConfigError, match="fewer than 3"):
        check_dataset_config(config=_config(
            [{"type": "folder", "source": "t", "root": str(tiny), "info": INFO_OK}], tmp_path))


def test_error_unknown_adapter_option_and_duplicate_source(mock_ucf, tmp_path):
    root = str(mock_ucf / "UCF-Crime" / "Training-Normal-Videos-Part-1")
    with pytest.raises(DatasetConfigError, match="Invalid options"):
        check_dataset_config(config=_config(
            [{"type": "folder", "source": "n", "root": root, "bogus": 1, "info": INFO_OK}], tmp_path))
    dup = [{"type": "folder", "source": "same", "root": root, "flat_label": "normal", "info": INFO_OK},
           {"type": "folder", "source": "same", "root": root, "flat_label": "violence", "info": INFO_OK}]
    with pytest.raises(DatasetConfigError, match="Duplicate sample ids"):
        check_dataset_config(config=_config(dup, tmp_path))


# ----------------------------------------------------------------------------- image track
def test_notebook_dfire_example_is_image_only_and_separate(mock_ucf, mock_dfire, tmp_path):
    ns = _exec_notebook_dataset_cells(mock_dfire)
    entries = [{k: v for k, v in d.items() if k != "enabled"} for d in ns["REAL_IMAGE_DATASETS"]]
    res = prepare_dataset(config=_config(entries, tmp_path / "img"))
    man = res["manifest"]
    assert man["modality"] == "image" and set(man["classes"]) == {"fire_smoke", "normal"}
    assert "image-level" in json.dumps(man["datasets"][0]["options"])
    report = (tmp_path / "img" / "dataset_report.md").read_text()
    assert "no temporal annotations" in report
    # an image dataset may not be pooled with video data
    video = {"type": "folder", "source": "v", "flat_label": "normal", "info": INFO_OK,
             "root": str(mock_ucf / "UCF-Crime" / "Training-Normal-Videos-Part-1")}
    with pytest.raises(DatasetConfigError, match="separate runs"):
        check_dataset_config(config=_config(entries + [video], tmp_path))


def test_image_track_rejects_temporal_models_and_trains_mean(mock_dfire, tmp_path):
    ns = _exec_notebook_dataset_cells(mock_dfire)
    entries = [{k: v for k, v in d.items() if k != "enabled"} for d in ns["REAL_IMAGE_DATASETS"]]
    res = prepare_dataset(config=_config(entries, tmp_path / "img"))
    with pytest.raises(ValueError, match="image-level"):
        train(config=_train_cfg(tmp_path, res["manifest_path"], mode="tsm"))
    out = train(config=_train_cfg(tmp_path, res["manifest_path"], mode="mean"))
    di = read_artifact(out["best_model"])["provenance"]["dataset_information"]
    assert di["modality"] == "image" and di["datasets"][0]["info"]["name"] == "D-Fire"


def test_yolo_adapter_label_folder_and_missing_label_policy(tmp_path):
    _images(tmp_path, labelled_negatives=False)
    base = dict(images_dir=tmp_path / "D-Fire/train/images", labels_dir=tmp_path / "D-Fire/train/labels")
    skipped = YoloImageAdapter(source="d", **base)
    got = skipped.load()
    assert {s.label for s in got} == {"fire_smoke"} and any("skipped" in w for w in skipped.warnings)
    neg = YoloImageAdapter(source="d", missing_label="negative", **base).load()
    assert {s.label for s in neg} == {"fire_smoke", "normal"}
    with pytest.raises(FileNotFoundError, match="Label folder"):
        YoloImageAdapter(images_dir=base["images_dir"], labels_dir=tmp_path / "wrong").load()
    other = tmp_path / "other_labels"
    other.mkdir()
    with pytest.raises(DatasetConfigError, match="None of the"):
        YoloImageAdapter(images_dir=base["images_dir"], labels_dir=other).load()


# ----------------------------------------------------------------------------- provenance
def test_dataset_provenance_reaches_manifest_report_and_artifact(mock_ucf, tmp_path):
    ns = _exec_notebook_dataset_cells(mock_ucf)
    entries = [{k: v for k, v in d.items() if k != "enabled"}
               for d in ns["REAL_VIDEO_DATASETS"] if d.get("enabled", True)]
    res = prepare_dataset(config=_config(entries, tmp_path / "prep"))
    # train from the saved MANIFEST (the notebook workflow): provenance must still be recorded
    out = train(config=_train_cfg(tmp_path, res["manifest_path"], mode="mean"))
    di = read_artifact(out["best_model"])["provenance"]["dataset_information"]
    assert di["modality"] == "video" and len(di["datasets"]) == len(entries)
    first = di["datasets"][0]
    assert first["info"]["name"] == "UCF-Crime" and first["info"]["license"] == "test fixture"
    assert first["options"]["class_map"]["Fighting"] == "violence"
    # and the evaluation report states it
    from g3e_vision.evaluation.reports import evaluate_model
    evaluate_model(out["best_model"], res["manifest_path"], tmp_path / "eval", run_benchmark=False)
    text = (tmp_path / "eval" / "report.md").read_text()
    assert "Data provenance" in text and "UCF-Crime" in text and "test fixture" in text
    assert "WARNING" not in text
    # evaluating against a manifest with DIFFERENT classes fails with a clear error ...
    other = tmp_path / "otherdata"
    for c in ("a", "b", "c"):
        _videos(other / c, c, 4)
    res2 = prepare_dataset(config=_config(
        [{"type": "folder", "source": "o", "root": str(other),
          "info": {**INFO_OK, "name": "OtherSet"}}], tmp_path / "prep2"))
    with pytest.raises(ValueError, match="not in class_names"):
        evaluate_model(out["best_model"], res2["manifest_path"], tmp_path / "eval2", run_benchmark=False)
    # ... and a manifest with the SAME classes but another dataset shows a visible warning
    same = tmp_path / "samecls"
    for c in ("abnormal_activity", "normal", "violence"):
        _videos(same / c, c, 4)
    res3 = prepare_dataset(config=_config(
        [{"type": "folder", "source": "s", "root": str(same),
          "info": {**INFO_OK, "name": "OtherSet"}}], tmp_path / "prep3"))
    evaluate_model(out["best_model"], res3["manifest_path"], tmp_path / "eval3", run_benchmark=False)
    warn = (tmp_path / "eval3" / "report.md").read_text()
    assert "WARNING" in warn and "OtherSet" in warn and "UCF-Crime" in warn


def test_manifest_reload_keeps_metadata(mock_ucf, tmp_path):
    ns = _exec_notebook_dataset_cells(mock_ucf)
    entries = [{k: v for k, v in d.items() if k != "enabled"}
               for d in ns["REAL_VIDEO_DATASETS"] if d.get("enabled", True)]
    res = prepare_dataset(config=_config(entries, tmp_path / "p"))
    again = load_manifest(res["manifest_path"])
    assert again["datasets"][0]["info"]["source_url"].startswith("https://www.crcv.ucf.edu")
    assert again["seed"] == 3


# ----------------------------------------------------------------------------- offline loading
def test_loading_an_artifact_never_downloads_pretrained_weights(trained_run, tmp_path, monkeypatch):
    import g3e_vision.models.backbone as bb

    payload = read_artifact(trained_run["best_model"])
    payload["model_config"]["pretrained_backbone"] = True
    torch.save(payload, tmp_path / "m.pt")
    real = bb.mobilenet_v3_small

    def guard(weights=None, **kw):
        assert weights is None, "a weight download was attempted while loading an artifact"
        return real(weights=None, **kw)

    monkeypatch.setattr(bb, "mobilenet_v3_small", guard)
    assert load_model(tmp_path / "m.pt", device="cpu").class_names
    with pytest.raises(AssertionError):  # the guard really detects a download attempt
        G3EVisionModel(ModelConfig(pretrained_backbone=True))


# ----------------------------------------------------------------------------- notebook guards
def test_notebook_has_no_silent_synthetic_fallback():
    cells = _nb_cells()
    gen = next(c for c in cells if "make_synthetic_dataset" in c)
    assert gen.lstrip().startswith("if DATA_MODE == \"synthetic\":")
    prep = next(c for c in cells if "prepare_dataset(" in c)
    assert "DATASET_CONFIG" in prep and "is not None" in prep
    assert "synthetic-demo" not in prep and "synthetic_data" not in prep
    assert 'DATA_MODE == "synthetic"' in prep  # cross-check of sources vs mode
    train_cell = next(c for c in cells if "def run(" in c)
    assert "MANIFEST_PATH" in train_cell
    assert "SYNTH_DIR" not in train_cell and "synthetic_data" not in train_cell  # mode only picks sizes
    # exactly one place defines the synthetic dataset name
    assert sum("synthetic-demo" in c for c in cells) == 1
    # outputs of the two modes are separated
    assert "RUN_ROOT = f\"{OUT_ROOT}/{DATA_MODE}_{TRACK}\"" in "\n".join(cells)
    real = next(c for c in cells if "check_dataset_config(" in c)
    assert 'DATA_MODE == "real"' in real and "require_dataset_info" in real
