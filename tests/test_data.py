import pytest

from g3e_vision.data.adapters import FolderAdapter, Sample
from g3e_vision.data.splitting import split_by_group, verify_no_leakage
from g3e_vision.data.validation import build_report, validate_samples


def _samples(n_per_class=10, frames_per_video=3):
    out = []
    for c in ("a", "b"):
        for v in range(n_per_class):
            for f in range(frames_per_video):
                out.append(Sample(f"{c}{v}_{f}", f"{c}/v{v}", c, f"/x/{c}{v}_{f}.jpg", "image"))
    return out


def test_split_has_no_group_leakage_and_is_stratified():
    m = split_by_group(_samples(20), seed=3)
    verify_no_leakage(m)
    for split in ("train", "val", "test"):
        labels = {s["label"] for s in m["splits"][split]}
        assert labels == {"a", "b"}
    groups = {s: {x["group"] for x in m["splits"][s]} for s in ("train", "val", "test")}
    assert not (groups["train"] & groups["val"] or groups["train"] & groups["test"]
                or groups["val"] & groups["test"])


def test_default_ratio_is_70_15_15():
    m = split_by_group(_samples(20), seed=0)
    n = {k: len({s["group"] for s in v}) for k, v in m["splits"].items()}
    assert n == {"train": 28, "val": 6, "test": 6}


def test_split_is_reproducible_and_seed_dependent():
    a = split_by_group(_samples(20), seed=7)
    b = split_by_group(_samples(20), seed=7)
    c = split_by_group(_samples(20), seed=8)
    assert a["splits"] == b["splits"]
    assert a["splits"] != c["splits"]


def test_leakage_is_detected():
    m = split_by_group(_samples(10), seed=0)
    m["splits"]["test"].append(dict(m["splits"]["train"][0]))
    with pytest.raises(AssertionError):
        verify_no_leakage(m)


def test_bad_ratios_and_mixed_label_groups_rejected():
    with pytest.raises(ValueError):
        split_by_group(_samples(5), ratios=(0.5, 0.5, 0.5))
    bad = [Sample("1", "g", "a", "/p1", "image"), Sample("2", "g", "b", "/p2", "image")]
    with pytest.raises(ValueError):
        split_by_group(bad)


def test_validation_flags_unreadable_files(synth_root, tmp_path):
    samples = FolderAdapter(synth_root).load()
    broken = tmp_path / "normal" / "broken.avi"
    broken.parent.mkdir()
    broken.write_bytes(b"not a video")
    samples += FolderAdapter(tmp_path).load()
    valid, invalid = validate_samples(samples)
    assert len(invalid) == 1 and invalid[0]["path"].endswith("broken.avi")
    rep = build_report(valid, invalid, dataset_info={"license": "x"})
    assert rep["total_videos"] == len(valid) and len(rep["invalid_files"]) == 1
    assert set(rep["samples_per_class"]) == {"normal", "violence", "fire_smoke"}


def test_folder_adapter_missing_root():
    with pytest.raises(FileNotFoundError):
        FolderAdapter("/does/not/exist").load()
