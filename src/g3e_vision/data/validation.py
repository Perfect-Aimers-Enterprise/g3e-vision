"""G3E Vision
Dataset validation and reporting.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from g3e_vision.data.adapters import Sample
from g3e_vision.data.preprocessing import count_video_frames, read_image


def validate_samples(samples: list[Sample]) -> tuple[list[Sample], list[dict]]:
    """Return (valid_samples, invalid_records). Unreadable files are excluded."""
    valid, invalid = [], []
    for s in samples:
        try:
            if s.kind == "video":
                n = count_video_frames(s.path)
                if n <= 0:
                    raise OSError("video has no decodable frames")
            else:
                read_image(s.path)
            valid.append(s)
        except Exception as e:  # noqa: BLE001
            invalid.append({"path": s.path, "reason": str(e)})
    return valid, invalid


def build_report(
    samples: list[Sample],
    invalid: list[dict],
    manifest: dict | None = None,
    dataset_info: dict | None = None,
    count_frames: bool = True,
    datasets: list[dict] | None = None,
    modality: str | None = None,
) -> dict:
    per_class = Counter(s.label for s in samples)
    videos = [s for s in samples if s.kind == "video"]
    images = [s for s in samples if s.kind == "image"]
    total_frames = None
    if count_frames and videos:
        total_frames = sum(max(count_video_frames(s.path), 0) for s in videos)
    imbalance = None
    if per_class:
        imbalance = max(per_class.values()) / max(min(per_class.values()), 1)
    report: dict[str, Any] = {
        "total_samples": len(samples),
        "total_videos": len(videos),
        "total_images": len(images),
        "total_video_frames": total_frames,
        "samples_per_class": dict(per_class),
        "class_imbalance_ratio_max_over_min": imbalance,
        "invalid_files": invalid,
        "modality": modality,
        "datasets": datasets or [],
        "dataset_info": dataset_info
        or {"source": "NOT PROVIDED", "license": "NOT PROVIDED — verify before use/redistribution"},
        "notes": [],
    }
    if images and not videos:
        report["notes"].append(
            "Image-only dataset: image-level labels, no temporal annotations. Images become "
            "static clips (one frame repeated), so only spatial features can be learned. "
            "Do not report video anomaly metrics for this data."
        )
    if images:
        report["notes"].append(
            "Images without a group_regex are treated as independent groups; if several images "
            "come from one video, supply group_regex to avoid leakage."
        )
    if manifest is not None:
        report["split_counts"] = {
            name: {
                "samples": len(manifest["splits"][name]),
                "per_class": dict(Counter(s["label"] for s in manifest["splits"][name])),
                "groups": len({s["group"] for s in manifest["splits"][name]}),
            }
            for name in ("train", "val", "test")
        }
        report["split_seed"] = manifest["seed"]
        report["split_ratios"] = manifest["ratios"]
    return report


def save_report(report: dict, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Dataset report", ""]
    lines.append(f"- Total samples: {report['total_samples']}")
    lines.append(f"- Videos: {report['total_videos']}  Images: {report['total_images']}")
    lines.append(f"- Total video frames: {report['total_video_frames']}")
    lines.append(f"- Imbalance (max/min class): {report['class_imbalance_ratio_max_over_min']}")
    lines.append(f"- Invalid/unreadable files: {len(report['invalid_files'])}")
    lines += ["", "## Samples per class", ""]
    lines += [f"- {k}: {v}" for k, v in report["samples_per_class"].items()]
    if "split_counts" in report:
        lines += ["", "## Splits", ""]
        for name, d in report["split_counts"].items():
            lines.append(f"- {name}: {d['samples']} samples, {d['groups']} groups, {d['per_class']}")
    lines += ["", f"## Datasets used (modality: {report.get('modality')})", ""]
    for d in report.get("datasets", []):
        info = d.get("info", {})
        lines += [f"### {info.get('name', d['source'])}  (source id `{d['source']}`, adapter `{d['adapter']}`)",
                  f"- Source URL: {info.get('source_url', 'NOT PROVIDED')}",
                  f"- Licence / terms (as confirmed by the author of this run): {info.get('license', 'NOT PROVIDED')}",
                  f"- Citation: {info.get('citation', 'NOT PROVIDED')}",
                  f"- Class mapping / options: `{json.dumps(d.get('options'))}`",
                  f"- Samples: {d['n_samples']}  per label: {d['samples_per_label']}"]
        lines += [f"- WARNING: {w}" for w in d.get("warnings", [])]
        lines.append("")
    lines += ["## Free-form dataset_info", "", f"```json\n{json.dumps(report['dataset_info'], indent=2)}\n```"]
    if report["notes"]:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in report["notes"]]
    (out / "dataset_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
