"""G3E Vision
`dataset prepare` pipeline: adapt -> check -> validate -> split (group-level) -> report.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

The manifest written here is the single carrier of dataset provenance: it stores, for every
adapter, the dataset metadata supplied by the user (name, source_url, license, citation),
the class mapping and options, the sample counts and any warnings. Training copies it into
the model artifact, and evaluation prints it in the report.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

from g3e_vision.data.adapters import DatasetConfigError, Sample, build_adapter
from g3e_vision.data.splitting import save_manifest, split_by_group
from g3e_vision.data.validation import build_report, save_report, validate_samples
from g3e_vision.utils.config import deep_update, load_yaml
from g3e_vision.utils.logging import get_logger

INFO_KEYS = ("name", "source_url", "license", "citation")
_PLACEHOLDER = re.compile(r"^\s*(REPLACE_WITH|TODO|NOT PROVIDED|<)", re.I)

DEFAULT_DATASET_CONFIG: dict = {
    "adapters": [],  # no implicit dataset: a missing adapters list is an error
    "split": {"ratios": [0.70, 0.15, 0.15], "seed": 42},
    "output_dir": "data_prepared",
    "dataset_info": {},
    "count_frames": True,
    "require_dataset_info": False,  # True for real data: name/source_url/license/citation
    "allow_mixed_modalities": False,
    "min_groups_per_class": 3,
    "allow_small_classes": False,
}


def info_problems(info: dict | None) -> list[str]:
    """Names of the required metadata fields that are missing or still placeholders."""
    bad = []
    for k in INFO_KEYS:
        v = (info or {}).get(k)
        if not isinstance(v, str) or not v.strip() or _PLACEHOLDER.match(v):
            bad.append(k)
    return bad


def _merged(config_path: str | Path | None, config: dict | None) -> dict:
    user = config if config is not None else (load_yaml(config_path) if config_path else {})
    cfg = deep_update(DEFAULT_DATASET_CONFIG, user)
    if "adapter" in user and "adapters" not in user:
        cfg["adapters"] = [user["adapter"]]
    return cfg


def _collect(cfg: dict) -> tuple[list[Sample], list[dict], str]:
    specs = [dict(s) for s in cfg["adapters"] if s.get("enabled", True)]
    if not specs:
        raise DatasetConfigError(
            "No dataset adapters are configured (or all are disabled). Add at least one entry "
            "under 'adapters'; G3E Vision never falls back to a default or synthetic dataset.")
    samples: list[Sample] = []
    datasets: list[dict] = []
    for spec in specs:
        spec.pop("enabled", None)
        adapter = build_adapter(spec)
        if cfg.get("require_dataset_info"):
            bad = info_problems(adapter.info)
            if bad:
                raise DatasetConfigError(
                    f"Dataset '{adapter.source}' is missing metadata: {bad}. Under 'info' provide "
                    f"{list(INFO_KEYS)} with what you actually confirmed (for the licence, quote "
                    "the terms or write e.g. 'none stated on the project page, checked <date>'). "
                    "Placeholders such as REPLACE_WITH_... are not accepted.")
        found = adapter.load()
        datasets.append(adapter.describe(found))
        samples += found
    ids = [s.id for s in samples]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise DatasetConfigError(
            f"Duplicate sample ids (e.g. {dup[:3]}). Give every adapter a distinct 'source' name.")
    kinds = {s.kind for s in samples}
    modality = next(iter(kinds)) if len(kinds) == 1 else "mixed"
    if modality == "mixed" and not cfg.get("allow_mixed_modalities"):
        raise DatasetConfigError(
            "This configuration mixes video and image datasets. Keep them in separate runs: "
            "image-level annotations (e.g. D-Fire) carry no temporal information and must not "
            "be pooled with temporal video data. (Override only with allow_mixed_modalities: "
            "true if you understand the consequences.)")
    return samples, datasets, modality


def _check_classes(samples: list[Sample], cfg: dict) -> None:
    groups: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        groups[s.label].add(s.group)
    if len(groups) < 2:
        raise DatasetConfigError(
            f"Only one class found ({sorted(groups)}). Classification needs at least two; check "
            "class_map, flat_label and that a 'normal' source is included.")
    need = int(cfg["min_groups_per_class"])
    small = {k: len(v) for k, v in groups.items() if len(v) < need}
    if small and not cfg.get("allow_small_classes"):
        raise DatasetConfigError(
            f"Classes with fewer than {need} independent videos/groups: {small}. A 70/15/15 split "
            "would leave validation or test empty for them. Add data, merge classes, or set "
            "allow_small_classes: true to proceed anyway.")


def check_dataset_config(config_path: str | Path | None = None, config: dict | None = None) -> dict:
    """Validate paths, layout, mapping and metadata without writing anything or splitting."""
    cfg = _merged(config_path, config)
    samples, datasets, modality = _collect(cfg)
    _check_classes(samples, cfg)
    return {
        "modality": modality,
        "n_samples": len(samples),
        "labels": {k: sum(1 for s in samples if s.label == k) for k in sorted({s.label for s in samples})},
        "datasets": datasets,
    }


def prepare_dataset(config_path: str | Path | None = None, config: dict | None = None) -> dict:
    cfg = _merged(config_path, config)
    log = get_logger()
    samples, datasets, modality = _collect(cfg)
    log.info("Found %d samples (%s) from %d dataset(s)", len(samples), modality, len(datasets))
    for d in datasets:
        for w in d["warnings"]:
            log.warning("[%s] %s", d["source"], w)
    valid, invalid = validate_samples(samples)
    if invalid:
        log.warning("%d unreadable files excluded (see dataset_report)", len(invalid))
    if not valid:
        raise DatasetConfigError("No readable samples found; check the dataset path and layout.")
    _check_classes(valid, cfg)
    ratios = tuple(cfg["split"]["ratios"])
    manifest = split_by_group(valid, ratios, seed=int(cfg["split"]["seed"]))  # type: ignore[arg-type]
    manifest["modality"] = modality
    manifest["datasets"] = datasets
    manifest["dataset_info"] = cfg.get("dataset_info") or {}
    out = Path(cfg["output_dir"])
    save_manifest(manifest, out / "split_manifest.json")
    report = build_report(valid, invalid, manifest, cfg.get("dataset_info"),
                          cfg.get("count_frames", True), datasets=datasets, modality=modality)
    save_report(report, out)
    log.info("Manifest and report written to %s", out)
    return {"manifest": manifest, "report": report, "manifest_path": str(out / "split_manifest.json")}
