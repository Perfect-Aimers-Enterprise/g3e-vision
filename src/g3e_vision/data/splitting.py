"""G3E Vision
Leakage-free, stratified, reproducible train/val/test splitting at group
(original video / recording) level.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from g3e_vision.data.adapters import Sample

SPLITS = ("train", "val", "test")


def _allocate(n: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Number of groups per split for a class with ``n`` groups."""
    n_val = round(n * ratios[1])
    n_test = round(n * ratios[2])
    if n >= 3:  # make sure evaluation splits are non-empty when requested
        if ratios[1] > 0:
            n_val = max(1, n_val)
        if ratios[2] > 0:
            n_test = max(1, n_test)
    n_train = n - n_val - n_test
    while n_train < 1 and (n_val > 0 or n_test > 0) and n >= 1:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        n_train = n - n_val - n_test
    return n_train, n_val, n_test


def split_by_group(
    samples: list[Sample],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict:
    """Split so that every group lands entirely in one split, stratified by label."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")
    groups: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    group_label: dict[str, str] = {}
    for g, items in groups.items():
        labels = {s.label for s in items}
        if len(labels) != 1:
            raise ValueError(f"Group '{g}' has mixed labels {sorted(labels)}")
        group_label[g] = labels.pop()

    by_class: dict[str, list[str]] = defaultdict(list)
    for g, lab in sorted(group_label.items()):
        by_class[lab].append(g)

    rng = random.Random(seed)
    assignment: dict[str, str] = {}
    for lab in sorted(by_class):
        gs = by_class[lab][:]
        rng.shuffle(gs)
        n_train, n_val, n_test = _allocate(len(gs), ratios)
        for g in gs[:n_train]:
            assignment[g] = "train"
        for g in gs[n_train : n_train + n_val]:
            assignment[g] = "val"
        for g in gs[n_train + n_val :]:
            assignment[g] = "test"

    out: dict[str, list[dict]] = {name: [] for name in SPLITS}
    for s in samples:
        out[assignment[s.group]].append(s.to_dict())
    manifest = {
        "seed": seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "classes": sorted(by_class),
        "splits": out,
    }
    verify_no_leakage(manifest)
    return manifest


def verify_no_leakage(manifest: dict) -> None:
    """Raise if any group, sample id or file path appears in more than one split."""
    seen_group: dict[str, str] = {}
    seen_path: dict[str, str] = {}
    for name in SPLITS:
        for s in manifest["splits"][name]:
            for key, seen in (("group", seen_group), ("path", seen_path)):
                prev = seen.get(s[key])
                if prev is not None and prev != name:
                    raise AssertionError(
                        f"Data leakage: {key} '{s[key]}' appears in '{prev}' and '{name}'"
                    )
                seen[s[key]] = name


def save_manifest(manifest: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    verify_no_leakage(manifest)
    return manifest
