"""G3E Vision
Dataset adapters: turn a dataset's native layout into a uniform list of Samples.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Adapters never download data. Public datasets have their own access terms and
licences; the user must obtain them and point an adapter at the local copy.

Every adapter records the dataset metadata the user supplies (``info``: name,
source_url, license, citation) and describes itself (``describe``) so that the split
manifest, the dataset report and the trained model artifact all carry the same
dataset provenance.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from g3e_vision.data.preprocessing import IMAGE_EXTS, VIDEO_EXTS

MEDIA_EXTS = VIDEO_EXTS | IMAGE_EXTS


class DatasetConfigError(ValueError):
    """A dataset path, layout or metadata problem. The message says how to fix it."""


@dataclass
class Sample:
    id: str
    group: str  # original recording/video; splitting is done at this level
    label: str
    path: str
    kind: str  # "video" | "image"
    source: str = "custom"

    def to_dict(self) -> dict:
        return asdict(self)


def _hidden(path: Path, root: Path) -> bool:
    return any(p.startswith(".") or p == "__MACOSX" for p in path.relative_to(root).parts)


def _kind(ext: str) -> str:
    return "video" if ext in VIDEO_EXTS else "image"


class _Adapter:
    adapter_name = "base"

    def __init__(self, source: str, info: dict | None) -> None:
        self.source = source
        self.info: dict[str, Any] = dict(info or {})
        self.warnings: list[str] = []
        self.spec: dict[str, Any] = {}

    def load(self) -> list[Sample]:  # pragma: no cover - interface
        raise NotImplementedError

    def describe(self, samples: list[Sample]) -> dict:
        kinds = {s.kind for s in samples}
        modality = next(iter(kinds)) if len(kinds) == 1 else "mixed"
        return {
            "adapter": self.adapter_name,
            "source": self.source,
            "info": self.info,
            "options": self.spec,
            "n_samples": len(samples),
            "samples_per_label": dict(Counter(s.label for s in samples)),
            "modality": modality,
            "folders_used": list(getattr(self, "folders_used", [])),
            "warnings": list(self.warnings),
        }


class FolderAdapter(_Adapter):
    """Videos and/or images on disk.

    Two layouts:

    * class folders (default): ``root/<class_folder>/<files...>``. ``class_map`` renames or
      merges folders into labels (``{"Fighting": "violence"}``); a value of ``None`` excludes
      the folder. ``unmapped`` decides what happens to folders not in ``class_map``
      (``keep`` their own name, ``skip`` them, or ``error``).
    * flat folder: set ``flat_label`` and every media file under ``root`` gets that label
      (e.g. a folder that contains only normal videos).

    Videos are their own group for splitting. Images are grouped with ``group_regex`` (first
    capture group) when given, e.g. to keep frames extracted from one video together;
    otherwise each image is its own group, which is recorded in the dataset report.
    """

    adapter_name = "folder"

    def __init__(
        self,
        root: str | Path,
        class_map: dict[str, str | None] | None = None,
        group_regex: str | None = None,
        source: str = "custom",
        info: dict | None = None,
        flat_label: str | None = None,
        unmapped: str = "keep",
        missing_classes_ok: bool = False,
    ) -> None:
        super().__init__(source, info)
        if unmapped not in ("keep", "skip", "error"):
            raise DatasetConfigError(f"unmapped must be keep|skip|error, got '{unmapped}'.")
        if flat_label and class_map:
            raise DatasetConfigError("Use either class_map (class folders) or flat_label, not both.")
        self.root = Path(root)
        self.class_map = dict(class_map or {})
        self.group_regex = re.compile(group_regex) if group_regex else None
        self.flat_label, self.unmapped = flat_label, unmapped
        self.missing_classes_ok = missing_classes_ok
        self.folders_used: list[str] = []
        self.spec = {"root": str(self.root), "class_map": self.class_map or None,
                     "flat_label": flat_label, "unmapped": unmapped,
                     "group_regex": group_regex}

    # ------------------------------------------------------------------
    def load(self) -> list[Sample]:
        if not self.root.exists():
            raise FileNotFoundError(
                f"Dataset root not found: {self.root} (source '{self.source}'). "
                "If it is on Google Drive, mount Drive first and check the path spelling."
            )
        if not self.root.is_dir():
            raise DatasetConfigError(f"Dataset root is not a folder: {self.root}")
        samples = self._load_flat() if self.flat_label else self._load_classes()
        if not samples:
            raise DatasetConfigError(
                f"No usable files found for source '{self.source}' under {self.root}. "
                f"Supported video types: {sorted(VIDEO_EXTS)}; image types: {sorted(IMAGE_EXTS)}."
            )
        return samples

    def _note_ignored(self, ignored: Counter) -> None:
        if ignored:
            self.warnings.append(
                "Ignored files with unsupported extensions: "
                + ", ".join(f"{e or '(none)'} x{n}" for e, n in sorted(ignored.items()))
            )

    def _load_flat(self) -> list[Sample]:
        samples: list[Sample] = []
        ignored: Counter = Counter()
        for f in sorted(self.root.rglob("*")):
            if not f.is_file() or _hidden(f, self.root):
                continue
            ext = f.suffix.lower()
            if ext not in MEDIA_EXTS:
                ignored[ext] += 1
                continue
            rel = f.relative_to(self.root).as_posix()
            stem = rel[: -len(f.suffix)] if f.suffix else rel
            samples.append(Sample(f"{self.source}:{rel}", f"{self.source}:{stem}",
                                  str(self.flat_label), str(f), _kind(ext), self.source))
        self._note_ignored(ignored)
        return samples

    def _load_classes(self) -> list[Sample]:
        dirs = [p for p in sorted(self.root.iterdir())
                if p.is_dir() and not p.name.startswith(".") and p.name != "__MACOSX"]
        if not dirs:
            loose = [f for f in self.root.iterdir()
                     if f.is_file() and f.suffix.lower() in MEDIA_EXTS]
            hint = (f"It contains {len(loose)} media file(s) directly in the root. If they all "
                    "belong to one class, set flat_label: <class name>."
                    if loose else "It contains no sub-folders and no media files.")
            raise DatasetConfigError(
                f"Unsupported layout under {self.root}: expected one sub-folder per class "
                f"(root/<class>/<videos or images>). {hint}")
        names = {d.name for d in dirs}
        missing = sorted(k for k in self.class_map if k not in names)
        if missing:
            msg = (f"class_map names folders that do not exist under {self.root}: {missing}. "
                   f"Folders found: {sorted(names)}.")
            if not self.missing_classes_ok:
                raise DatasetConfigError(
                    msg + " Fix the spelling, or set missing_classes_ok: true if you only "
                          "downloaded part of the dataset.")
            self.warnings.append(msg)
        samples: list[Sample] = []
        ignored: Counter = Counter()
        for d in dirs:
            label: str | None
            if d.name in self.class_map:
                label = self.class_map[d.name]
            elif self.class_map and self.unmapped == "skip":
                self.warnings.append(f"Folder '{d.name}' is not in class_map and was skipped.")
                continue
            elif self.class_map and self.unmapped == "error":
                raise DatasetConfigError(
                    f"Folder '{d.name}' under {self.root} is not in class_map (unmapped: error). "
                    f"Map it to a label, or to null to exclude it.")
            else:
                label = d.name
            if label is None:
                self.warnings.append(f"Folder '{d.name}' excluded by class_map (null).")
                continue
            n_before = len(samples)
            for f in sorted(d.rglob("*")):
                if not f.is_file() or _hidden(f, d):
                    continue
                ext = f.suffix.lower()
                if ext not in MEDIA_EXTS:
                    ignored[ext] += 1
                    continue
                rel = f.relative_to(d).as_posix()
                stem = rel[: -len(f.suffix)] if f.suffix else rel
                kind = _kind(ext)
                m = self.group_regex.search(f.stem) if (self.group_regex and kind == "image") else None
                group = f"{self.source}:{d.name}/{m.group(1) if m else stem}"
                samples.append(Sample(f"{self.source}:{d.name}/{rel}", group, str(label),
                                      str(f), kind, self.source))
            if len(samples) == n_before:
                self.warnings.append(f"Folder '{d.name}' has no usable media files.")
            else:
                self.folders_used.append(d.name)
        self._note_ignored(ignored)
        return samples


class CSVAdapter(_Adapter):
    """CSV with columns ``path,label[,group]``; paths relative to ``root``."""

    adapter_name = "csv"

    def __init__(self, csv_path: str | Path, root: str | Path = ".", source: str = "csv",
                 info: dict | None = None) -> None:
        super().__init__(source, info)
        self.csv_path, self.root = Path(csv_path), Path(root)
        self.spec = {"csv_path": str(self.csv_path), "root": str(self.root)}

    def load(self) -> list[Sample]:
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Annotation CSV not found: {self.csv_path}")
        samples: list[Sample] = []
        missing = 0
        with open(self.csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            if not {"path", "label"} <= cols:
                raise DatasetConfigError(
                    f"{self.csv_path} must have columns 'path' and 'label' (optional 'group'); "
                    f"found {sorted(cols)}.")
            for row in reader:
                p = Path(row["path"])
                full = p if p.is_absolute() else self.root / p
                if not full.is_file():
                    missing += 1
                    continue
                ext = full.suffix.lower()
                if ext not in MEDIA_EXTS:
                    missing += 1
                    continue
                samples.append(Sample(f"{self.source}:{row['path']}",
                                      f"{self.source}:{row.get('group') or row['path']}",
                                      row["label"], str(full), _kind(ext), self.source))
        if missing:
            self.warnings.append(f"{missing} CSV row(s) point to missing or unsupported files.")
        if not samples:
            raise DatasetConfigError(
                f"None of the rows in {self.csv_path} point to a usable file under {self.root}.")
        return samples


class YoloImageAdapter(_Adapter):
    """Image-level labels derived from YOLO box files (e.g. D-Fire).

    This is an IMAGE dataset: no temporal annotation exists. An image becomes
    ``positive_label`` if its label file lists at least one box, otherwise
    ``negative_label``. This derived label is coarser than the original detection
    annotation and is reported as such.

    ``missing_label`` decides what happens to an image with no label file: ``skip``
    (default, safe) excludes it; ``negative`` treats it as having no objects. Use
    ``negative`` only if the dataset documentation says negatives have no label file.
    """

    adapter_name = "yolo_images"

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        positive_label: str = "fire_smoke",
        negative_label: str = "normal",
        source: str = "yolo-images",
        info: dict | None = None,
        missing_label: str = "skip",
        group_regex: str | None = None,
    ) -> None:
        super().__init__(source, info)
        if missing_label not in ("skip", "negative"):
            raise DatasetConfigError(f"missing_label must be skip|negative, got '{missing_label}'.")
        self.images_dir, self.labels_dir = Path(images_dir), Path(labels_dir)
        self.positive_label, self.negative_label = positive_label, negative_label
        self.missing_label = missing_label
        self.group_regex = re.compile(group_regex) if group_regex else None
        self.spec = {"images_dir": str(self.images_dir), "labels_dir": str(self.labels_dir),
                     "positive_label": positive_label, "negative_label": negative_label,
                     "missing_label": missing_label, "group_regex": group_regex,
                     "label_derivation": "image-level: >=1 YOLO box -> positive, else negative"}

    def load(self) -> list[Sample]:
        if not self.images_dir.is_dir():
            raise FileNotFoundError(f"Image folder not found: {self.images_dir}")
        if not self.labels_dir.is_dir():
            raise FileNotFoundError(
                f"Label folder not found: {self.labels_dir}. Without it every image would be "
                f"labelled '{self.negative_label}'.")
        images = [p for p in sorted(self.images_dir.iterdir())
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")]
        if not images:
            raise DatasetConfigError(f"No images ({sorted(IMAGE_EXTS)}) found in {self.images_dir}.")
        samples: list[Sample] = []
        n_missing = 0
        for img in images:
            lab = self.labels_dir / f"{img.stem}.txt"
            if lab.is_file():
                has_box = lab.read_text().strip() != ""
            else:
                n_missing += 1
                if self.missing_label == "skip":
                    continue
                has_box = False
            m = self.group_regex.search(img.stem) if self.group_regex else None
            samples.append(Sample(
                f"{self.source}:{img.name}", f"{self.source}:{m.group(1) if m else img.stem}",
                self.positive_label if has_box else self.negative_label,
                str(img), "image", self.source))
        if n_missing == len(images):
            raise DatasetConfigError(
                f"None of the {len(images)} images in {self.images_dir} has a label file in "
                f"{self.labels_dir} (expected <image name>.txt). Check that the two folders match.")
        if n_missing:
            self.warnings.append(
                f"{n_missing} of {len(images)} images have no label file; "
                + ("they were skipped. If the dataset documentation says negatives have no label "
                   "file, set missing_label: negative." if self.missing_label == "skip"
                   else "they were treated as negatives (missing_label: negative)."))
        return samples


ADAPTERS = {"folder": FolderAdapter, "csv": CSVAdapter, "yolo_images": YoloImageAdapter}


def build_adapter(spec: dict):
    spec = dict(spec)
    kind = spec.pop("type", "folder")
    if kind not in ADAPTERS:
        raise DatasetConfigError(f"Unknown adapter '{kind}'. Available: {sorted(ADAPTERS)}")
    try:
        return ADAPTERS[kind](**spec)
    except TypeError as e:
        raise DatasetConfigError(f"Invalid options for adapter '{kind}': {e}") from e
