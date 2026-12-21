"""Data ingestion, validation, splitting and loading."""

from g3e_vision.data.adapters import (
    CSVAdapter,
    FolderAdapter,
    Sample,
    YoloImageAdapter,
    build_adapter,
)
from g3e_vision.data.datasets import ClipDataset
from g3e_vision.data.splitting import (
    load_manifest,
    save_manifest,
    split_by_group,
    verify_no_leakage,
)
from g3e_vision.data.validation import build_report, save_report, validate_samples

__all__ = [
    "CSVAdapter",
    "FolderAdapter",
    "Sample",
    "YoloImageAdapter",
    "build_adapter",
    "ClipDataset",
    "load_manifest",
    "save_manifest",
    "split_by_group",
    "verify_no_leakage",
    "build_report",
    "save_report",
    "validate_samples",
]
