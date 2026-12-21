"""G3E Vision
Classification, calibration and video-anomaly metrics.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Metrics that need annotations the dataset does not provide (e.g. frame-level
labels) are separate functions and are only called when such labels exist.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn import metrics as skm
from torch.utils.data import DataLoader


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Run the model over a loader. Returns (y_true, y_pred, probs, mean_loss)."""
    model.eval()
    ys, probs, losses, n = [], [], 0.0, 0
    for x, y in loader:
        logits = model(x.to(device)).float().cpu()
        losses += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        n += len(y)
        probs.append(torch.softmax(logits, dim=-1).numpy())
        ys.append(y.numpy())
    y_true = np.concatenate(ys) if ys else np.zeros(0, dtype=int)
    p = np.concatenate(probs) if probs else np.zeros((0, 0))
    return y_true, (p.argmax(1) if len(p) else y_true), p, losses / max(n, 1)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    return skm.confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> dict:
    k = len(class_names)
    labels = list(range(k))
    cm = confusion(y_true, y_pred, k)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        specificity = np.where(tn + fp > 0, tn / (tn + fp), np.nan)
    p, r, f1, support = skm.precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    out = {
        "n_samples": int(len(y_true)),
        "accuracy": float(skm.accuracy_score(y_true, y_pred)) if len(y_true) else None,
        "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_pred))
        if len(y_true) else None,
        "precision_macro": float(skm.precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "recall_macro": float(skm.recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "specificity_macro": float(np.nanmean(specificity)) if np.isfinite(specificity).any() else None,
        "f1_macro": float(skm.f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "f1_micro": float(skm.f1_score(y_true, y_pred, average="micro", labels=labels, zero_division=0)),
        "f1_weighted": float(skm.f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)),
        "mcc": float(skm.matthews_corrcoef(y_true, y_pred)) if len(y_true) else None,
        "cohen_kappa": float(skm.cohen_kappa_score(y_true, y_pred, labels=labels))
        if len(y_true) else None,
        "per_class": {
            class_names[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f1[i]),
                "specificity": None if np.isnan(specificity[i]) else float(specificity[i]),
                "support": int(support[i]),
            }
            for i in labels
        },
        "confusion_matrix": cm.tolist(),
    }
    return out


def curve_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    """One-vs-rest ROC-AUC and average precision per class (skips absent classes)."""
    out: dict = {"roc_auc": {}, "average_precision": {}}
    for i, name in enumerate(class_names):
        pos = (y_true == i).astype(int)
        if pos.sum() == 0 or pos.sum() == len(pos):
            out["roc_auc"][name] = None
            out["average_precision"][name] = None
            continue
        out["roc_auc"][name] = float(skm.roc_auc_score(pos, probs[:, i]))
        out["average_precision"][name] = float(skm.average_precision_score(pos, probs[:, i]))
    return out


def expected_calibration_error(
    y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> tuple[float, dict]:
    """ECE using top-label confidence. Returns (ece, bin statistics for plotting)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bins: dict[str, list] = {"confidence": [], "accuracy": [], "count": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
        bins["confidence"].append(float(conf[m].mean()))
        bins["accuracy"].append(float(correct[m].mean()))
        bins["count"].append(int(m.sum()))
    return float(ece), bins


# ---------------------------------------------------------------------------
# Video anomaly metrics (require FRAME-LEVEL ground truth)
# ---------------------------------------------------------------------------

def frame_level_auc_ap(frame_labels: np.ndarray, frame_scores: np.ndarray) -> dict:
    if len(np.unique(frame_labels)) < 2:
        return {"roc_auc": None, "average_precision": None}
    return {
        "roc_auc": float(skm.roc_auc_score(frame_labels, frame_scores)),
        "average_precision": float(skm.average_precision_score(frame_labels, frame_scores)),
    }


def binary_events(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of True as [start, end) index pairs."""
    m = np.asarray(mask).astype(bool)
    padded = np.concatenate([[False], m, [False]])
    d = np.diff(padded.astype(int))
    return list(zip(np.where(d == 1)[0].tolist(), np.where(d == -1)[0].tolist()))


def event_level_metrics(
    frame_labels: np.ndarray,
    alarm: np.ndarray,
    fps: float,
    min_overlap_frames: int = 1,
) -> dict:
    """Event precision/recall, false alerts per hour and mean detection delay.

    A ground-truth event is detected if any predicted alarm event overlaps it by
    >= ``min_overlap_frames``. A predicted event overlapping no ground-truth event is
    a false alert. Detection delay is measured from ground-truth start to the first
    alarmed frame inside the event, in seconds.
    """
    gt = binary_events(frame_labels)
    pr = binary_events(alarm)

    def overlap(a: tuple[int, int], b: tuple[int, int]) -> int:
        return max(0, min(a[1], b[1]) - max(a[0], b[0]))

    detected, delays = 0, []
    for g in gt:
        hits = [p for p in pr if overlap(g, p) >= min_overlap_frames]
        if hits:
            detected += 1
            first = min(max(p[0], g[0]) for p in hits)
            delays.append((first - g[0]) / fps)
    true_alerts = sum(1 for p in pr if any(overlap(p, g) >= min_overlap_frames for g in gt))
    false_alerts = len(pr) - true_alerts
    hours = len(frame_labels) / fps / 3600.0
    return {
        "n_gt_events": len(gt),
        "n_pred_events": len(pr),
        "event_recall": detected / len(gt) if gt else None,
        "event_precision": true_alerts / len(pr) if pr else None,
        "false_alerts": false_alerts,
        "false_alerts_per_hour": false_alerts / hours if hours > 0 else None,
        "mean_detection_delay_s": float(np.mean(delays)) if delays else None,
    }


def threshold_sweep(
    y_true_binary: np.ndarray, scores: np.ndarray, thresholds: np.ndarray | None = None
) -> list[dict]:
    """Precision/recall/F1 at each decision threshold (tune on VALIDATION data only)."""
    th = np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds
    rows = []
    for t in th:
        pred = scores >= t
        tp = int(((pred == 1) & (y_true_binary == 1)).sum())
        fp = int(((pred == 1) & (y_true_binary == 0)).sum())
        fn = int(((pred == 0) & (y_true_binary == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"threshold": float(t), "precision": prec, "recall": rec, "f1": f1})
    return rows
