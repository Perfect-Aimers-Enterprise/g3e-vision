"""G3E Vision
Report figures (matplotlib, headless).

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn import metrics as skm  # noqa: E402

from g3e_vision.evaluation.metrics import expected_calibration_error, threshold_sweep  # noqa: E402


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, names: list[str], out: Path, normalise: bool = False) -> None:
    m = cm.astype(float)
    if normalise:
        m = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(names) + 3, 1.0 * len(names) + 2.5))
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{m[i, j]:.2f}" if normalise else str(int(m[i, j])), ha="center",
                    va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    ax.set_title("Normalised confusion matrix" if normalise else "Confusion matrix")
    _save(fig, out)


def plot_training_curves(history: list[dict], out: Path) -> None:
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="validation")
    axes[0].set_title("Loss")
    axes[1].plot(ep, [h["val_accuracy"] for h in history], label="val accuracy")
    axes[1].plot(ep, [h["val_f1_macro"] for h in history], label="val macro F1")
    axes[1].set_title("Validation accuracy / macro F1")
    axes[2].plot(ep, [h["lr"] for h in history])
    axes[2].set_title("Learning rate")
    for a in axes:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    axes[0].legend()
    axes[1].legend()
    _save(fig, out)


def plot_roc_pr(y_true: np.ndarray, probs: np.ndarray, names: list[str], out_dir: Path) -> None:
    fig_r, ax_r = plt.subplots(figsize=(5.5, 5))
    fig_p, ax_p = plt.subplots(figsize=(5.5, 5))
    for i, n in enumerate(names):
        pos = (y_true == i).astype(int)
        if pos.sum() in (0, len(pos)):
            continue
        fpr, tpr, _ = skm.roc_curve(pos, probs[:, i])
        ax_r.plot(fpr, tpr, label=f"{n} (AUC {skm.auc(fpr, tpr):.3f})")
        pr, rc, _ = skm.precision_recall_curve(pos, probs[:, i])
        ax_p.plot(rc, pr, label=f"{n} (AP {skm.average_precision_score(pos, probs[:, i]):.3f})")
    ax_r.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_r.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (one-vs-rest)")
    ax_p.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (one-vs-rest)")
    for a in (ax_r, ax_p):
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    _save(fig_r, out_dir / "roc_curve.png")
    _save(fig_p, out_dir / "precision_recall.png")


def plot_per_class(metrics: dict, out: Path) -> None:
    names = list(metrics["per_class"])
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(1.4 * len(names) + 3, 4))
    for k, key in enumerate(("precision", "recall", "f1")):
        ax.bar(x + (k - 1) * 0.27, [metrics["per_class"][n][key] for n in names], 0.27, label=key)
    ax.set_xticks(x, names, rotation=20)
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Per-class performance")
    _save(fig, out)


def plot_class_distribution(counts_by_split: dict[str, dict[str, int]], out: Path) -> None:
    classes = sorted({c for d in counts_by_split.values() for c in d})
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(1.4 * len(classes) + 3, 4))
    for k, (split, d) in enumerate(counts_by_split.items()):
        ax.bar(x + (k - 1) * 0.27, [d.get(c, 0) for c in classes], 0.27, label=split)
    ax.set_xticks(x, classes, rotation=20)
    ax.legend()
    ax.set_title("Class distribution by split")
    _save(fig, out)


def plot_confidence(probs: np.ndarray, y_true: np.ndarray, out: Path) -> None:
    conf = probs.max(1)
    correct = probs.argmax(1) == y_true
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.hist([conf[correct], conf[~correct]], bins=20, range=(0, 1), stacked=True,
            label=["correct", "incorrect"], color=["tab:green", "tab:red"])
    ax.set(xlabel="Top-class confidence", ylabel="Samples", title="Confidence distribution")
    ax.legend()
    _save(fig, out)


def plot_reliability(y_true: np.ndarray, probs: np.ndarray, out: Path) -> float:
    ece, bins = expected_calibration_error(y_true, probs)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.plot(bins["confidence"], bins["accuracy"], "o-", label=f"model (ECE {ece:.3f})")
    ax.set(xlabel="Confidence", ylabel="Accuracy", title="Reliability diagram")
    ax.legend()
    _save(fig, out)
    return ece


def plot_threshold_analysis(
    y_true: np.ndarray, probs: np.ndarray, names: list[str], normal: str, out: Path
) -> list[dict]:
    """Event-vs-normal threshold analysis on the evaluated split (descriptive only)."""
    if normal not in names:
        return []
    n_idx = names.index(normal)
    pos = (y_true != n_idx).astype(int)
    score = 1.0 - probs[:, n_idx]
    rows = threshold_sweep(pos, score)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    t = [r["threshold"] for r in rows]
    for key in ("precision", "recall", "f1"):
        ax.plot(t, [r[key] for r in rows], label=key)
    ax.set(xlabel="Event-score threshold", title="Threshold analysis (event vs normal)")
    ax.legend()
    ax.grid(alpha=0.3)
    _save(fig, out)
    return rows
