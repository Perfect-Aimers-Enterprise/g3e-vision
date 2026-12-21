"""G3E Vision
Evaluation driver: predictions -> metrics -> figures -> results folder -> report.md.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Reports only quantities computed from real predictions. Test-split results must be
produced only after model selection is finished.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

import g3e_vision
from g3e_vision.artifact import now_iso
from g3e_vision.data.datasets import ClipDataset
from g3e_vision.data.splitting import load_manifest
from g3e_vision.evaluation import plots
from g3e_vision.evaluation.benchmark import benchmark_model
from g3e_vision.evaluation.metrics import (
    classification_metrics,
    collect_predictions,
    curve_metrics,
)
from g3e_vision.inference.loader import load_model


def evaluate_model(
    model_path: str | Path,
    manifest_path: str | Path,
    out_dir: str | Path,
    split: str = "test",
    batch_size: int = 16,
    device: str = "auto",
    run_benchmark: bool = True,
    history_path: str | Path | None = None,
    normal_class: str = "normal",
    benchmark_runs: int = 20,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lm = load_model(model_path, device=device)
    if lm.backend != "pytorch":
        raise ValueError("evaluate currently supports .pt artifacts; export to ONNX afterwards.")
    manifest = load_manifest(manifest_path)
    names = lm.class_names
    ds = ClipDataset(manifest["splits"][split], names, lm.num_frames, lm.input_size,
                     lm.preprocessing["mean"], lm.preprocessing["std"], train=False)
    if len(ds) == 0:
        raise RuntimeError(f"Split '{split}' is empty.")
    y, pred, probs, loss = collect_predictions(
        lm.model, DataLoader(ds, batch_size=batch_size, shuffle=False), lm.device)
    m = classification_metrics(y, pred, names)
    m.update(curve_metrics(y, probs, names))
    m["loss"] = loss
    m["split_evaluated"] = split
    cm = np.array(m["confusion_matrix"])

    plots.plot_confusion(cm, names, out / "confusion_matrix.png")
    plots.plot_confusion(cm, names, out / "confusion_matrix_normalised.png", normalise=True)
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(names), comments="")
    plots.plot_per_class(m, out / "per_class_performance.png")
    plots.plot_roc_pr(y, probs, names, out)
    plots.plot_confidence(probs, y, out / "confidence_distribution.png")
    m["ece"] = plots.plot_reliability(y, probs, out / "reliability_diagram.png")
    m["threshold_analysis"] = plots.plot_threshold_analysis(
        y, probs, names, normal_class, out / "threshold_analysis.png")
    plots.plot_class_distribution(
        {s: dict(Counter(x["label"] for x in manifest["splits"][s])) for s in
         ("train", "val", "test")}, out / "class_distribution.png")
    hist = None
    if history_path and Path(history_path).exists():
        hist = json.loads(Path(history_path).read_text())
        plots.plot_training_curves(hist, out / "training_curves.png")

    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "path", "true", "pred", "confidence"] + [f"p_{n}" for n in names])
        for s, t, p, pr in zip(ds.samples, y, pred, probs):
            w.writerow([s["id"], s["path"], names[t], names[p], f"{pr[p]:.5f}"]
                       + [f"{v:.5f}" for v in pr])

    bench = None
    if run_benchmark:
        bench = benchmark_model(model_path, runs=benchmark_runs)
        (out / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    _write_report(out / "report.md", lm, m, bench, manifest, split)
    return {"metrics": m, "benchmark": bench, "out_dir": str(out)}


def _fmt(v) -> str:
    return "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def _write_report(path: Path, lm, m: dict, bench: dict | None, manifest: dict, split: str) -> None:
    L = [f"# Evaluation report - {g3e_vision.PROJECT_NAME}", "",
         f"_Generated {now_iso()} by g3e-vision {g3e_vision.__version__} "
         f"(author: {g3e_vision.__author__})._", "",
         "> All figures below are computed from this run's actual predictions. Outputs are model "
         "predictions that require human review.", "",
         "## Model", "", "```", lm.provenance_summary(), "```", "",
         f"## Metrics on the **{split}** split ({m['n_samples']} samples)", "",
         "| metric | value |", "|---|---|"]
    for k in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro",
              "specificity_macro", "f1_macro", "f1_micro", "f1_weighted", "mcc",
              "cohen_kappa", "ece", "loss"):
        L.append(f"| {k} | {_fmt(m.get(k))} |")
    L += ["", "### Per class", "", "| class | precision | recall | specificity | F1 | support |",
          "|---|---|---|---|---|---|"]
    for c, d in m["per_class"].items():
        L.append(f"| {c} | {_fmt(d['precision'])} | {_fmt(d['recall'])} | "
                 f"{_fmt(d['specificity'])} | {_fmt(d['f1'])} | {d['support']} |")
    L += ["", "### One-vs-rest ROC-AUC / average precision", "",
          "| class | ROC-AUC | AP |", "|---|---|---|"]
    for c in m["roc_auc"]:
        L.append(f"| {c} | {_fmt(m['roc_auc'][c])} | {_fmt(m['average_precision'][c])} |")
    di = lm.provenance.get("dataset_information", {}) or {}
    L += ["", "## Data provenance", "",
          f"Modality: **{di.get('modality') or manifest.get('modality') or 'unknown'}**", ""]
    for d in (di.get("datasets") or manifest.get("datasets") or []):
        info = d.get("info", {})
        L.append(f"- **{info.get('name', d.get('source'))}** - source: {info.get('source_url', 'NOT PROVIDED')}; "
                 f"licence/terms: {info.get('license', 'NOT PROVIDED')}; citation: "
                 f"{info.get('citation', 'NOT PROVIDED')}; class mapping/options: "
                 f"`{d.get('options')}`")
    if not (di.get("datasets") or manifest.get("datasets")):
        L.append("- No dataset metadata recorded (artifact or manifest created by an older version).")
    trained = {d.get("info", {}).get("name") for d in (di.get("datasets") or [])}
    evaled = {d.get("info", {}).get("name") for d in (manifest.get("datasets") or [])}
    if trained and evaled and trained != evaled:
        L += ["", f"> **WARNING:** the model was trained on {sorted(map(str, trained))} but this "
                  f"manifest describes {sorted(map(str, evaled))}. Check that you are evaluating "
                  "the right data."]
    if (di.get("modality") or manifest.get("modality")) == "image":
        L += ["", "> Image-level data: no temporal annotation exists, images were fed as static "
                  "clips, and the metrics below are image-classification metrics, not video "
                  "anomaly detection metrics."]
    L += ["", "## Dataset split", "", f"seed {manifest['seed']}, ratios {manifest['ratios']}", ""]
    for s in ("train", "val", "test"):
        L.append(f"- {s}: {len(manifest['splits'][s])} samples")
    if bench:
        L += ["", "## Efficiency (measured on this machine only)", "",
              f"- Parameters: {bench['parameters']:,}",
              f"- Model file: {bench['model_file_mb']:.2f} MB",
              f"- MACs per clip: {_fmt(bench['macs_per_clip'])}",
              f"- CPU latency per clip: {bench['cpu']['mean_ms']:.1f} ms "
              f"({bench['cpu']['clips_per_second']:.1f} clips/s)",
              f"- GPU: {'not measured (no CUDA device)' if not bench['gpu'] else bench['gpu']}",
              f"- Hardware: {bench['hardware']['platform']}, {bench['hardware']['cpu_count']} CPUs"]
    L += ["", "## Limitations", "",
          "- Video-level or image-level classification metrics only. Frame-level anomaly metrics "
          "(ROC-AUC, event precision/recall, false alerts per hour, detection delay) are NOT "
          "reported here because they require frame-level annotations.",
          "- Efficiency numbers apply to the benchmarked hardware, not to other devices."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
