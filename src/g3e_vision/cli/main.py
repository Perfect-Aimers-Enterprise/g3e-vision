"""G3E Vision
Command-line interface.

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.
"""

from __future__ import annotations

import argparse
import json
import sys

import g3e_vision

EPILOG = (
    f"G3E Vision {g3e_vision.__version__} - created and maintained by {g3e_vision.__author__}. "
    "Detections are model predictions that require human review."
)


def _cmd_dataset_prepare(a: argparse.Namespace) -> int:
    from g3e_vision.data.prepare import prepare_dataset

    r = prepare_dataset(a.config)
    rep = r["report"]
    print(json.dumps({"modality": rep["modality"], "samples": rep["total_samples"],
                      "per_class": rep["samples_per_class"],
                      "warnings": [w for d in rep["datasets"] for w in d["warnings"]],
                      "split_counts": {k: v["samples"] for k, v in rep["split_counts"].items()},
                      "manifest": r["manifest_path"]}, indent=2))
    return 0


def _cmd_train(a: argparse.Namespace) -> int:
    from g3e_vision.training.trainer import DEFAULT_TRAIN_CONFIG, train
    from g3e_vision.utils.config import load_config

    cfg = load_config(a.config, DEFAULT_TRAIN_CONFIG)
    if a.resume:
        cfg["training"]["resume"] = a.resume
    r = train(config=cfg)
    print(json.dumps({k: r[k] for k in ("run_dir", "best_model", "best_epoch",
                                        "best_val_metric", "parameters")}, indent=2))
    return 0


def _cmd_evaluate(a: argparse.Namespace) -> int:
    from g3e_vision.evaluation.reports import evaluate_model

    r = evaluate_model(a.model, a.manifest, a.out, split=a.split, device=a.device,
                       run_benchmark=not a.no_benchmark, history_path=a.history)
    m = r["metrics"]
    print(json.dumps({"split": a.split, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                      "out_dir": r["out_dir"]}, indent=2))
    return 0


def _cmd_export(a: argparse.Namespace) -> int:
    if a.format != "onnx":
        print("Only --format onnx is supported.", file=sys.stderr)
        return 2
    from g3e_vision.deployment.export import export_onnx

    print(export_onnx(a.model, a.out))
    return 0


def _cmd_inspect(a: argparse.Namespace) -> int:
    from g3e_vision.inference.loader import dumps_inspection

    print(dumps_inspection(a.model))
    return 0


def _cmd_benchmark(a: argparse.Namespace) -> int:
    from g3e_vision.evaluation.benchmark import benchmark_model

    print(json.dumps(benchmark_model(a.model, runs=a.runs), indent=2))
    return 0


def _cmd_detect(a: argparse.Namespace) -> int:
    from g3e_vision.alerts import AlertConfig, AlertManager, build_notifier
    from g3e_vision.inference import SourceError, VideoDetector, load_model
    from g3e_vision.utils.config import load_yaml

    cfg = load_yaml(a.config) if a.config else {}
    det_cfg = cfg.get("detector", {})
    alert_cfg = cfg.get("alerts", {})
    model = load_model(a.model, device=a.device)
    manager = None
    if alert_cfg.get("enabled", True):
        notifiers = [build_notifier(s) for s in alert_cfg.get("notifiers", [{"type": "console"}])]
        manager = AlertManager(AlertConfig.from_dict(alert_cfg), notifiers)
    det = VideoDetector(
        model,
        threshold=a.threshold if a.threshold is not None else det_cfg.get("threshold", 0.6),
        persistence=a.persistence if a.persistence is not None else det_cfg.get("persistence", 2),
        frame_stride=a.frame_stride if a.frame_stride is not None else det_cfg.get("frame_stride", 2),
        infer_stride=a.infer_stride if a.infer_stride is not None else det_cfg.get("infer_stride", 2),
        alert_manager=manager,
    )
    try:
        s = det.run(a.source, display=a.display, save_video=a.save_video,
                    event_log=a.event_log, max_frames=a.max_frames)
    except SourceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"frames": s["frames"], "inferences": s["inferences"],
                      "alerts": len(s["alerts"]), "processing_fps": round(s["fps"], 2),
                      "note": "predictions require human review"}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="g3e-vision",
        description="G3E Vision: lightweight visual anomaly and event detection framework.",
        epilog=EPILOG,
    )
    p.add_argument("--version", action="version",
                   version=f"g3e-vision {g3e_vision.__version__} (author: {g3e_vision.__author__})")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dataset", help="dataset utilities").add_subparsers(dest="sub", required=True)
    dp = d.add_parser("prepare", help="validate, split (70/15/15 by default) and report")
    dp.add_argument("--config", required=True)
    dp.set_defaults(func=_cmd_dataset_prepare)

    t = sub.add_parser("train", help="train a model (training stage)")
    t.add_argument("--config", required=True)
    t.add_argument("--resume", help="checkpoint path or 'auto'")
    t.set_defaults(func=_cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a trained model on a split")
    e.add_argument("--model", required=True)
    e.add_argument("--manifest", required=True, help="split_manifest.json from training/prepare")
    e.add_argument("--out", default="results/evaluation")
    e.add_argument("--split", default="test", choices=["train", "val", "test"])
    e.add_argument("--history", help="history.json to plot training curves")
    e.add_argument("--device", default="auto")
    e.add_argument("--no-benchmark", action="store_true")
    e.set_defaults(func=_cmd_evaluate)

    x = sub.add_parser("export", help="export a trained model")
    x.add_argument("--model", required=True)
    x.add_argument("--format", default="onnx")
    x.add_argument("--out")
    x.set_defaults(func=_cmd_export)

    i = sub.add_parser("inspect", help="show model provenance and configuration")
    i.add_argument("--model", required=True)
    i.set_defaults(func=_cmd_inspect)

    b = sub.add_parser("benchmark", help="measure parameters, size, MACs and latency")
    b.add_argument("--model", required=True)
    b.add_argument("--runs", type=int, default=20)
    b.set_defaults(func=_cmd_benchmark)

    dt = sub.add_parser("detect", help="run a trained model on a video file, webcam or stream "
                                       "(inference stage; no training)")
    dt.add_argument("--model", required=True)
    dt.add_argument("--source", required=True,
                    help="video path, webcam index (e.g. 0) or rtsp:// URL")
    dt.add_argument("--config", help="inference.yaml (detector + alerts)")
    dt.add_argument("--display", action="store_true", help="show a live window (press q to quit)")
    dt.add_argument("--save-video", help="write an annotated video")
    dt.add_argument("--event-log", help="write a JSONL event log")
    dt.add_argument("--threshold", type=float)
    dt.add_argument("--persistence", type=int)
    dt.add_argument("--frame-stride", type=int)
    dt.add_argument("--infer-stride", type=int)
    dt.add_argument("--max-frames", type=int)
    dt.add_argument("--device", default="auto")
    dt.set_defaults(func=_cmd_detect)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
