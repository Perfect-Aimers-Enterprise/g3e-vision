"""G3E Vision
Training loop: checkpoints, best-model selection, resume, early stopping, AMP,
TensorBoard (optional).

Author: Godsave Ogbidor Kawurem
Copyright (c) 2026 Godsave Ogbidor Kawurem.

Model selection and early stopping use the VALIDATION split only. The test split
is never touched here.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from g3e_vision.data.datasets import ClipDataset
from g3e_vision.data.prepare import prepare_dataset
from g3e_vision.data.preprocessing import default_preprocessing
from g3e_vision.data.splitting import load_manifest, save_manifest
from g3e_vision.evaluation.metrics import classification_metrics, collect_predictions
from g3e_vision.models.classifier import G3EVisionModel, ModelConfig, count_parameters
from g3e_vision.training.checkpoint import (
    load_checkpoint,
    save_artifact,
    save_checkpoint,
)
from g3e_vision.training.losses import build_loss, inverse_frequency_weights
from g3e_vision.training.optimizers import build_optimizer, build_scheduler
from g3e_vision.utils.config import load_config
from g3e_vision.utils.device import resolve_device
from g3e_vision.utils.logging import get_logger
from g3e_vision.utils.reproducibility import seed_everything

DEFAULT_TRAIN_CONFIG = {
    "experiment_name": "experiment_001",
    "output_dir": "results",
    "dataset": {
        "manifest": None,  # reuse an existing manifest; otherwise prepare from `config`
        "config": {},  # same keys as dataset.yaml
    },
    "model": {
        "class_names": "auto",
        "temporal_mode": "gru",
        "num_frames": 8,
        "input_size": [112, 112],
        "hidden_dim": 128,
        "dropout": 0.2,
        "pretrained_backbone": False,
    },
    "training": {
        "epochs": 20,
        "batch_size": 16,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "loss": "cross_entropy",
        "label_smoothing": 0.0,
        "class_weights": True,
        "num_workers": 0,
        "amp": True,
        "early_stopping_patience": 5,
        "monitor": "f1_macro",
        "seed": 42,
        "device": "auto",
        "tensorboard": True,
        "resume": None,
        "allow_temporal_on_images": False,
    },
}


def _loader(ds: ClipDataset, bs: int, shuffle: bool, workers: int) -> DataLoader:
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=False)


def train(config_path: str | Path | None = None, config: dict | None = None) -> dict:
    cfg = config if config is not None else load_config(config_path, DEFAULT_TRAIN_CONFIG)
    log = get_logger()
    tc = cfg["training"]
    seed_everything(int(tc["seed"]))
    device = resolve_device(tc["device"])
    log.info("Device: %s", device)

    run_dir = Path(cfg["output_dir"]) / cfg["experiment_name"]
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data -------------------------------------------------------------
    manifest_path = cfg["dataset"].get("manifest")
    dataset_info = (cfg["dataset"].get("config") or {}).get("dataset_info", {})
    if manifest_path:
        manifest = load_manifest(manifest_path)
    else:
        dcfg = dict(cfg["dataset"]["config"])
        dcfg.setdefault("output_dir", str(run_dir / "data"))
        from g3e_vision.data.prepare import DEFAULT_DATASET_CONFIG
        from g3e_vision.utils.config import deep_update

        manifest = prepare_dataset(config=deep_update(DEFAULT_DATASET_CONFIG, dcfg))["manifest"]
    save_manifest(manifest, run_dir / "split_manifest.json")

    # Dataset provenance comes from the manifest, so it is recorded even when an existing
    # manifest is reused (the common notebook workflow).
    dataset_information = {
        "modality": manifest.get("modality"),
        "datasets": manifest.get("datasets"),
        "dataset_info": manifest.get("dataset_info") or dataset_info,
        "split_seed": manifest["seed"],
        "split_ratios": manifest["ratios"],
        "classes": manifest["classes"],
        "manifest_file": "split_manifest.json",
    }
    if manifest.get("datasets") is None:
        log.warning("Manifest has no dataset metadata (created by an older version?).")

    mc = dict(cfg["model"])
    if (manifest.get("modality") == "image" and mc.get("temporal_mode", "gru") != "mean"
            and not tc.get("allow_temporal_on_images")):
        raise ValueError(
            "This is an image-level dataset: images become static clips (one frame repeated), so "
            f"temporal_mode '{mc.get('temporal_mode')}' cannot learn motion. Use temporal_mode: "
            "mean for image data (or set training.allow_temporal_on_images: true to override).")
    if mc.get("class_names") in (None, "auto"):
        mc["class_names"] = manifest["classes"]
    model_cfg = ModelConfig.from_dict(mc)
    prep = default_preprocessing(model_cfg.input_size)

    def make(split: str, train_mode: bool) -> ClipDataset:
        return ClipDataset(
            manifest["splits"][split], model_cfg.class_names, model_cfg.num_frames,
            model_cfg.input_size, prep["mean"], prep["std"], train=train_mode, seed=int(tc["seed"]),
        )

    ds_train, ds_val = make("train", True), make("val", False)
    if len(ds_train) == 0 or len(ds_val) == 0:
        raise RuntimeError("Train and validation splits must both be non-empty.")
    dl_train = _loader(ds_train, tc["batch_size"], True, tc["num_workers"])
    dl_val = _loader(ds_val, tc["batch_size"], False, tc["num_workers"])

    # ---- model / optimisation --------------------------------------------
    model = G3EVisionModel(model_cfg).to(device)
    n_params = count_parameters(model)
    log.info("Model %s: %.3fM parameters", model_cfg.temporal_mode, n_params / 1e6)
    train_labels = [ds_train.class_to_idx[s["label"]] for s in ds_train.samples]
    weights = None
    if tc["class_weights"]:
        weights = inverse_frequency_weights(train_labels, len(model_cfg.class_names)).to(device)
    criterion = build_loss(tc["loss"], weights, tc["label_smoothing"])
    optimizer = build_optimizer(tc["optimizer"], model.parameters(), tc["lr"], tc["weight_decay"])
    scheduler = build_scheduler(tc["scheduler"], optimizer, tc["epochs"])
    use_amp = bool(tc["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    writer = None
    if tc["tensorboard"]:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(str(run_dir / "tensorboard"))
        except Exception:  # noqa: BLE001 - tensorboard is optional
            log.info("TensorBoard not available; continuing without it.")

    # ---- resume -----------------------------------------------------------
    history: list[dict] = []
    start_epoch, best_metric, best_epoch, bad = 0, -float("inf"), -1, 0
    ckpt_dir = run_dir / "checkpoints"
    resume = tc.get("resume")
    if resume == "auto":
        resume = str(ckpt_dir / "last.pt") if (ckpt_dir / "last.pt").exists() else None
    if resume:
        ck = load_checkpoint(resume)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        if scheduler and ck["scheduler_state"]:
            scheduler.load_state_dict(ck["scheduler_state"])
        if use_amp and ck["scaler_state"]:
            scaler.load_state_dict(ck["scaler_state"])
        history, best_metric, best_epoch = ck["history"], ck["best_metric"], ck["best_epoch"]
        bad, start_epoch = ck["epochs_without_improvement"], ck["epoch"] + 1
        log.info("Resumed from %s at epoch %d", resume, start_epoch)

    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=str), encoding="utf-8")

    # ---- loop -------------------------------------------------------------
    monitor = tc["monitor"]
    for epoch in range(start_epoch, int(tc["epochs"])):
        t0 = time.time()
        model.train()
        loss_sum, n = 0.0, 0
        for x, y in dl_train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * len(y)
            n += len(y)
        if scheduler:
            scheduler.step()
        yv, pv, _, val_loss = collect_predictions(model, dl_val, device)
        vm = classification_metrics(yv, pv, model_cfg.class_names)
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(n, 1),
            "val_loss": val_loss,
            "val_accuracy": vm["accuracy"],
            "val_f1_macro": vm["f1_macro"],
            "val_balanced_accuracy": vm["balanced_accuracy"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - t0,
        }
        history.append(row)
        if writer:
            for k, v in row.items():
                if k not in ("epoch", "seconds") and v is not None:
                    writer.add_scalar(k, v, epoch)
        score = vm[monitor] if monitor in vm else -val_loss
        improved = score is not None and score > best_metric
        if improved:
            best_metric, best_epoch, bad = score, epoch, 0
            save_artifact(
                run_dir / "best_model.pt", model, model_cfg, prep,
                training_configuration={"model": cfg["model"], "training": tc,
                                        "seed": tc["seed"], "best_epoch": epoch},
                dataset_information=dataset_information,
                evaluation_metrics={"validation": {k: vm[k] for k in (
                    "accuracy", "balanced_accuracy", "f1_macro", "mcc")}},
            )
        else:
            bad += 1
        save_checkpoint(
            ckpt_dir / "last.pt", epoch=epoch, model=model, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler, model_config=model_cfg, history=history,
            best_metric=best_metric, best_epoch=best_epoch, epochs_without_improvement=bad,
        )
        log.info("epoch %d train_loss=%.4f val_loss=%.4f val_f1=%.4f%s", epoch,
                 row["train_loss"], val_loss, vm["f1_macro"], " *" if improved else "")
        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if tc["early_stopping_patience"] and bad >= int(tc["early_stopping_patience"]):
            log.info("Early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
            break

    if writer:
        writer.close()
    shutil.copy(ckpt_dir / "last.pt", ckpt_dir / "latest.pt")
    # Best checkpoint (resumable form) is exposed alongside the portable artifact.
    return {
        "run_dir": str(run_dir),
        "best_model": str(run_dir / "best_model.pt"),
        "best_epoch": best_epoch,
        "best_val_metric": {monitor: best_metric},
        "parameters": n_params,
        "history": history,
    }
