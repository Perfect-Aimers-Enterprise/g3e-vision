# G3E Vision

**G3E Vision is a lightweight computer vision research and deployment framework for visual anomaly and event detection, with an emphasis on efficient temporal modelling, portable model artifacts, and offline inference.**

Created and maintained by **Godsave Ogbidor Kawurem** (Independent Researcher, Nigeria).
Copyright (c) 2026 Godsave Ogbidor Kawurem. Licensed under MIT (see `LICENSE`).

| | |
|---|---|
| Repository | `REPLACE_WITH_GITHUB_REPOSITORY` _(author to fill in)_ |
| Project website | `REPLACE_WITH_PROJECT_WEBSITE` _(author to fill in)_ |
| Version | 0.1.0 (alpha) |

> **Detections are model predictions that require human review.** G3E Vision performs no facial recognition and no identity-based analysis.

---

## Project status (read this first)

| Status | Items |
|---|---|
| **Implemented and unit-tested** (on synthetic data) | Dataset adapters (folder, CSV, YOLO-image), validation + report, leakage-free 70/15/15 split, four model variants (`mean`, `gru`, `tconv`, `tsm`), training (checkpoints, resume, early stopping, AMP code path, TensorBoard), portable artifacts with provenance, `load_model`, ONNX export + ONNX Runtime loading, evaluation + plots + benchmark, video-file inference, alerts (cooldown, evidence images, JSONL log), CLI |
| **Measured** | Parameters, MACs, CPU latency and dynamic-int8 size for each variant on a 2-vCPU CPU (`results/efficiency_001`) |
| **Experimentally verified on real datasets** | **Nothing yet.** No accuracy claim is made for any real-world category. |
| **Experimental / not validated** | RTSP/network streams, live webcam display (error path only tested; no camera available in development), Hugging Face loading, CUDA/AMP path (no GPU in development), e-mail and webhook notifiers, dynamic quantisation accuracy |
| **Planned** | Region-of-interest intrusion component, static int8 quantisation, edge-device benchmarks, adapters for temporal annotations (UCF-Crime test annotations), real-dataset ablations |

Initial target categories: violence, intrusion, abnormal activity, fire/smoke. Only categories for which labelled data you supply are trained. **Intrusion** is *not* handled by a dedicated component yet (see `docs/ARCHITECTURE.md`).

## Training a model vs using a trained model

These are two separate stages connected only by a **model artifact file**:

```
datasets -> prepare/split -> train -> evaluate -> best_model.pt  (artifact)
                                                      |
              load_model("best_model.pt") -> VideoDetector -> video file / webcam / stream
```

Train **once**; reuse the artifact for any number of videos or cameras. Connecting a new camera never retrains anything. The inference side does not import any training code (this is tested).

## Installation

```bash
# from a clone (works today)
pip install -e .
# or straight from GitHub once you have published the repo
pip install git+https://github.com/USERNAME/g3e-vision.git   # replace USERNAME

# optional extras
pip install -e ".[onnx,tensorboard,hf]"
```

`pip install g3e-vision` will work **only after** you publish the package to PyPI (see "Releasing" below). PyTorch CPU wheels: https://pytorch.org/get-started/locally/

## Dataset preparation

```
dataset/
├── violence/            # videos (.mp4/.avi/...) or images
├── intrusion/
├── abnormal_activity/
├── fire_smoke/
└── normal/
```

```bash
g3e-vision dataset prepare --config configs/dataset.yaml
```

Each adapter entry carries its own `info` (name, source_url, licence/terms, citation) and, where needed, a `class_map`/`flat_label`. For real data set `require_dataset_info: true`: preparation then **refuses** placeholder or missing metadata. There is no implicit default dataset: an empty `adapters` list is an error. Video and image datasets cannot be mixed in one run (`allow_mixed_modalities`). See `configs/dataset.yaml`.

Produces `split_manifest.json` and `dataset_report.md/json` (modality, per-dataset name/source/licence/citation/class mapping, videos, images, frames, per-class and per-split counts, imbalance, unreadable files, warnings). The split is **by original video** (stratified, seeded, default 70/15/15) so frames of one video never straddle splits. Images are grouped with `group_regex` if several come from one video. See `docs/DATASETS.md` for UCF-Crime, XD-Violence, ShanghaiTech and D-Fire notes. **Datasets are never downloaded automatically and are never redistributed.**

## Training

```bash
g3e-vision train --config configs/train.yaml             # new run
g3e-vision train --config configs/train.yaml --resume auto   # continue after interruption
tensorboard --logdir results/experiment_001/tensorboard
```

Outputs in `results/<experiment>/`: `best_model.pt` (portable artifact), `checkpoints/last.pt`, `history.json`, `config.json`, `split_manifest.json`. Model selection and early stopping use the **validation** split only.

## Evaluation

```bash
g3e-vision evaluate --model results/experiment_001/best_model.pt \  # --manifest is required
  --manifest results/experiment_001/split_manifest.json \
  --history results/experiment_001/history.json --out results/experiment_001/eval --split test
```

Writes `metrics.json`, `predictions.csv`, confusion matrices (png/csv), ROC, precision-recall, per-class, confidence, reliability, threshold and class-distribution plots, `benchmark.json` and `report.md`. Run the **test** split once, after model selection is finished.

## Model saving, loading and inspecting

```python
from g3e_vision import load_model

model = load_model("models/best_model.pt", device="auto")   # CPU fallback is automatic
print(model.provenance_summary())     # author, version, architecture, classes, timestamp
```

```bash
g3e-vision inspect --model models/best_model.pt
```

Optional remote hosting (never required): `load_model(source="huggingface", model_id="user/model")` (needs `pip install huggingface_hub`; experimental). Artifacts load with `torch.load(weights_only=True)`. See `docs/MODEL_ARTIFACTS.md`.

## Inference

```bash
# video file
g3e-vision detect --model models/best_model.pt --source videos/test.mp4 \
  --save-video out/annotated.mp4 --event-log out/events.jsonl
# webcam (index 0), live window, press q to quit
g3e-vision detect --model models/best_model.pt --source 0 --display
# network stream (experimental)
g3e-vision detect --model models/best_model.pt --source "rtsp://camera-address/stream"
```

```python
from g3e_vision import load_model, VideoDetector
detector = VideoDetector(load_model("models/best_model.pt"), threshold=0.6, persistence=2)
detector.run(source=0, display=True)
```

The overlay shows event, confidence, status (`warming_up`/`normal`/`candidate`/`EVENT`), FPS, the **media timestamp** (position in the video, not wall-clock time), alert state and a human-review notice. From the CLI, missing files, corrupt videos and unavailable cameras print an error and exit with status 1; from the Python API they raise `SourceError`.

`--display` needs a GUI build of OpenCV. The package depends on `opencv-python-headless`; for a live window run `pip uninstall opencv-python-headless && pip install opencv-python`. Start/stop/`set_model` are Python-API calls on `VideoDetector`; there is no graphical control panel.

**Latency vs accuracy.** `frame_stride` widens the time span of each clip; `infer_stride` runs the model less often (cheaper, later detection); `persistence` suppresses one-off false positives at the cost of delay; `threshold` trades precision for recall. Tune on validation data and measure on your hardware.

## Exporting and offline deployment

```bash
g3e-vision export --model models/best_model.pt --format onnx --out models/best_model.onnx
```

The ONNX file carries the original provenance and can be run with only `onnxruntime` + `numpy` (`docs/DEPLOYMENT.md`). After installation and with a local model, no internet is needed. Do not claim edge-device suitability until you have benchmarked on that device.

## Alerts

Configure `configs/inference.yaml` (camera id/name, location, optional GPS and contact, threshold, categories, cooldown, notifiers). Local JSONL logging and console/file notifiers need no internet; webhook/e-mail are optional, experimental providers. Default message: *"Potential security event detected. Camera: [CAMERA_ID]. Event: [EVENT]. Location: [LOCATION]. Time: [TIMESTAMP]. Confidence: [CONFIDENCE]. Please review the camera feed."* Cooldown and duplicate filtering prevent repeat alerts for one ongoing event.

## Google Colab

Open `notebooks/G3E_Vision_Colab.ipynb`. In the **Settings** cell choose:

| Setting | Values | Meaning |
|---|---|---|
| `DATA_MODE` | `"synthetic"` / `"real"` | `synthetic` generates toy videos (a **smoke test** only). `real` uses the dataset you describe in section 4b; the synthetic data is never generated or used. |
| `TRACK` | `"video"` / `"image"` | Temporal video clips, or image-level data (e.g. D-Fire). The two are kept separate; the image track trains only the spatial-only `mean` model. |

Real data: mount Drive, put your own copy of the dataset there, then edit the 4b cell (`DATASET_ROOT`, `info` with the **licence/terms you confirmed**, class mapping). The notebook never downloads a dataset and ships with licence placeholders that **must** be replaced; otherwise preparation stops with an error. The prepared manifest, dataset report and model artifact record the dataset name, source URL, licence, citation and class mapping. Sections 5-10 use that selection and never fall back to synthetic data. Outputs go to `results/<mode>_<track>/` so synthetic and real runs cannot overwrite each other. The UCF-Crime folder mapping in the notebook is from memory of the public layout and **must be checked against your copy**. See `docs/DATASETS.md`.

**What has been tested:** the whole notebook was executed locally (IPython, Drive/clone cells skipped) in synthetic mode end to end, and in real mode against *generated mock folders* that imitate the UCF-Crime and D-Fire layouts (prepare -> train -> evaluate -> ONNX -> reload -> inference, plus the error cases). **No real dataset was used; training on real data has not been tested.**

## Limitations

- No result on any real dataset has been produced yet; synthetic-data runs only demonstrate that the code works.
- Clip-level classification; frame-level anomaly metrics exist as functions but need frame-level annotations and a dataset adapter for them.
- Weakly labelled datasets (UCF-Crime, XD-Violence) need weak-supervision training that is not implemented; here they would be used with video-level labels only.
- Intrusion is not a dedicated component. Efficiency figures apply to the benchmarked hardware only.
- Not a certified safety or security product. Always keep a human in the loop.

## Research references

See `paper/references.bib` (each entry's verification status is noted). Key sources: UCF-Crime (Sultani et al., CVPR 2018), XD-Violence (Wu et al., ECCV 2020), ShanghaiTech (Luo et al., ICCV 2017), TSM (Lin et al., ICCV 2019), MobileNetV3 (Howard et al., ICCV 2019), AnomLite (Zvereva et al., 2025), D-Fire (Venâncio et al.).

## Citation

`CITATION.cff` is provided. Software citation template (**software, not a published paper**):

```bibtex
@software{kawurem_g3evision_2026,
  author  = {Kawurem, Godsave Ogbidor},
  title   = {{G3E Vision}},
  year    = {2026},
  version = {0.1.0},
  url     = {REPLACE_WITH_GITHUB_REPOSITORY}
}
```

## Releasing (you do this deliberately)

```bash
python -m build && twine check dist/*     # builds wheel + sdist
git init && git add . && git commit -m "Initial commit"
git remote add origin <YOUR_REPO_URL> && git push -u origin main
# publish to PyPI only when you decide: twine upload dist/*
```
Suggested GitHub description: *"Lightweight visual anomaly and event detection framework: efficient temporal models, portable artifacts, offline inference."* Topics: `computer-vision`, `anomaly-detection`, `pytorch`, `edge-ai`, `video-analytics`, `onnx`.
