# G3E Vision - Study Guide

**Author:** Godsave Ogbidor Kawurem · Copyright (c) 2026 Godsave Ogbidor Kawurem

This guide is for defending the implementation, not just running it. It assumes you already know Python and PyTorch. Files are in the order data actually flows: **dataset -> preprocessing -> model -> temporal -> training -> checkpointing -> evaluation -> loading -> inference -> deployment**. For every file: what/why, key symbols, imports (who uses it / what it uses), data flow, what matters most, and what you should be able to say in a presentation.

How to use it: read the file, run the exercise at the end of its section, then explain the file aloud without looking. Import relationships below were generated from the code's own import graph.

---

## 0. The map

```
                utils/{config,device,logging,reproducibility}
data/adapters -> data/validation -> data/splitting -> data/prepare
data/preprocessing -> data/datasets
models/backbone -> models/temporal -> models/classifier
artifact.py (the contract)          training/{losses,optimizers,checkpoint,trainer}
evaluation/{metrics,plots,benchmark,reports}
inference/loader -> inference/{video,webcam,stream} -> inference/detector
alerts/{logging,notifications,manager}      deployment/{export,runtime,quantization}
cli/main.py (calls everything)
```

The single most important design fact: **`artifact.py` is the only thing training and inference share.** Training writes an artifact; inference reads one. `inference/` never imports `training/` (a test enforces this). If asked "can I use the model without your training code?", this is the answer.

---

## 1. Dataset preparation

### 1.1 `data/adapters.py`
1. **Does:** converts a dataset's native layout into a uniform `list[Sample]`.
2. **Why:** datasets differ (folders, CSV, YOLO boxes). Adapters isolate that mess so splitting/training see one format.
3. **Key symbols:** `Sample` (id, **group**, label, path, kind, source), `FolderAdapter`, `CSVAdapter`, `YoloImageAdapter`, `build_adapter`, `ADAPTERS`.
4. **Imported by:** `data/__init__`, `data/prepare`, `data/splitting`, `data/validation`. **Imports:** `data/preprocessing` (extension lists).
5. **Flow:** directory/CSV -> `Sample` objects. The `group` field is the original recording; it is what makes leakage-free splitting possible.
6. **Most important:** `group`. For videos the group is the video itself; for images use `group_regex` to tie frames from one video together. `YoloImageAdapter` *derives* an image-level label from "has any box" - coarser than the original annotation, and D-Fire has **no temporal labels**.
7. **Explain:** "Adapters never download data and never assume a format; weak/image/temporal annotations are different problems, so they stay different adapters."
8. **Revision 2:** adapters take `source`, `info` (name/source_url/license/citation), `class_map` (value `None` excludes a folder), `flat_label`, `unmapped` and `missing_classes_ok`; ids/groups are prefixed with the source name; problems raise `DatasetConfigError` with an actionable message. `describe()` feeds the per-dataset block of the report.
- **Exercise:** write an adapter for a CSV with columns `video,start,end,label` and decide what the `group` should be.

### 1.2 `data/validation.py`
1. Checks every file is readable and builds the dataset report. 2. A corrupt file would crash training hours in, or silently shrink classes. 3. `validate_samples`, `build_report`, `save_report`. 4. Used by `data/prepare`; uses `adapters`, `preprocessing`. 5. samples -> (valid, invalid) -> report dict -> `dataset_report.json/md`. 6. The report records imbalance (max/min class count), per-split counts, unreadable files, and the **source/licence you supply** (the code never invents it). 7. Say: "the report states what the data is and what it cannot support" (e.g. the image-only note forbidding video metrics).
- **Exercise:** add a check for videos shorter than `num_frames`.

### 1.3 `data/splitting.py`  (the scientific heart of the data side)
1. Group-level, class-stratified, seeded 70/15/15 split. 2. Splitting *frames* randomly puts near-identical frames in train and test; accuracy then measures memorisation. 3. `split_by_group`, `_allocate`, `verify_no_leakage`, `save_manifest`, `load_manifest`. 4. Used by `data/prepare`, `training/trainer`, `evaluation/reports`; uses `adapters`. 5. samples -> groups (assert one label per group) -> per class shuffle with `random.Random(seed)` -> slice by `_allocate` -> manifest JSON (`seed`, `ratios`, `classes`, `splits`). 6. Stratification is **per class over groups**, so with few groups ratios are approximate (rounded); `_allocate` guarantees non-empty val/test when a class has >= 3 groups. `verify_no_leakage` runs on every save *and* load. 7. Say: "the manifest is the experiment's identity: same manifest + seed = same split on any machine."
- **Exercise:** run with 4 groups per class and predict the split sizes by hand, then check.

### 1.4 `data/prepare.py`
Orchestrates adapters -> validate -> split -> manifest -> report (`prepare_dataset`). It is what `g3e-vision dataset prepare` and the trainer (inline) call. Imports adapters/splitting/validation/utils; imported by `trainer` and `cli`. Understand the config merge (`DEFAULT_DATASET_CONFIG` + YAML via `utils/config.deep_update`). Revision 2: no default dataset (empty `adapters` is an error); `require_dataset_info` + `info_problems` reject placeholder metadata; mixed video/image is rejected; each class needs >=2 classes and >=3 groups; `check_dataset_config` validates without splitting; the manifest carries `modality`, `datasets`, `dataset_info`, and the trainer copies these into the artifact (so training from a saved manifest keeps provenance).

### 1.5 `data/synthetic.py`
Generates tiny fake videos (slow square = normal, jerky flashes = violence, growing blob = fire_smoke) so tests and Colab demos run with no download. **Never report its numbers as results.** In the Colab notebook it is only used when `DATA_MODE == "synthetic"`. Uses `inference.video.fourcc`.

---

## 2. Preprocessing

### `data/preprocessing.py`
1. Frame sampling and tensor conversion, **shared by training and inference**. 2. If training and deployment normalised differently, the model would silently fail. 3. `uniform_indices`, `read_video_frames`, `frames_to_tensor`, `default_preprocessing`, `count_video_frames`. 4. Imported by `adapters`, `datasets`, `validation`, `loader`, `trainer`; imports only cv2/numpy/torch. 5. video -> N indices (segment centres, or random within each segment when `jitter`) -> BGR frames -> resize (INTER_AREA) -> RGB -> /255 -> (x-mean)/std -> `(T,3,H,W)`. 6. **TSN-style segment sampling**: split the video into T equal segments, take one frame per segment - covers the whole clip at fixed cost; jitter during training is temporal augmentation. Colour order (BGR from OpenCV -> RGB) is a classic bug. 7. Say: "the preprocessing config is saved in the artifact so inference reproduces it exactly."
- **Exercise:** call `uniform_indices(100, 8)` and `(100, 8, jitter=True)`; explain the difference.

### `data/datasets.py`
`ClipDataset(samples, class_names, num_frames, input_size, mean, std, train, seed)` returns `(clip, label_idx)`. Images become static clips (one frame repeated T times) - so image data only exercises the spatial path. Training mode: random flip (same flip for the whole clip - otherwise you create fake motion) and brightness gain; eval mode is deterministic.

---

## 3. Model architecture

### 3.1 `models/backbone.py`
1. Per-frame feature extractor (MobileNetV3-Small trunk) + the TSM operation. 2. Lightweight spatial features (~0.93 M params). 3. `temporal_shift`, `MobileNetV3SmallBackbone`, `_ShiftedBranch`. 4. Used by `models/classifier`; uses torchvision. 5. `(B*T,3,H,W)` -> features `(B*T,576)`. 6. **Temporal shift:** for a tensor `(B,T,C,H,W)`, move `C/8` channels one step toward the past, `C/8` toward the future (zero padded), keep the rest. Then the *ordinary* 2-D convolution mixes channels from neighbouring frames - temporal modelling with **0 extra parameters and 0 extra MACs**. We apply it inside the residual branch (`_ShiftedBranch`) so the skip path stays unshifted, as in the TSM paper's "residual shift". Also note the **BatchNorm momentum change** (0.01 -> 0.1): with torchvision's default, running statistics move slowly, and on a tiny 6-epoch run we saw chance-level validation with 100% train-mode accuracy (identical eval-mode logits across samples). The change alone did not fix that run; validation recovered with more data/epochs. Be ready to say the root cause was not fully isolated. 7. Say: "TSM trades temporal receptive field for free: each block sees ±1 frame, stacked blocks widen it."
- **Exercise:** `tests/test_model.py::test_temporal_shift_*` - modify `fold_div` to 4 and predict the changed slices.

### 3.2 `models/temporal.py`
Four aggregators on `(B,T,576)`: `MeanTemporal` (spatial-only control), `GRUTemporal` (last hidden state), `TemporalConv` (depthwise 1-D conv + pointwise + mean), `tsm` (aggregation = mean; the temporal work happens in the backbone). `build_temporal(mode, dim, hidden)`; each module exposes `out_dim`. **Why four:** the ablation needs a control (`mean`) and alternatives; naming `tsm` here makes the mode switch one string.

### 3.3 `models/classifier.py`
`ModelConfig` (dataclass; **everything needed to rebuild** the net; `to_dict/from_dict`), `G3EVisionModel.forward`: reshape `(B,T,...)` -> `(B*T,...)` -> backbone -> reshape `(B,T,D)` -> temporal -> dropout+linear. Used by training, loader, export, benchmark. Know why the reshape is needed (2-D conv on a flat batch of frames) and why TSM needs `n_segment == T` (it reshapes back).

---

## 4. Mathematics you must be able to write down

**Softmax / cross-entropy.** `p_c = e^{z_c} / sum_j e^{z_j}`; `L = -log p_y`. Class-weighted: multiply by `w_y = N / (K n_y)` (computed from the *train* split only - computing it on all data leaks).

**Focal loss.** `FL = -(1-p_t)^gamma log p_t`; down-weights easy examples; `gamma=0` = cross-entropy (`training/losses.py`).

**GRU.** `z_t = sigma(W_z x_t + U_z h_{t-1})`, `r_t = sigma(W_r x_t + U_r h_{t-1})`, `h~_t = tanh(W x_t + U(r_t * h_{t-1}))`, `h_t = (1-z_t) h_{t-1} + z_t h~_t`. We classify from the last `h_T`.

**Temporal shift.** For feature `X[b,t,c]`: `Y[t,c] = X[t+1,c]` for `c < C/8`; `X[t-1,c]` for `C/8 <= c < C/4`; `X[t,c]` otherwise; out-of-range = 0.

**Depthwise-separable temporal conv.** Per channel kernel `k` over time (params `C*k`), then 1x1 mixing (`C*H`).

**MACs.** conv: `H_out W_out C_in C_out k^2`; we count with PyTorch's FLOP counter and divide by 2 (FLOPs = 2·MACs).

**Metrics.** From the confusion matrix `TP, FP, FN, TN` per class (one-vs-rest): precision `TP/(TP+FP)`, recall `TP/(TP+FN)`, specificity `TN/(TN+FP)`, `F1 = 2PR/(P+R)`; macro-F1 averages classes equally (use it when classes are imbalanced), micro pools counts, weighted uses support. Balanced accuracy = mean recall. **MCC** `= (TP·TN-FP·FN)/sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))` (multiclass generalisation in sklearn). **Cohen's kappa** `= (p_o - p_e)/(1-p_e)`: agreement beyond chance. **ROC-AUC** = P(score of random positive > random negative). **AP** = area under precision-recall (more informative under imbalance). **ECE** `= sum_b (n_b/N)|acc_b - conf_b|`.

**Video-anomaly metrics** (need frame labels): frame ROC-AUC/AP over per-frame scores; event recall = detected GT events / GT events; event precision = true alerts / alerts; false alerts per hour = false alerts / duration(h); detection delay = (first alarmed frame in event - event start)/fps.

---

## 5. Training

### 5.1 `training/losses.py`, `training/optimizers.py`
Factories: `build_loss`, `inverse_frequency_weights`, `FocalLoss`; `build_optimizer` (AdamW default, decoupled weight decay), `build_scheduler` (cosine anneals lr to 0 over epochs). Small files; know *why* AdamW (decoupled decay) and what cosine does.

### 5.2 `training/trainer.py`
1. The whole training run. 2. Reproducible, interruptible, validation-driven. 3. `train`, `DEFAULT_TRAIN_CONFIG`. 4. Imported by `training/__init__`, `cli`; imports data, models, evaluation.metrics, losses, optimizers, checkpoint, artifact, utils. 5. Flow: config -> manifest (reuse or prepare) -> class names from data -> datasets/loaders -> model -> loss (train-only weights) -> optimizer/scheduler/AMP scaler -> optional resume -> per epoch: train, validate -> **best by validation macro-F1** -> write `best_model.pt` (artifact) + `checkpoints/last.pt` -> early stopping. 6. Critical points: (a) the test split is never loaded here; (b) AMP is enabled only on CUDA; (c) the resume path restores optimizer, scheduler, scaler, history, best metric and the early-stopping counter, so training genuinely continues (tested); (d) `device=auto` falls back to CPU. 7. Say: "model selection uses validation only; test is touched once, by `evaluate`."
- **Exercise:** set `early_stopping_patience: 2` and explain from `history.json` when and why it stopped.

### 5.3 `training/checkpoint.py` and `artifact.py`
Two different files. **Checkpoint** (`last.pt`): optimizer/scheduler/epoch/history - to *resume*; written to a `.tmp` then atomically renamed so an interruption cannot corrupt the previous one. **Artifact** (`artifact.py`): weights + `model_config` + `preprocessing` + `provenance` - to *use*. `save_artifact`, `read_artifact` (loads with `weights_only=True`: only tensors and plain containers, so loading cannot execute pickled code), `attach_metrics` (adds metrics to a copy, never overwrites author/version/created_at), `build_provenance`. `training/checkpoint.py` re-exports the artifact functions for older imports. Presentation line: "the artifact is self-describing; nothing is inferred from filenames."

---

## 6. Evaluation

### 6.1 `evaluation/metrics.py`
Pure functions over arrays: `collect_predictions` (the one place that runs the model), `classification_metrics`, `curve_metrics`, `expected_calibration_error`, `frame_level_auc_ap`, `binary_events`, `event_level_metrics`, `threshold_sweep`. Metrics that need frame labels are separate so they cannot be called by accident on video-level data. Tests check them against hand-computed values. Important: specificity per class is one-vs-rest; absent classes yield `None`, not zero.

### 6.2 `evaluation/plots.py`, `reports.py`, `benchmark.py`
`plots`: confusion (raw/normalised), curves, per-class, class distribution, confidence histogram (correct vs incorrect), reliability diagram, threshold analysis. `reports.evaluate_model`: load artifact -> run on a split -> metrics -> figures -> `predictions.csv` -> `benchmark.json` -> `report.md`. The report's limitations section is generated automatically. `benchmark`: parameters, file size, MACs, latency (warm-up, mean/median/p95), peak RSS, GPU memory if CUDA, dynamic-int8 size/latency - **all measured on the machine running it**. Presentation line: "threshold analysis on the test split is descriptive; the operating threshold must be chosen on validation data."

---

## 7. Model loading

### `inference/loader.py`
`load_model(source, device, ...)` -> `LoadedModel` (model, config, preprocessing, provenance, device, backend). `.pt` -> rebuild `G3EVisionModel(ModelConfig.from_dict(...))` -> load state; `.onnx` -> `deployment.runtime`; `source="huggingface"` -> `hf_hub_download` then the same safe local loader (optional dependency, experimental). `predict_frames` applies the *saved* preprocessing. `inspect_model` reads provenance without building the network. Imports `artifact`, `data.preprocessing`, `models.classifier`, `utils.device`. Exercise: load an artifact from another folder in a fresh `python -I` process (the test does this).

---

## 8. Video inference

### 8.1 `inference/video.py`, `webcam.py`, `stream.py`
`FrameSource` interface (`read`, `release`, `fps`, `is_live`); `VideoFileSource`, `WebcamSource(index)`, `StreamSource(url)` (TCP RTSP hint, reconnect attempts, credentials redacted in messages). All failures raise `SourceError` with an actionable message. Adding a new source = implement the interface; the detector does not change. **Streams are unvalidated against real cameras; webcam was only tested through its error path (no camera in development).**

### 8.2 `inference/detector.py`
1. `VideoDetector`: sliding-window classifier + temporal verification. 2. Turns a clip classifier into a live detector without retraining. 3. `open_source`, `VideoDetector.iter_detections/run/annotate/set_model/stop`. 4. Imports loader, video/webcam/stream, alerts, utils; imported by the package root and CLI. 5. Flow: read frame -> every `frame_stride`-th frame is resized into a ring buffer (`deque(maxlen=T)`) -> when full and every `infer_stride` samples run the model -> label/confidence -> **verification**: positive = non-normal and `conf >= threshold`; same label repeated `persistence` times => `EVENT` (else `candidate`) -> `AlertManager` -> overlay/video/log. 6. The three knobs and their trade-offs (stride widens temporal context but coarsens motion; infer_stride saves compute but delays detection; persistence cuts false alerts but adds delay). Time base: file replay uses `frame_index/fps`, live uses wall-clock, so cooldown logic is identical in both. 7. Say: "the same loaded model serves any source; the detector is stateless with respect to training."
- **Exercise:** run with `persistence=1` vs `3` on a video and compare the event log.

### 8.3 `alerts/`
`EventLogger` (append-only JSONL), notifiers (`console`, `file` default; `webhook`, `email` optional/experimental), `AlertManager` (threshold, monitored categories, cooldown, evidence image, a failing notifier never stops detection). The message template matches the specification. No identity analysis anywhere. **Important nuance:** the cooldown is per category and applies to repeats *and* new events within the window - state this honestly if asked.

---

## 9. Deployment

### `deployment/export.py`, `runtime.py`, `quantization.py`
`export_onnx`: loads the artifact, exports with batch 1 (GRU-safe), writes provenance/config/preprocessing into ONNX `metadata_props` (original author untouched), then **verifies** ONNX vs PyTorch output within 1e-3. `runtime.OnnxModel/load_onnx_model` give ONNX the same `LoadedModel` interface. `quantization`: PyTorch dynamic int8 for Linear/GRU only - for a conv network expect little gain; accuracy after quantisation is **not** evaluated; the eager API is deprecated upstream. Know why: weights-only int8 on a handful of layers cannot speed up convolutions.

### `cli/main.py`
`argparse` sub-commands: `dataset prepare`, `train`, `evaluate`, `export`, `inspect`, `benchmark`, `detect`. It only wires arguments to library functions (lazy imports keep `--version` fast). Errors return exit code 1 with a message.

### `utils/`
`config` (YAML + deep merge), `device` (`auto` -> CUDA only if a tensor can actually be created, else CPU), `reproducibility` (`seed_everything`), `logging`. Note that seeding makes runs *repeatable on the same hardware*, not bit-identical across hardware.

---

## 10. Defending the research claims (what you may and may not say)

- **May say:** a leakage-free protocol; a modular lightweight model family; measured parameters/MACs/latency for each variant on a stated CPU (`paper/methodology.md` table); portable artifact with provenance; offline inference; verified ONNX export.
- **May not say (yet):** any accuracy on a real dataset; that TSM beats GRU; that the system detects intrusion; edge-device suitability; that quantisation preserves accuracy; novelty from the components themselves (MobileNet, GRU and TSM are prior work; related lightweight VAD work exists, e.g. AnomLite and Light-WVAD).
- **Likely reviewer questions:** why clip-level not frame-level? how are weak labels handled? is the split official? what are the false alerts per hour? how does latency scale on real edge hardware? Prepare an honest answer to each from the Limitations section.

## 11. Suggested study schedule
Day 1: sections 1-2 + `pytest tests/test_data.py`. Day 2: 3-4 + `test_model.py`. Day 3: 5 + a synthetic training run + resume. Day 4: 6-7 + read a generated `report.md`. Day 5: 8-9 + run `detect` with different strides. Day 6: re-derive the metrics by hand on a 6-sample example, then give a 10-minute talk.
