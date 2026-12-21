# Architecture

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.

## Two stages, one contract

```
TRAINING STAGE                                             INFERENCE STAGE
datasets -> adapters -> validation -> group split (70/15/15)    video file / webcam / stream
   -> ClipDataset -> G3EVisionModel -> Trainer                      -> frame buffer + stride
   -> evaluate (val: selection, test: final)                        -> LoadedModel.predict_frames
   -> best_model.pt  ==== portable artifact ====>  load_model  ->   -> temporal verification
                                                                    -> AlertManager / EventLogger / overlay
```

`g3e_vision/artifact.py` is the only shared contract. The inference package never imports `g3e_vision.training` (enforced by a test).

## Model (`models/`)

Clip input `(B, T, 3, H, W)` -> per-frame **MobileNetV3-Small** features (576-d) -> temporal module -> dropout + linear head -> logits over classes (including `normal`). Confidence is the softmax probability.

| `temporal_mode` | Where time is modelled | Extra parameters |
|---|---|---|
| `mean` | nowhere (spatial-only baseline: frame features averaged) | 0 |
| `gru` | single-layer GRU over frame features, last hidden state | ~0.27 M |
| `tconv` | depthwise-separable 1-D convolution over time + pooling | ~0.08 M |
| `tsm` | Temporal Shift Module inside the backbone's residual blocks; mean pooling after | 0 |

### Why this selection (and what is not claimed)

- MobileNetV3-Small gives a ~0.93 M-parameter spatial extractor that runs at ~12 ms per 8-frame 112x112 clip on a 2-vCPU CPU (measured, `results/efficiency_001`).
- TSM adds temporal modelling at zero parameters and (measured) negligible latency, which makes it the most interesting efficiency candidate; GRU and temporal convolution are the alternatives to compare against; `mean` is the control showing what temporal modelling adds.
- EfficientNet-Lite was considered but is not implemented; torchvision ships no Lite variant, so it would need an external dependency. It is listed as future work.
- **Which variant is best on real data is unknown until the ablation is run.** Do not claim novelty from using these components; the defensible contribution is a measured accuracy/efficiency/false-alert trade-off under constrained hardware (see `paper/methodology.md`).

### BatchNorm note (observed during development)
On a very small synthetic run (30 videos, 6 epochs) validation stayed at chance while train-mode accuracy was 100%: in eval mode all samples produced near-identical logits (std ~1e-5), i.e. the BatchNorm running statistics had not caught up. torchvision's MobileNetV3 uses BatchNorm momentum 0.01, so G3E Vision sets 0.1 (the PyTorch default). **That change alone did not cure the 6-epoch run**; validation recovered on a larger synthetic set (72 videos) after ~10 epochs. The root cause was not isolated further. Practical consequence: on small datasets train for enough steps, watch validation from the first epochs, and consider pretrained weights (`pretrained_backbone: true`).

## Event verification
`VideoDetector` marks a prediction `candidate` when a non-normal class reaches the threshold and `EVENT` after `persistence` consecutive agreeing inferences. `persistence=1` disables verification (the "without event verification" ablation).

## Intrusion
Intrusion (a person entering a restricted area) is a *spatial rule* (region/line crossing) more than a scene-level action class. A dedicated component (person/motion detection + polygon/line test) is more appropriate than adding a class to the classifier, and keeps the classifier free of identity analysis. **Not implemented yet.** The `intrusion` folder can still be trained as an ordinary class if you have labelled clips.

## Extensibility
New adapters: add a class with `load() -> list[Sample]` and register it in `data/adapters.py::ADAPTERS`. New temporal modules: add to `models/temporal.py::build_temporal`. New notifiers: subclass `alerts.Notifier`.
