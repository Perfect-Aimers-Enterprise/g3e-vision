# Deployment

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.

## Offline checklist
1. Install the package and its dependencies once (needs internet).
2. Copy `best_model.pt` (or `.onnx`) to the device.
3. Run `g3e-vision detect ...`. No network access is needed for classification, logging or local alerts. Network is used only by optional webhook/e-mail notifiers, remote model download and RTSP/HTTP streams.

## Running an exported model WITHOUT g3e-vision
```python
import numpy as np, cv2, onnxruntime as ort, json

sess = ort.InferenceSession("best_model.onnx", providers=["CPUExecutionProvider"])
meta = sess.get_modelmeta().custom_metadata_map
cfg  = json.loads(meta["g3e_model_config"])      # class_names, num_frames, input_size
prep = json.loads(meta["g3e_preprocessing"])     # mean, std, RGB
h, w = cfg["input_size"]

def preprocess(frames_bgr):                      # exactly num_frames frames
    x = np.stack([cv2.cvtColor(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB) for f in frames_bgr]).astype("float32") / 255
    x = (x - np.array(prep["mean"], "float32")) / np.array(prep["std"], "float32")
    return x.transpose(0, 3, 1, 2)[None]         # (1, T, 3, H, W)

logits = sess.run(None, {"clip": preprocess(frames)})[0][0]
probs = np.exp(logits - logits.max()); probs /= probs.sum()
print(cfg["class_names"][int(probs.argmax())], float(probs.max()))
```
The ONNX graph is exported with batch size 1 (a GRU limitation noted by PyTorch). Export is verified against PyTorch outputs at export time (tolerance 1e-3).

## Speed controls
`frame_stride`, `infer_stride`, `persistence`, `threshold` (see README). Benchmark with `g3e-vision benchmark --model ...` on the target machine.

## Quantisation (experimental)
`deployment/quantization.py` applies PyTorch dynamic int8 to Linear/GRU layers only. In the development measurement it shrank the GRU variant's weights (4.9 -> 4.1 MB) and gave no meaningful speed-up, as expected for a convolution-dominated network; **accuracy after quantisation has not been evaluated**. PyTorch's eager quantisation API is deprecated upstream; plan a migration (torchao / ONNX Runtime quantisation) before relying on it. Static int8 is not implemented.

## Edge devices
Not benchmarked. Measure on the actual device before making any claim.

## Alert hygiene
Do not commit real contacts, credentials or SMTP passwords; use environment variables or untracked `*.local.yaml` files. Every alert is a prediction to be reviewed by a person.
