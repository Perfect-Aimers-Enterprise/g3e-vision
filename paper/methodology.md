<!--AUTHOR-->
**Godsave Ogbidor Kawurem**, Independent Researcher, Nigeria.
<!--/AUTHOR-->

# Methodology (draft; must match the implemented code)

> Only the implemented method and the planned protocol are described. Result tables are intentionally empty until real experiments are run. Convert to the **IJCAI** template (LaTeX/Overleaf), 7 pages excluding references/appendix, double-blind - verify at https://deeplearningindaba.com/2027/call-for-papers/.

## 1. Problem and setting
Clip-level classification of short windows of video into `normal` and event classes (e.g. violence, fire/smoke), for offline CPU deployment.

## 2. Model
Input clip `x in R^{T x 3 x H x W}` (default T=8, H=W=112). A MobileNetV3-Small trunk (Howard et al., 2019) produces per-frame features `f_t in R^576`. Temporal modules: (a) *mean* pooling (spatial-only control); (b) single-layer *GRU* (Cho et al., 2014), last hidden state (128-d); (c) depthwise-separable temporal *convolution* (k=3) with pooling; (d) *TSM* (Lin et al., 2019): in each inverted-residual block that has a skip connection, 1/8 of the channels are shifted one step backward and 1/8 one step forward in time (zero padded) before the convolutional branch; features are then mean-pooled. A dropout + linear layer yields logits; confidence is the softmax probability.

## 3. Data protocol
Samples are grouped by original video; per class, groups are shuffled with a fixed seed and allocated 70/15/15 so no group appears in two splits (verified programmatically). Class weights come from the training split only. Validation data select the best epoch (macro-F1) and tune thresholds; the test split is evaluated once at the end. Image datasets (D-Fire) are used only for image-level fire/smoke classification with a derived label and are never used for video metrics.

## 4. Training
AdamW, cosine schedule, cross-entropy (optional focal loss), early stopping on validation macro-F1, seeds recorded, resumable checkpoints.

## 5. Inference-time event verification
A sliding buffer of T frames sampled every `frame_stride` source frames is classified every `infer_stride` samples. A non-normal prediction with confidence >= threshold is a candidate; `persistence` consecutive agreeing candidates confirm an event. Alerts have per-category cooldowns.

## 6. Metrics
Accuracy, balanced accuracy, precision/recall/specificity/F1 (macro, micro, weighted, per class), MCC, Cohen's kappa, one-vs-rest ROC-AUC and AP, expected calibration error. With frame-level labels only: frame ROC-AUC/AP, event precision/recall, false alerts per hour, detection delay. Efficiency: parameters, MACs, CPU/GPU latency, peak memory, model and quantised size.

## 7. Preliminary efficiency measurement (actual)
Measured with `scripts/efficiency_table.py` on a 2-vCPU development CPU, PyTorch 2.16 CPU, 112x112, 8 frames, 30 runs, random weights (latency does not depend on trained weights):

| Variant | Params | MACs/clip | CPU latency (mean) | File |
|---|---|---|---|---|
| mean | 928,162 | 122.8 M | 11.9 ms | 3.83 MB |
| GRU | 1,198,370 | 124.9 M | 11.9 ms | 4.91 MB |
| temporal conv | 1,003,426 | 123.4 M | 11.0 ms | 4.13 MB |
| TSM | 928,162 | 122.8 M | 10.9 ms | 3.83 MB |

Differences between variants are within run-to-run noise on this machine; no ranking is claimed. MAC counts come from PyTorch's FLOP counter (convolution/matmul operations only).

## 8. Accuracy results
_Not yet available. To be filled only from `results/<experiment>/metrics.json` produced by real runs._

## 9. Ablations (planned)
Spatial-only vs temporal vs alternative temporal vs full vs no verification (`persistence=1`) vs dynamic-int8.

## 10. Ethics and limitations (required by the call)
Surveillance analytics can harm privacy and amplify bias; outputs are predictions requiring human review; no facial recognition or identity-based classification; dataset licences must be honoured; false alerts have real costs. Limitations: public datasets may not reflect target environments; weak labels; clip-level model; efficiency measured on one machine; intrusion not modelled; no edge-device validation yet.

## 11. Use of AI assistance
AI tools assisted with code and drafting; the author is responsible for reviewing, verifying and approving all content. AI tools are not authors.
