<!--AUTHOR-->
# G3E Vision: Efficient Temporal Modelling for Lightweight, Offline Visual Event Detection

**Godsave Ogbidor Kawurem**
Independent Researcher, Nigeria.
<!-- TODO(author): add verified affiliation, e-mail and ORCID if you have them. Do not invent. -->
<!--/AUTHOR-->
<!--ANON-->
# Efficient Temporal Modelling for Lightweight, Offline Visual Event Detection
**Anonymous submission**
<!--/ANON-->

**Status: proposed-method abstract. No experimental results are claimed.** (Abstracts are due 20 Dec 2026 for reviewer planning and are not reviewed; the full paper is due 28 Dec 2026 - verify on the official call.)

## Abstract

Automated detection of violence, fire and other abnormal events in surveillance video could support human monitors, yet most deployed approaches either classify single frames, ignoring how activity unfolds over time, or rely on large models and cloud connectivity that are unavailable or costly in many resource-constrained settings. We study how much temporal information a very small model needs. We propose a modular clip-level event classifier built on a MobileNetV3-Small spatial feature extractor with interchangeable temporal modules: a parameter-free Temporal Shift Module (TSM) inserted into the backbone's residual blocks, a lightweight GRU, a depthwise-separable temporal convolution, and a spatial-only control. The model is deployed as a portable artifact that carries its own configuration and provenance, and runs offline on CPU with a sliding-window buffer, configurable frame and inference strides, and a temporal-persistence verifier intended to reduce false alerts.

Our evaluation protocol prevents data leakage by splitting at the level of original videos (70/15/15, stratified, seeded), using validation data only for model selection and threshold tuning and reporting test results once. We plan to evaluate on public datasets with verified terms, including UCF-Crime and XD-Violence for video-level event classification and D-Fire for image-level fire/smoke, reporting accuracy, macro-F1, calibration, and, where frame-level annotations permit, frame-level ROC-AUC, event-level precision/recall, false alerts per hour and detection delay. Efficiency is measured as parameters, multiply-accumulates, CPU latency, memory and quantised size. An ablation compares spatial-only, temporal, alternative-temporal, full, no-verification and quantised variants.

We expect this work to clarify the accuracy-efficiency trade-off of lightweight temporal modelling for offline monitoring and to provide a reproducible, openly documented framework for researchers working with limited compute. Throughout, outputs are treated as predictions requiring human review, and the system performs no facial recognition or identity-based analysis.
