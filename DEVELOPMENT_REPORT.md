# G3E Vision - Development Report

**Author:** Godsave Ogbidor Kawurem (Independent Researcher, Nigeria) · Copyright (c) 2026 Godsave Ogbidor Kawurem
**Version:** 0.1.0 (alpha) · **Report date:** 2026-12-19
**Development environment:** 2 vCPU Linux container, Python 3.13, PyTorch 2.16 (CPU used; no GPU, no webcam, no internet except an allow-listed proxy).

> This report separates what was **built**, what was **tested**, what was **measured**, and what is **not done**. No number below comes from a real-world dataset, because none was available or used.

## 1. What was implemented

| Area | Status |
|---|---|
| Package (`src/g3e_vision`, ~3,300 lines), CLI (`dataset prepare`, `train`, `evaluate`, `export`, `inspect`, `benchmark`, `detect`), configs, scripts | Implemented |
| Dataset adapters: folder, CSV, YOLO-image (D-Fire style); validation; report; leakage-free stratified seeded 70/15/15 split by group with a saved manifest | Implemented, unit-tested |
| Models: MobileNetV3-Small + `mean` / `gru` / `tconv` / `tsm` temporal modes | Implemented, unit-tested |
| Training: CPU/CUDA with automatic CPU fallback, AMP code path, AdamW/Adam/SGD, cosine/step, CE/focal, class weights from the train split, early stopping, atomic resumable checkpoints, best-model selection on validation, TensorBoard (optional) | Implemented; CPU path tested, CUDA/AMP path **not run** |
| Portable artifact (weights + config + preprocessing + provenance), `load_model`, `inspect`, ONNX export with verification, ONNX Runtime loading | Implemented, tested |
| Evaluation: all requested classification metrics, ECE, plots (confusion raw/normalised, curves, per-class, distribution, confidence, reliability, threshold), `report.md`, results folder structure | Implemented, tested |
| Video-anomaly metrics (frame ROC-AUC/AP, event precision/recall, false alerts/hour, detection delay) | Functions implemented and tested on hand-computed cases; **no dataset adapter supplies frame labels yet** |
| Efficiency benchmark (params, size, MACs, latency, RSS, GPU memory if present, dynamic int8) | Implemented; CPU measured |
| Inference: video file, webcam, network stream; overlay; annotated video; JSONL log; strides, persistence, thresholds; error handling | File path tested end to end; webcam tested **only** for the unavailable-camera error; RTSP **untested** |
| Alerts: thresholds, categories, cooldown, evidence stills, console/file/webhook/e-mail notifiers | Console/file/log tested; webhook and e-mail **untested** |
| Colab notebook, GitHub Actions CI, wheel/sdist, README, STUDY_GUIDE, docs, paper sources + anonymiser, bibliography, CITATION.cff, AUTHOR.md, LICENSE | Written; see §3 for what was verified |

## 2. Research done before building (Stage 1)

- **Indaba 2027 call** (https://deeplearningindaba.com/2027/call-for-papers/, page copy retrieved 2026-12-17): full papers, 7 pages excluding references/appendix, **IJCAI** template, **double-blind**, English, original/unpublished; **abstract due 20 Dec 2026** (reviewer planning only, not reviewed), **full paper 28 Dec 2026**, notification 25 Feb 2027, camera-ready 15 Apr 2027, 11:59 PM AoE, strictly enforced; submission only via Chairingtool; at least one author must be an African researcher based in Africa; each submission must nominate a reciprocal reviewer; ethics and limitations must be discussed; AI tools allowed as aids but cannot be authors and fabricated/hallucinated citations risk desk rejection. **Re-check the page yourself; I read a stored copy.**
- **Datasets** (from their project pages; none stated a licence): UCF-Crime (1,900 videos, ~128 h, 13 classes, video-level train labels, temporal annotations for test), XD-Violence (4,754 videos, ~217 h, weak multi-label; one mirror link marked disabled), D-Fire (>21,000 images, YOLO boxes, no temporal labels; two papers to cite). ShanghaiTech: the paper was located (Luo et al., ICCV 2017) but the dataset page was **not** inspected, so its terms are unverified. See `docs/DATASETS.md`.
- **Related lightweight VAD work:** AnomLite (Zvereva, Kaprielova, Grabovoy; *Results in Engineering* 25:104162, 2025: MobileNetV2 early layers + LSTM, ~11 M parameters, reported high AUC) and Light-WVAD (Wang, Zhou, Guan; arXiv:2310.05330; venue/year not stated on the abstract page). Both are prior work close to this project; novelty cannot rest on the MobileNet+temporal idea.
- **References:** `paper/references.bib` has 12 entries. Venue/title for most were confirmed via search result pages; I could **not open** the arXiv pages for MobileNetV3, EfficientNet, quantisation and GRU (fetch blocked) and relied on search-result titles/venues. Both D-Fire entries are missing volume/pages/DOI (marked TODO). The ShanghaiTech author given names, MobileNetV2 and quantisation author lists should be re-checked. **You must verify every entry before submission.**

## 3. What was tested and the results

**Automated:** 57 pytest tests pass (`pytest -p no:warnings`); `ruff` and `mypy` (45 source files) clean; `cffconvert --validate` passes; `python -m build` produces wheel and sdist with no warnings; `twine check` passes; the wheel installs into a fresh venv and `g3e-vision --version` runs. Tests cover: splitting (no leakage, stratification, 70/15/15 counts, reproducibility, leakage detection), validation of corrupt files, all four model variants' forward pass, TSM shift semantics, artifact reconstruction in a **fresh process from a different directory**, provenance preservation, resume continuing from the saved epoch, CUDA-to-CPU fallback, inference not importing training code, detector output validity, annotated video and log, alert cooldown/filtering, notifier failure isolation, bad-source errors, metrics vs hand-computed values, ONNX parity with PyTorch (tol 1e-3), plain `onnxruntime` use without g3e-vision, dynamic quantisation runs, evaluate output files, CLI commands.

**Not tested:** real Colab runtime (the notebook's code cells were executed locally through IPython with the clone/Drive cells skipped; see revision 2 below), GitHub Actions (never pushed; CI targets Python 3.10-3.12 but development ran 3.13), CUDA/AMP, any webcam, RTSP, Hugging Face loading, e-mail/webhook, Windows/macOS.

### Actual experimental results

**(a) Efficiency, measured** with `python scripts/efficiency_table.py` (random weights; 112x112, 8 frames, 30 runs, 2-vCPU CPU, 2 torch threads). `results/efficiency_001/efficiency.json`.

| Variant | Parameters | MACs/clip | CPU mean latency | p95 | File | dynamic-int8 file / latency |
|---|---|---|---|---|---|---|
| mean (spatial-only) | 928,162 | 122.8 M | 11.9 ms | 15.8 ms | 3.83 MB | 3.84 MB / 10.0 ms |
| GRU | 1,198,370 | 124.9 M | 11.9 ms | 15.6 ms | 4.91 MB | 4.12 MB / 9.6 ms |
| temporal conv | 1,003,426 | 123.4 M | 11.0 ms | 12.2 ms | 4.13 MB | 4.15 MB / 11.0 ms |
| TSM | 928,162 | 122.8 M | 10.9 ms | 11.6 ms | 3.83 MB | 3.85 MB / 11.3 ms |

Interpretation: TSM adds **zero** parameters and MACs; latency differences between variants are within run-to-run noise on this machine and **no speed ranking is claimed**. Dynamic int8 reduced only the GRU file (4.91 -> 4.12 MB) and gave no consistent speed-up; accuracy after quantisation was **not** evaluated. GPU, RAM-per-process beyond peak RSS, and edge-device numbers were not measured.

**(b) Synthetic-data runs (code verification only, NOT research results).** Synthetic videos (slow square / jerky flashes / growing blob) are trivially separable.
- Run 1 (30 videos, 6 epochs, GRU): validation macro-F1 stayed at chance (0.167) while training loss fell to ~0.01. Diagnosis: train-mode BatchNorm gave 100% accuracy but eval mode produced nearly identical logits for all samples, so BatchNorm running statistics were the problem. I changed the backbone's BatchNorm momentum from 0.01 to 0.1; **this alone did not fix the run**.
- Run 2 (72 videos, 12 epochs, GRU): validation was at chance for epochs 0-9 and reached macro-F1 1.0 at epoch 10; test split accuracy/macro-F1 1.0 (12 clips).
- Notebook run (same 72 videos, 12 epochs each, one seed): `mean` test accuracy 0.917 / macro-F1 0.915; `tsm` 1.0 / 1.0 on 12 test clips. **This is one seed on 12 clips of toy data; it says nothing about TSM versus mean on real video.**
- Inference check on a synthetic video through the CLI: 16 frames, 9 inferences, 1 alert (cooldown logic), evidence image and annotated video written; the quoted ~120-145 FPS is on 64x64 toy frames, not representative.

### Revision 2 - Colab real-dataset workflow correction

**Problem reported:** the old notebook only generated synthetic data (4a), 4b was Markdown, and section 5 hard-coded "synthetic-demo".

**Notebook changes:** `DATA_MODE` (synthetic|real) and `TRACK` (video|image) settings; 4a runs only in synthetic mode; 4b is an executable UCF-Crime video config (class mapping, metadata, a disabled custom-data example); new 4b-images (D-Fire, YOLO, image track); 4c validates the config (Drive, folders on disk, track vs adapters, licence/metadata); section 5 asserts a config exists, saves `dataset_config_used.yaml`, and asserts the prepared sources/modality match the selection (no path under the synthetic dir in real mode); section 6 trains from the saved manifest; the image track trains only `mean`; outputs go to `results/<mode>_<track>/`. Licence fields are placeholders that block preparation until filled.

**Library changes:** adapters (metadata, class_map, flat_label, unmapped policy, clear errors), `prepare` (no implicit dataset, metadata enforcement, modality guard, class/group minimums), report and manifest provenance, trainer provenance from the manifest, image-modality guard, evaluation report provenance and dataset-mismatch warning.

**Bugs found in review and fixed:** (1) training from an existing manifest saved **no** dataset information in the artifact; (2) `load_model` on a `.pt` tried to download ImageNet weights (broke offline use); (3) the `display` extra conflicted with `opencv-python-headless`; (4) `torch.onnx.export(dynamo=...)` failed on older supported torch; (5) a silent default of `./dataset` when no adapter was configured.

**Documentation corrections:** the Python API raises `SourceError` (the CLI prints an error and exits 1); the overlay shows media time, not wall-clock; start/stop/`set_model` are API-level, not a GUI; `evaluate` requires `--manifest`; live display needs opencv-python instead of the headless build; the earlier "41 tests" is now 57.

**Verification:** 57 pytest tests (16 new, `tests/test_real_workflow.py`), ruff and mypy clean. The notebook's code cells were executed locally for: synthetic end to end; real/video on a **generated mock UCF-style tree** (unedited placeholder licence correctly rejected; filled-in run prepared, trained, evaluated, exported, reloaded, ran inference, provenance printed); real/image on a **mock D-Fire-style tree**; a nonexistent path (clear error). The mock trees are random-noise files that test structure only.

**Not verified:** training on any real dataset; the real folder names/layout of UCF-Crime and D-Fire (taken from memory and flagged in the notebook); any dataset licence; real Colab runtime.

## 4. What worked / what failed

Worked: the full train -> evaluate -> artifact -> ONNX -> fresh-process load -> detect loop; leakage verification; atomic resume; provenance preserved through ONNX export; clean errors for missing/corrupt files and absent camera.

Failed or needed fixing: (1) pytorch.org was blocked in the sandbox, so PyTorch came from PyPI (CUDA-build wheel, CPU used); (2) the evaluation collapse in §3b run 1 (root cause not fully isolated); (3) an early alert-cooldown condition contained a redundant clause and was simplified; (4) `inference` imported training code via the checkpoint module, found while reviewing, fixed by moving the artifact format to `artifact.py` and adding a test; (5) several mypy/ruff findings; (6) an overstated BatchNorm claim in my first draft of the docs was corrected.

## 5. Remaining limitations (honest list)

No real-dataset results; no claim about any of the four categories is supported yet. Clip-level model: weakly labelled videos are sampled uniformly (no MIL / weakly supervised loss). No adapter for UCF-Crime/ShanghaiTech temporal annotations, so frame-level and event-level metrics are unusable on real data until one is written. **Intrusion detection is not implemented** (design in `docs/ARCHITECTURE.md`). EfficientNet-Lite not implemented/compared. Static int8 quantisation, GPU/edge benchmarks, calibration-based threshold selection tooling not implemented. Quantisation API used is deprecated upstream. ONNX export is fixed to batch 1. The 70/15/15 splitter does not reproduce official dataset splits. Image datasets become static clips (spatial path only). Seeding gives repeatability on the same hardware, not bit-identical results across hardware. `pyproject` URL fields are placeholders and must be replaced before a release.

## 6. Features not yet implemented
Region-of-interest intrusion component; weakly-supervised training; temporal-annotation adapters; EfficientNet-Lite variant; static int8 / ONNX Runtime quantisation; SMS provider; Colab webcam capture; multi-camera management; model zoo/hosting tooling; docs site.

## 7. Authorship audit (`python scripts/audit_attribution.py`; 17/17 checks pass)

1. Author name consistent, no misspelt variants - pass. 2. `pyproject.toml` author correct; project URLs are `REPLACE_WITH_*` placeholders - pass. 3. `CITATION.cff` valid (schema 1.2.0); no invented DOI/date/URL - pass. 4. README attribution + copyright - pass. 5. `AUTHOR.md` exists - pass. 6. Paper master files carry the author - pass. 7. Artifacts store provenance (code + tests) - pass. 8. No invented GitHub URLs (only placeholders or third-party) - pass. 9. No invented e-mail/ORCID/institution - pass (test fixtures excluded from the e-mail scan; one fake credential in a redaction test is deliberate). 10. No AI listed as author - pass. 11. Anonymised paper copies contain no identity strings - pass. 12. Copyright notices consistent (MIT, "Copyright (c) 2026 Godsave Ogbidor Kawurem") - pass. 13. Every source module has the author header (after fixing four small utils modules the first audit run flagged) - pass. 14. Third-party work credited, not claimed (TSM/MobileNetV3 noted; LICENSE disclaims datasets/libraries/weights) - pass. Items needing **your** judgement: the double-blind check covers only the files in `paper/`; the final IJCAI PDF, any supplementary code link, and Git history/metadata must be checked by you. Also review whether MIT is the licence you want.

## 8. Reproduce

```bash
git clone <YOUR_REPO_URL> g3e-vision && cd g3e-vision
pip install -e ".[dev]"        # install CPU PyTorch first if you do not want the CUDA wheels
pytest -p no:warnings && ruff check src tests scripts && mypy src
python scripts/efficiency_table.py --out results/efficiency_001 --size 112 --frames 8 --runs 30

# synthetic end-to-end (code check only)
python - <<'PY'
from g3e_vision.data.synthetic import make_synthetic_dataset
make_synthetic_dataset("synth", videos_per_class=24, n_frames=16, size=64)
PY
# set adapters.root=synth, model.input_size=[64,64], epochs=12 in a copy of configs/train.yaml
g3e-vision train --config my_train.yaml
g3e-vision evaluate --model results/<exp>/best_model.pt --manifest results/<exp>/split_manifest.json \
   --history results/<exp>/history.json --out results/<exp>/eval
g3e-vision export --model results/<exp>/best_model.pt --format onnx --out models/m.onnx
g3e-vision detect --model results/<exp>/best_model.pt --source synth/violence/violence_000.avi \
   --config configs/inference.yaml --save-video out/a.mp4 --event-log out/e.jsonl
python scripts/audit_attribution.py && python scripts/make_anonymous.py
python -m build && twine check dist/*
```
Synthetic runs are seed-controlled, but the exact numbers in §3b depend on hardware and library versions.

## 9. Time-critical next steps for you
1. **Indaba abstract deadline is 20 Dec 2026 (11:59 PM AoE)**; the full paper is 28 Dec. A real-data result in 9 days is unlikely unless you already have a dataset downloaded. `paper/abstract.md` is a proposed-method abstract with no results; check the call page for the current abstract form fields and the nominated reciprocal reviewer.
2. Create the GitHub repo, set the URL placeholders, push (instructions in README), run CI.
3. Obtain a correctly licensed dataset (start with a video-level violence/normal set and D-Fire for fire/smoke), run baseline vs `tsm` vs `gru` with several seeds, then fill §8 of `paper/methodology.md` only from real `metrics.json` files.
4. Verify every bibliography entry; convert to the IJCAI template; produce the anonymous PDF.
