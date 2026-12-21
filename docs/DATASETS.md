# Datasets

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.

G3E Vision **never downloads or redistributes datasets**. Obtain each dataset yourself, read its terms, and point an adapter at the local copy. The information below comes from the dataset pages as retrieved while building the project; **none of these pages stated a licence**, so confirm usage terms with the dataset authors before any publication or redistribution.

| Dataset | Content | Labels | Notes |
|---|---|---|---|
| **UCF-Crime** | 1,900 untrimmed surveillance videos (~128 h), 13 anomaly classes + normal | Video-level for training; a separate temporal-annotation file for test videos | Hosted via UNC Charlotte VisionLab / Dropbox; provides `Anomaly_Train.txt`/`Anomaly_Test.txt` splits. Weakly supervised. |
| **XD-Violence** | 4,754 untrimmed videos (~217 h) with audio; Abuse, Car accident, Explosion, Fighting, Riot, Shooting + normal | Weak, multi-label, video-level; test annotations provided | Mirrors include Baidu/Aliyun/OneDrive; at retrieval the Baidu training-video link was marked disabled. |
| **ShanghaiTech Campus** | Campus surveillance anomaly dataset (Luo et al., ICCV 2017) | Frame-level ground truth for test | Obtain from the authors' release; verify terms. |
| **D-Fire** | >21,000 **images**; fire and smoke; YOLO boxes | Bounding boxes (image-level data) | **No temporal annotation.** Use `yolo_images` adapter -> image-level label (derived, coarser than the boxes). Never use it for video anomaly metrics. Cite both Venâncio et al. papers (see `references.bib`). |
| Intrusion | none of the above is an intrusion dataset | - | Needs its own data or the planned region-based component. |

## Using them with G3E Vision

- **Official UCF-Crime splits vs G3E 70/15/15:** the default splitter creates its own group-level split. If you want to compare with published numbers you must use the dataset's official split instead; do not mix the two when reporting.
- **Weak labels:** the current trainer learns from video-level labels by sampling clips uniformly (a clip of an anomaly video may contain mostly normal frames). This is a known limitation, not a weakly-supervised method.
- **Frame-level metrics** (`evaluation/metrics.py`: frame ROC-AUC/AP, event precision/recall, false alerts per hour, detection delay) require per-frame labels and per-frame scores. An adapter that loads UCF-Crime/ShanghaiTech temporal annotations is **not yet implemented**.
- **Image datasets** become static clips (a frame repeated T times), which evaluates the spatial path only.

## Colab / config workflow (revised)

`DATA_MODE="synthetic"` is an independent smoke test. `DATA_MODE="real"` prepares only the datasets you configure; metadata (`name`, `source_url`, `license`, `citation`) is mandatory and placeholders are rejected. This repository does not supply download links or licences: the `source_url` in the notebook points at the project page, and the licence field is left for you to fill after reading the dataset terms.

### UCF-Crime mapping used in the notebook

| Folder (as I recall the layout, **verify**) | Class |
|---|---|
| `Abuse`, `Assault`, `Fighting`, `Shooting` | `violence` |
| `Arrest`, `Arson`, `Burglary`, `Explosion`, `RoadAccidents`, `Robbery`, `Shoplifting`, `Stealing`, `Vandalism` | `abnormal_activity` |
| Normal-video folders (e.g. `Training-Normal-Videos-Part-*`, `Testing_Normal_Videos_Anomaly`) | `normal` |

Rationale: UCF-Crime has no `violence` class of its own; the four interpersonal-violence / weapon categories are merged, the rest are generic anomalies. This is a *research choice you should justify in a paper*, not a property of the dataset. Unmapped folders raise an error (`unmapped: error`) instead of being silently kept. `fire_smoke` is **not** taken from UCF-Crime (Arson is mapped to `abnormal_activity`); `intrusion` has no source here.

Limits: labels are video-level (weak); the notebook's group-level 70/15/15 split ignores the official train/test split, so results are not comparable to published UCF-Crime numbers; temporal annotations are not loaded.

### Image track (D-Fire)

D-Fire is image data with boxes. It runs on `TRACK="image"` with the `yolo_images` adapter (image has any box -> `fire_smoke`, else `normal`; `missing_label: skip` drops images without a label file). The folder layout in the notebook is an assumption to verify. Image runs are never mixed with video runs, are never given temporal labels, and train only the `mean` model unless `training.allow_temporal_on_images` is set (not recommended: it feeds a repeated frame to a temporal module).

### Errors you should expect
missing path (mentions Drive), root is not a folder, no sub-folders (set `flat_label`), `class_map` keys not matching any folder (lists the folders found), empty folders ("No usable files"), missing labels dir, placeholder/missing metadata, fewer than 2 classes or 3 groups per class, duplicate `source` names, mixed video/image.

## Custom layout
```
dataset/<class>/<video-or-image>   # folder adapter
```
or a CSV `path,label[,group]` (CSV adapter). Always set `group` (or `group_regex`) when several files come from one original recording.

## Report fields
`dataset_report.json/md`: totals (videos, images, frames), per-class and per-split counts, imbalance ratio, unreadable files, and the per-adapter `info` you provide (name, source URL, licence, citation), class mapping and warnings; the same metadata is stored in the manifest and the model artifact.
