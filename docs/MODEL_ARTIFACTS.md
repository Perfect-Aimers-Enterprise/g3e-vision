# Model artifacts

Author: Godsave Ogbidor Kawurem. Copyright (c) 2026 Godsave Ogbidor Kawurem.

A trained model belongs to the researcher. An artifact is a single portable file with no link to a project folder, account, cloud service or hosting provider.

## Format (`g3e-vision-artifact`, format_version 1)

`torch.save` of a dict that contains only tensors and plain Python types (loaded with `weights_only=True`, so no pickled code runs):

```
format, format_version
provenance:   project, author, copyright, version, architecture, architecture_version,
              class_names, input_size, training_configuration, dataset_information,
              evaluation_metrics, created_at
model_config: class_names, temporal_mode, num_frames, input_size, hidden_dim, dropout, ...
preprocessing: input_size, mean, std, color_order (RGB), value_range
state_dict
```

This is enough to rebuild the network unambiguously: nothing is inferred from file names or code defaults.

## Provenance rules
- Written at training time with the real configuration, dataset info (including the split seed/ratios) and **validation** metrics. Test metrics are never embedded by the trainer.
- `attach_metrics(src, dst, key, metrics)` adds metrics to a **copy**; author, version, timestamps and training info are preserved.
- ONNX export copies the provenance unchanged into `metadata_props` (`g3e_provenance`, `g3e_model_config`, `g3e_preprocessing`) and adds `g3e_exported_from`.
- Inspect: `g3e-vision inspect --model <file>` or `load_model(path).provenance_summary()`.

## Loading
```python
from g3e_vision import load_model
m = load_model("models/best_model.pt", device="auto")      # .pt or .onnx
m = load_model(source="huggingface", model_id="user/name") # optional, experimental
```
Local loading never needs the network. Hugging Face is optional and downloads a file that is then loaded with the same safe loader.

## Checkpoint vs artifact
`checkpoints/last.pt` (optimizer, scheduler, epoch, history) is for **resuming training**; `best_model.pt` is for **using** the model.
