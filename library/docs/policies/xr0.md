---
sidebar_position: 6
sidebar_label: XR0
---

# XR0

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/xr0)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[xr0]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-XiaomiRobotics%2FXiaomi--Robotics--0--Pretrain-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-0-Pretrain)

XR0 is Xiaomi's flow-matching Vision-Language-Action model, combining a
Qwen3-VL-4B backbone with a DiT action expert.

## At a Glance

| Item               | Value                                                     |
| ------------------ | --------------------------------------------------------- |
| Policy class       | `physicalai.policies.XR0` (`physicalai.policies.xr0.XR0`) |
| Config / model     | `XR0Config` / `XR0Model`                                  |
| Default checkpoint | `XiaomiRobotics/Xiaomi-Robotics-0-Pretrain`               |
| VLM backbone       | `Qwen/Qwen3-VL-4B-Instruct`                               |
| Extra              | `physicalai-train[xr0]`                                   |
| Export backends    | Torch, OpenVINO                                           |

## Architecture

![XR0 architecture diagram](../assets/policies/xr0-architecture.svg)

## Installation

```bash
uv add 'physicalai-train[xr0]'
```

## Quick Start

```bash
physicalai fit --config configs/physicalai/xr0/so101/default.yaml \
    --data.init_args.root=/path/to/dataset
```

```python
from physicalai.policies import XR0

policy = XR0(pretrained_name_or_path="XiaomiRobotics/Xiaomi-Robotics-0-Pretrain")
```

The policy supports lazy construction for training and eager restoration via
`XR0.load_from_checkpoint()`.

## Configuration

| Group             | Option                                     | Default                                                                   |
| ----------------- | ------------------------------------------ | ------------------------------------------------------------------------- |
| Backbone          | `vlm_model_id`                             | `"Qwen/Qwen3-VL-4B-Instruct"`                                             |
|                   | `vlm_attn_implementation`                  | `"sdpa"` (also `eager`, `flash_attention_2`)                              |
|                   | `dtype`                                    | `"float32"` (also `bfloat16`, `float16`)                                  |
| I/O / chunk       | `chunk_size` / `n_action_steps`            | `30` / `30`                                                               |
|                   | `n_obs_steps`                              | `1` (kept for config parity; always uses current observation)             |
|                   | `max_state_dim` / `max_action_dim`         | `32` / `32`                                                               |
|                   | `state_len`                                | `1`                                                                       |
| DiT action expert | `dit_num_layers` / `dit_hidden_size`       | `16` / `1024`                                                             |
|                   | `dit_head_dim` / `dit_kv_heads`            | `128` / `8`                                                               |
| Flow matching     | `num_inference_steps`                      | `5`                                                                       |
|                   | `flow_sampling`                            | `"beta"` (also `logit_normal`, `uniform`)                                 |
|                   | `local_window` / `training_repeat`         | `4` / `4`                                                                 |
|                   | `enable_freq` / `prefix_mask_prob`         | `True` / `0.5`                                                            |
|                   | `async_train`                              | `False`                                                                   |
| Images / tokens   | `image_resolution`                         | `(256, 256)`                                                              |
|                   | `tokenizer_max_length`                     | `256`                                                                     |
|                   | `image_key_view_map`                       | `{}` (maps dataset keys to `ego`, `base`, `wrist_left`, or `wrist_right`) |
| Training          | `gradient_checkpointing` / `compile_model` | `True` / `False`                                                          |
|                   | `compile_mode`                             | `"default"`                                                               |
|                   | `freeze_vision_encoder`                    | `False`                                                                   |
|                   | `freeze_input_embeddings`                  | `True`                                                                    |
|                   | `normalize_state`                          | `False`                                                                   |
| Actions           | `action_mode`                              | `"absolute"` (or `"delta"`)                                               |
|                   | `normalization_mode`                       | `"QUANTILES"` (or `"MEAN_STD"`)                                           |
| Optimizer         | `optimizer_type`                           | `"adamw8bit"` (also `adamw4bit`, `adamw`)                                 |
|                   | `optimizer_lr`                             | `1e-4`                                                                    |
|                   | `optimizer_betas` / `optimizer_eps`        | `(0.9, 0.95)` / `1e-8`                                                    |
|                   | `optimizer_weight_decay`                   | `0.1`                                                                     |
|                   | `optimizer_grad_clip_norm`                 | `1.0`                                                                     |
| Scheduler         | `scheduler_warmup_steps`                   | `2000`                                                                    |
|                   | `scheduler_decay_steps`                    | `30000` in the `XR0` constructor (config default `None`)                  |
|                   | `scheduler_decay_lr`                       | `5e-7`                                                                    |
| Features          | `input_features` / `output_features`       | `None` (traced from the dataset during `setup()`)                         |

The `XR0` constructor also accepts preprocessing and action-stat controls
outside `XR0Config`: `augment_images=False` (training crop and color jitter),
`action_mean` / `action_std` (per-timestep action delta stats for
`action_mode="delta"`), and `action_stats_max_batches=None` (cap on training
batches scanned for stats).

The low-bit `adamw8bit` and `adamw4bit` optimizers use `torchao`; when it is not
installed, training logs a warning and falls back to `torch.optim.AdamW`.
`action_mode="delta"` requires per-timestep delta stats supplied via
`action_mean` and `action_std`.

## Export

XR0 supports Torch and OpenVINO export. The policy's export mixin bakes the fixed
vision geometry and OpenVINO-friendly RMSNorm into the model for a
self-contained graph.

```python
policy.export("./exports", backend="openvino")
```

See [Export & Inference Guide](../how-to/export-inference.md).
