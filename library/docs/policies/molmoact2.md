---
sidebar_position: 4
sidebar_label: MolmoAct2
---

# MolmoAct2

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/molmoact2)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[molmoact2]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-allenai%2FMolmoAct2-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/allenai/MolmoAct2)
[![Paper](https://img.shields.io/badge/arXiv-2605.02881-b31b1b?logo=arxiv)](https://arxiv.org/abs/2605.02881)

MolmoAct2 is a Vision-Language-Action policy from the Allen Institute for AI.
It consumes camera images, robot state, and a task string, then predicts a chunk
of future actions.

- [Blog post](https://allenai.org/blog/molmoact2)
- [Paper](https://arxiv.org/abs/2605.02881)

## At a Glance

| Item               | Value                                                                       |
| ------------------ | --------------------------------------------------------------------------- |
| Policy class       | `physicalai.policies.MolmoAct2` (`physicalai.policies.molmoact2.MolmoAct2`) |
| Config / model     | `MolmoAct2Config` / `MolmoAct2Model`                                        |
| Default checkpoint | `allenai/MolmoAct2`                                                         |
| Extra              | `physicalai-train[molmoact2]`                                               |
| Export backends    | Torch, OpenVINO                                                             |

## Architecture

![MolmoAct2 architecture diagram](../assets/policies/molmoact2-architecture.svg)

## Installation

```bash
uv add 'physicalai-train[molmoact2]'
```

## Quick Start

```bash
physicalai fit --config configs/physicalai/molmoact2/libero.yaml
```

MolmoAct2 has two loading paths:

- `MolmoAct2(pretrained_name_or_path=..., norm_tag=...)` initializes from a
  released Hugging Face checkpoint. `norm_tag` selects an entry from
  `metadata_by_tag` in the snapshot's `norm_stats.json`, which resolves camera,
  state, action, normalization, action-horizon, setup, and control metadata.
- `MolmoAct2.load_from_checkpoint(...)` restores a policy previously trained and
  saved by Lightning. It rebuilds the architecture and processors and applies the
  trained state dict without downloading the original pretrained weights.
  Tokenizer files are not embedded in the Lightning checkpoint; the local path
  in `config.tokenizer_name_or_path` must remain available.

```python
import torch

from physicalai.policies import MolmoAct2

policy = MolmoAct2(
    pretrained_name_or_path="allenai/MolmoAct2-LIBERO",
    norm_tag="libero",
    n_action_steps=10,
    use_random_input_noise=True,
)
policy = policy.to(dtype=torch.bfloat16).eval()
```

## Configuration

| Group            | Option                                                  | Default                               |
| ---------------- | ------------------------------------------------------- | ------------------------------------- |
| I/O              | `input_features` / `output_features`                    | empty lists (`list[Feature]`)         |
|                  | `chunk_size` / `n_action_steps`                         | `30` / `30`                           |
|                  | `n_obs_steps`                                           | `1`                                   |
|                  | `setup_type` / `control_mode`                           | `""` / `""`                           |
|                  | `max_action_dim`                                        | `32`                                  |
| Normalization    | `normalization_mode`                                    | `"QUANTILES"`                         |
|                  | `normalize_gripper`                                     | `False`                               |
|                  | `preserve_pretrained_normalization_in_training`         | `False`                               |
| Flow matching    | `flow_matching_num_steps`                               | `10`                                  |
|                  | `num_flow_timesteps`                                    | `8`                                   |
|                  | `use_random_input_noise`                                | `True`                                |
| SO-101           | `adapt_to_so101` / `calibration`                        | `False` / `None`                      |
| PEFT             | `lora_enabled` / `lora_rank`                            | `False` / `64`                        |
|                  | `lora_alpha` / `lora_dropout`                           | `16` / `0.05`                         |
|                  | `lora_adapter_dtype` / `lora_use_dora`                  | `"float32"` / `False`                 |
| Tokenizer        | `tokenizer_name_or_path`                                | `allenai/MolmoAct2` (pinned revision) |
|                  | `tokenizer_max_length`                                  | `256`                                 |
| Optimizer        | `optimizer_lr` / `optimizer_vit_lr`                     | `5e-5` / `5e-5`                       |
|                  | `optimizer_connector_lr` / `optimizer_action_expert_lr` | `5e-5` / `5e-5`                       |
|                  | `optimizer_betas` / `optimizer_eps`                     | `(0.9, 0.95)` / `1e-6`                |
|                  | `optimizer_weight_decay` / `optimizer_grad_clip_norm`   | `0.0` / `1.0`                         |
| Scheduler        | `scheduler_warmup_steps`                                | `200`                                 |
|                  | `scheduler_decay_steps` / `scheduler_decay_lr`          | `None` / `1e-6`                       |
| Memory / compile | `gradient_checkpointing` / `compile_model`              | `True` / `False`                      |
|                  | `openvino_compress_to_fp16`                             | `False`                               |

MolmoAct2 defaults to quantile normalization for state and action features. If a
dataset has not been converted with quantile statistics, add them with:

```bash
python -m lerobot.scripts.augment_dataset_quantile_stats \
  --repo-id=your_dataset
```

## Fine-Tuning Notes

Recipes ship in `configs/physicalai/molmoact2/libero.yaml` and
`configs/physicalai/molmoact2/so101.yaml`.

- `lora_enabled=True` adds adapters to the VLM and action expert while freezing
  base weights. `lora_target_modules` overrides the default targets,
  `lora_adapter_dtype="auto"` inherits base layer precision, and
  `lora_use_dora=True` selects DoRA. Export merges adapters into a disposable
  model copy and leaves the live training model unchanged.
- `train_action_head_only=True` trains only the action head. It is mutually
  exclusive with `lora_enabled=True` and raises `ValueError` if combined.
- For full fine-tuning, leave both `lora_enabled` and `train_action_head_only`
  false.
- `preserve_pretrained_normalization_in_training=True` keeps the initialized
  policy's state and action normalization when `setup("fit")` adopts the
  dataset's feature contract.
- `n_action_steps` must be between `1` and `chunk_size`.

### SO-101

SO-101 datasets are expected in the current robot frame. With
`adapt_to_so101=True`, samples and state/action statistics are converted to the
released checkpoint's legacy frame; `adapt_to_so101=False` keeps the current
SO-101 frame. With `norm_tag="so100_so101_molmoact2"`, omitting `adapt_to_so101`
selects the legacy-frame mode automatically.

`calibration` accepts a dictionary or a path to the arm's calibration JSON and
sets the runtime-to-degrees joint scales. It is required with
`preserve_pretrained_normalization_in_training=True` (training raises
`ValueError` without it) and optional otherwise. Checkpoints trained with older
versions that transformed samples without transforming dataset statistics should
be retrained.

## Export

MolmoAct2 supports Torch and OpenVINO export:

```python
from physicalai.policies import MolmoAct2

policy = MolmoAct2.load_from_checkpoint(
    "checkpoints/molmoact2.ckpt",
    map_location="cpu",
    weights_only=True,
).eval()
policy.export("exports/molmoact2-openvino", backend="openvino")
```

OpenVINO export also exports the tokenizer and requires the tokenizer assets
referenced by the restored config.
