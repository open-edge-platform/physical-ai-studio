---
sidebar_position: 5
sidebar_label: RLDX-1
---

# RLDX-1

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/rldx1)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[rldx1]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-RLWRLD%2FRLDX--1--PT-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/RLWRLD/RLDX-1-PT)

RLDX-1 (`Rldx1`) is RLWRLD's flow-matching Vision-Language-Action model, built
on a Qwen3-VL-8B backbone and a Multi-Stream Action Transformer (MSAT) action
head.

## At a Glance

> **License note:** Upstream weights ship under the non-commercial RLWRLD Model
> License v1.0. The integration is research-only unless RLWRLD relicenses.

| Item               | Value                                                           |
| ------------------ | --------------------------------------------------------------- |
| Policy class       | `physicalai.policies.Rldx1` (`physicalai.policies.rldx1.Rldx1`) |
| Config / model     | `Rldx1Config` / `Rldx1Model`                                    |
| Default checkpoint | `RLWRLD/RLDX-1-PT`                                              |
| Extra              | `physicalai-train[rldx1]`                                       |
| Export backends    | Torch, ONNX, OpenVINO                                           |

The v1 scope is the pre-train (`PT`) to fine-tune (`FT`) path starting from
`RLWRLD/RLDX-1-PT`. The motion, memory, and physics add-on streams and the
RECAP RL trainer are deferred to phase 2.

## Architecture

![RLDX-1 architecture diagram](../assets/policies/rldx1-architecture.svg)

## Installation

```bash
uv add 'physicalai-train[rldx1]'
```

## Quick Start

```python
from physicalai.data.lerobot import LeRobotDataModule
from physicalai.policies.rldx1 import Rldx1
from physicalai.train import Trainer

policy = Rldx1(pretrained_name_or_path="RLWRLD/RLDX-1-PT")

datamodule = LeRobotDataModule(repo_id="<user dataset>", train_batch_size=4)
trainer = Trainer(max_steps=60000, precision="bf16-mixed")
trainer.fit(policy, datamodule)
```

For full fine-tuning of the top LLM layers with LoRA on the MSAT action model:

```python
policy = Rldx1(
    pretrained_name_or_path="RLWRLD/RLDX-1-PT",
    backbone_use_lora=False,
    action_model_use_lora=True,
)
```

The policy supports the same dual-path initialization as other Studio policies:
lazy construction for training (`setup()` builds the model from dataset
features), or eager loading via `Rldx1.load_from_checkpoint()` or explicit
`env_action_dim`.

## Configuration

Key `Rldx1Config` / constructor options:

| Group             | Option                                               | Default                                                 |
| ----------------- | ---------------------------------------------------- | ------------------------------------------------------- |
| Model source      | `pretrained_name_or_path`                            | `"RLWRLD/RLDX-1-PT"`                                    |
|                   | `revision`                                           | `None`                                                  |
| I/O / action head | `n_action_steps` (sets `action_horizon`)             | `16`                                                    |
|                   | `max_state_dim` / `max_action_dim`                   | `64` / `64`                                             |
|                   | `attn_implementation`                                | `"sdpa"` (or `"flash_attention_2"`)                     |
|                   | `hidden_size` / `input_embedding_dim`                | `1024` / `1536` (config)                                |
| Backbone tuning   | `tune_top_llm_layers`                                | `6` (constructor), `4` (config)                         |
|                   | `tune_llm` / `tune_visual`                           | `False` / `True`                                        |
|                   | `tune_projector` / `tune_diffusion_model`            | `True` / `True`                                         |
|                   | `tune_vlln` / `use_vlln`                             | `True` / `False`                                        |
|                   | `backbone_trainable_params_fp32`                     | `False`                                                 |
| Backbone LoRA     | `backbone_use_lora`                                  | `False`                                                 |
|                   | `backbone_lora_rank` / `backbone_lora_alpha`         | `64` / `64`                                             |
|                   | `backbone_lora_num_layers`                           | `-1` (all layers; `0` skips)                            |
| Action model LoRA | `action_model_use_lora`                              | `False`                                                 |
|                   | `action_model_lora_rank` / `action_model_lora_alpha` | `64` / `64`                                             |
| Flow matching     | `num_inference_timesteps`                            | `4`                                                     |
|                   | `noise_beta_alpha` / `noise_beta_beta`               | `1.5` / `1.0`                                           |
| Video window      | `use_video` / `video_length` / `video_stride`        | `True` / `4` / `2`                                      |
|                   | `num_views`                                          | `None` (inferred from stats)                            |
| Normalization     | `use_percentiles` / `clip_outliers`                  | `True` / `True`                                         |
| Optimizer         | `optim`                                              | `"adamw_torch"` (also `adamw_torch_fused`, `adafactor`) |
|                   | `learning_rate` / `weight_decay`                     | `1e-4` / `0.01`                                         |
|                   | `warmup_ratio` / `scheduler_decay_lr`                | `0.05` / `1e-5`                                         |
| Precision         | `use_bf16` / `gradient_checkpointing`                | `True` / `True`                                         |
|                   | `compile_model`                                      | `False`                                                 |
| Export            | `compress_to_fp16`                                   | `True`                                                  |

Additional `Rldx1Config` fields cover image geometry (`image_max_area=65536`,
`image_resize_m=32`, `image_min_area=None`, `formalize_language=True`),
multi-embodiment metadata (`max_num_embodiments=36`, `embodiment_tag`), and the
deferred phase-2 memory, motion, and physics configuration blocks. Backbone
LoRA (`backbone_use_lora`) injects PEFT adapters into the LLM and freezes the
backbone; `action_model_use_lora` injects adapters into the MSAT projections.

## Export

RLDX-1 supports Torch, ONNX, and OpenVINO export:

```python
policy.export("./exports", backend="openvino")
```

See [Export & Inference Guide](../how-to/export-inference.md).
