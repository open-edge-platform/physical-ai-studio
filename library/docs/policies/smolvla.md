---
sidebar_position: 2
sidebar_label: SmolVLA
---

# SmolVLA

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/smolvla)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[smolvla]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-lerobot%2Fsmolvla__base-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/lerobot/smolvla_base)

SmolVLA is a lightweight flow-matching Vision-Language-Action policy wrapped as
a Lightning module. It supports fine-tuning from the released checkpoint
(`lerobot/smolvla_base`) or training from random initialization when
`pretrained_name_or_path=None`.

## At a Glance

| Item                  | Value                                                                 |
| --------------------- | --------------------------------------------------------------------- |
| Policy class          | `physicalai.policies.SmolVLA` (`physicalai.policies.smolvla.SmolVLA`) |
| Config / model        | `SmolVLAConfig` / `SmolVLAModel`                                      |
| Default checkpoint    | `lerobot/smolvla_base`                                                |
| VLM backbone          | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`                          |
| Extra                 | `physicalai-train[smolvla]`                                           |
| Export backends       | Torch, OpenVINO, ExecuTorch                                           |

## Architecture

![SmolVLA architecture diagram](../assets/policies/smolvla-architecture.svg)

## Installation

Install with the `smolvla` extra:

```bash
uv add 'physicalai-train[smolvla]'
```

## Quick Start

The PushT recipe fine-tunes `lerobot/smolvla_base`:

```bash
physicalai fit --config configs/physicalai/smolvla/pusht/default.yaml
```

```python
from physicalai.data import LeRobotDataModule
from physicalai.policies import SmolVLA
from physicalai.train import Trainer

datamodule = LeRobotDataModule(repo_id="lerobot/pusht", data_format="physicalai")
policy = SmolVLA(pretrained_name_or_path="lerobot/smolvla_base")
Trainer(max_epochs=50).fit(policy, datamodule=datamodule)
```

SmolVLA uses dual-path initialization: a lazy path where the model is built in
`setup()` during `trainer.fit()`, or an eager path via
`SmolVLA.load_from_checkpoint()`.

## Configuration

| Group              | Option                          | Default                                         |
| ------------------ | ------------------------------- | ----------------------------------------------- |
| I/O                | `dtype`                         | `"bfloat16"`                                    |
|                    | `n_obs_steps`                   | `1`                                             |
|                    | `chunk_size` / `n_action_steps` | `50` / `50`                                     |
|                    | `max_state_dim` / `max_action_dim` | `32` / `32`                                  |
| Images             | `resize_imgs_with_padding`      | `(512, 512)`                                    |
|                    | `image_key_reorder_map`         | `{}`                                            |
|                    | `num_cameras`                   | `0`                                             |
|                    | `adapt_to_pi_aloha`             | `False`                                         |
| Language / VLM     | `tokenizer_max_length`          | `48`                                            |
|                    | `vlm_model_name`                | `"HuggingFaceTB/SmolVLM2-500M-Video-Instruct"`  |
|                    | `load_vlm_weights`              | `False`                                         |
|                    | `add_image_special_tokens`      | `False`                                         |
|                    | `pad_language_to`               | `"max_length"`                                  |
| Architecture       | `attention_mode`                | `"cross_attn"`                                  |
|                    | `prefix_length`                 | `-1`                                            |
|                    | `num_expert_layers`             | `-1`                                            |
|                    | `num_vlm_layers`                | `16`                                            |
|                    | `self_attn_every_n_layers`      | `2`                                             |
|                    | `expert_width_multiplier`       | `0.75`                                          |
|                    | `min_period` / `max_period`     | `4e-3` / `4.0`                                  |
| Decoding           | `num_steps`                     | `10`                                            |
|                    | `use_cache`                     | `True`                                          |
|                    | `use_random_input_noise`        | `True`                                          |
| Fine-tuning        | `freeze_vision_encoder`         | `True`                                          |
|                    | `train_expert_only`             | `True`                                          |
|                    | `train_state_proj`              | `True`                                          |
|                    | `compile_model`                 | `False`                                         |
| Optimizer          | `optimizer_lr`                  | `1e-4`                                          |
|                    | `optimizer_betas`               | `(0.9, 0.95)`                                   |
|                    | `optimizer_eps`                 | `1e-8`                                          |
|                    | `optimizer_weight_decay`        | `1e-10`                                         |
|                    | `optimizer_grad_clip_norm`      | `10`                                            |
| Scheduler          | `scheduler_warmup_steps`        | `1000`                                          |
|                    | `scheduler_decay_steps`         | `None` (follows trainer step budget)            |
|                    | `scheduler_decay_lr`            | `2.5e-6`                                        |

`n_action_steps` must not exceed `chunk_size`.

### SnapFlow and Real-Time Chunking

SmolVLA includes the `SnapFlowPolicyMixin` and `RTCPolicyMixin`. SnapFlow
configuration is inherited from `SnapFlowConfigMixin`
(`snapflow_enabled`, `snapflow_alpha`, `snapflow_lambda`,
`snapflow_num_inference_steps`), and RTC is toggled through the policy's
`rtc_enabled` property. See [SnapFlow Distillation](../how-to/snapflow-distillation.md).

## Export

SmolVLA supports Torch, OpenVINO, and ExecuTorch:

```python
policy.export("./exports", backend="openvino")
```

See [Export & Inference Guide](../how-to/export-inference.md).
