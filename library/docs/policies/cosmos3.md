---
sidebar_position: 7
sidebar_label: Cosmos3
---

# Cosmos3

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/cosmos3)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[cosmos3]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-nvidia%2FCosmos3--Edge-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/nvidia/Cosmos3-Edge)
[![Paper](https://img.shields.io/badge/arXiv-2606.02800-b31b1b?logo=arxiv)](https://arxiv.org/abs/2606.02800)

Cosmos3 is the first-party integration of the NVIDIA Cosmos3 World Action Model
policy ([NVIDIA et al. 2026](https://arxiv.org/abs/2606.02800)) for physical
robot control. It uses rectified flow matching over continuous action spaces
conditioned on visual observations and proprioceptive states, and supports
closed-loop action-chunk inference.

## At a Glance

| Item               | Value                                                                            |
| ------------------ | -------------------------------------------------------------------------------- |
| Policy class       | `physicalai.policies.Cosmos3` (`physicalai.policies.cosmos3.Cosmos3`)            |
| Config / model     | `Cosmos3Config` / `Cosmos3Model`                                                 |
| Default checkpoint | `nvidia/Cosmos3-Edge` (pinned revision by default)                               |
| Required option    | `embodiment` (`pusht`, `droid_lerobot`, or `aloha`)                              |
| Extra              | `physicalai-train[cosmos3]`                                                      |
| Export backends    | Out of scope for the multimodal diffusion backbone; use native PyTorch inference |

## Architecture

![Cosmos3 architecture diagram](../assets/policies/cosmos3-architecture.svg)

## Installation

```bash
uv add 'physicalai-train[cosmos3]'
```

## Quick Start

```python
from physicalai.data.lerobot import LeRobotDataModule
from physicalai.policies.cosmos3 import Cosmos3
from physicalai.train import Trainer

datamodule = LeRobotDataModule(repo_id="lerobot/pusht", train_batch_size=1)
policy = Cosmos3(
    embodiment="pusht",
    pretrained_model_name_or_path="nvidia/Cosmos3-Edge",
    mode="peft",
    lora_rank=32,
    dtype="bfloat16",
)
Trainer(max_epochs=10, accelerator="xpu").fit(model=policy, datamodule=datamodule)
```

Recipes are available under `library/configs/physicalai/cosmos3/`:

```bash
physicalai fit --config configs/physicalai/cosmos3/pusht/default.yaml
physicalai fit --config configs/physicalai/cosmos3/droid/default.yaml
```

## Configuration

| Group              | Option                                                | Default                                                        |
| ------------------ | ----------------------------------------------------- | -------------------------------------------------------------- |
| Model source       | `embodiment`                                          | Required: `pusht`, `droid_lerobot`, or `aloha`                 |
|                    | `pretrained_model_name_or_path`                       | `"nvidia/Cosmos3-Edge"`                                        |
|                    | `revision`                                            | Pinned commit SHA (`DEFAULT_COSMOS3_REVISION`)                 |
| Training mode      | `mode`                                                | `"peft"` (or `"full"`)                                         |
|                    | `lora_enabled`                                        | `True` (implied by `mode="peft"`)                              |
|                    | `paradigm`                                            | `"policy"` (also `fd`, `id`, `joint`)                          |
| LoRA / DoRA        | `lora_rank`                                           | `32`                                                           |
|                    | `lora_alpha`                                          | `None` (resolves to `lora_rank`)                               |
|                    | `lora_dropout` / `lora_use_dora`                      | `0.05` / `False`                                               |
|                    | `head_lr_mult`                                        | `2.0` for peft, `10.0` for full (config default `2.0`)         |
| Loss / horizon     | `action_weight`                                       | `10.0`                                                         |
|                    | `chunk_size` / `n_action_steps`                       | `32` / defaults to `chunk_size`                                |
| Video conditioning | `resolution_tier`                                     | `256` (must be `256`, `480`, or `720`)                         |
|                    | `fps`                                                 | `10`                                                           |
|                    | `guidance_scale` / `flow_shift`                       | `3.0` / `8.0`                                                  |
|                    | `num_inference_steps`                                 | `4`                                                            |
|                    | `gradient_checkpointing`                              | `True`                                                         |
| Prompting          | `prompt_format`                                       | `"task_description"` (also `augmented_text`, `augmented_json`) |
| Embodiment         | `action_space` / `view_point`                         | `None` (resolved from embodiment)                              |
|                    | `normalizer_stats_path`                               | `None`                                                         |
| Precision          | `dtype`                                               | `"bfloat16"` (also `float32`, `float16`)                       |
| Optimizer          | `optimizer_lr`                                        | `1e-4`                                                         |
|                    | `optimizer_betas` / `optimizer_eps`                   | `(0.9, 0.999)` / `1e-8`                                        |
|                    | `optimizer_weight_decay` / `optimizer_grad_clip_norm` | `0.01` / `1.0`                                                 |

`mode="full"` fine-tunes the generation tower and vision projections; `"peft"`
trains LoRA/DoRA on attention projections and a domain action head. The config
also accepts deprecated aliases `rank`, `alpha_scale`, `dora`,
`grad_checkpoint`, and `pretrained_name_or_path`. `n_action_steps` cannot exceed
`chunk_size`.

The `paradigm` selects the denoising objective over a shared video world model:
`policy` (state + frame to actions + video), `fd` (frame + actions to video),
`id` (video to actions), and `joint` (random mix). Use `policy` for control.

For architecture, embodiment action spaces, prompt conditioning, and extension
notes, see [NVIDIA Cosmos3 Policy](../explanation/policy/cosmos3.md).

## Export

Export via ONNX, OpenVINO, or ExecuTorch is currently out of scope for the
multimodal diffusion backbone. Deployment and benchmarking use native PyTorch
inference with `Cosmos3` and `InferenceModel`.
