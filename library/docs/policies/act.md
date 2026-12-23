---
sidebar_position: 1
sidebar_label: ACT
---

# ACT

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/act)
[![Install](https://img.shields.io/badge/Extra-base-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2304.13705-b31b1b?logo=arxiv)](https://arxiv.org/abs/2304.13705)

Action Chunking with Transformers (ACT) predicts a chunk of future actions from
observations using a transformer-based policy. See
[Zhao et al. 2023](https://arxiv.org/abs/2304.13705).

## At a Glance

| Item                  | Value                                                           |
| --------------------- | --------------------------------------------------------------- |
| Policy class          | `physicalai.policies.ACT` (`physicalai.policies.act.ACT`)       |
| Config / model        | `ACTConfig` / `ACTModel`                                        |
| Pretrained checkpoint | `pretrained_name_or_path=None` by default (lazy initialization) |
| Extra                 | None (included in base)                                         |
| Export backends       | Torch, OpenVINO, ONNX, ExecuTorch                               |

## Architecture

![ACT architecture diagram](../assets/policies/act-architecture.svg)

## Installation

ACT requires no policy-specific extra beyond the base installation and hardware
(`cpu`/`cu132`/`xpu`) extras:

```bash
uv add physicalai-train
```

## Quick Start

```python
from physicalai.data import LeRobotDataModule
from physicalai.policies import ACT
from physicalai.train import Trainer

datamodule = LeRobotDataModule(repo_id="lerobot/pusht")
policy = ACT()
Trainer(max_epochs=100).fit(policy, datamodule=datamodule)
```

Train with the PushT recipe:

```bash
physicalai fit --config configs/physicalai/act/pusht/default.yaml
```

Load a trained policy with `ACT.load_from_checkpoint("checkpoints/model.ckpt")`.

The model is built lazily during `setup()` from the datamodule, or eagerly when
`dataset_stats` is supplied. On the pretrained path,
`pretrained_name_or_path` resolves a local directory or Hugging Face repo
containing `config.json` and `model.safetensors`; pass either
`pretrained_name_or_path` or `dataset_stats`, not both.

## Configuration

`ACTConfig` and the `ACT` constructor expose the following main options.

| Group          | Option                               | Default                                                                                                       |
| -------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------- |
| Input / output | `n_obs_steps`                        | `1` (observation steps passed to the policy)                                                                  |
|                | `chunk_size`                         | `100` (predicted action chunk length)                                                                         |
|                | `n_action_steps`                     | `100` (actions executed per invocation; must not exceed `chunk_size`)                                         |
| Vision         | `vision_backbone`                    | `"resnet18"` (Torchvision ResNet backbone)                                                                    |
|                | `pretrained_backbone_weights`        | `"ResNet18_Weights.IMAGENET1K_V1"` (`None` disables pretrained backbone weights)                              |
|                | `replace_final_stride_with_dilation` | `False` (replaces the final 2x2 stride with a dilated convolution)                                            |
|                | `image_size`                         | `(384, 384)` (policy constructor default)                                                                     |
|                | `use_imagenet_stats`                 | `True` (normalizes 3-channel images with ImageNet mean/std)                                                   |
| Transformer    | `pre_norm`                           | `False` (pre-norm transformer blocks)                                                                         |
|                | `dim_model`                          | `512` (hidden dimension)                                                                                      |
|                | `n_heads`                            | `8` (attention heads)                                                                                         |
|                | `dim_feedforward`                    | `3200` (feed-forward expansion dimension)                                                                     |
|                | `feedforward_activation`             | `"relu"` (feed-forward activation)                                                                            |
|                | `n_encoder_layers`                   | `4` (encoder layers)                                                                                          |
|                | `n_decoder_layers`                   | `1` (decoder layers)                                                                                          |
| VAE            | `use_vae`                            | `True` (variational objective with an extra VAE encoder)                                                      |
|                | `latent_dim`                         | `32` (VAE latent dimension)                                                                                   |
|                | `n_vae_encoder_layers`               | `4` (VAE encoder layers)                                                                                      |
|                | `kl_weight`                          | `10.0` (KL-divergence loss weight when `use_vae` is enabled)                                                  |
| Inference      | `temporal_ensemble_coeff`            | `None` (enables temporal ensembling; `n_action_steps` must be `1` when set)                                   |
| Training       | `dropout`                            | `0.1` (transformer dropout)                                                                                   |
|                | `optimizer_lr`                       | `1e-5` (learning rate)                                                                                        |
|                | `optimizer_lr_backbone`              | `1e-5` (backbone learning rate)                                                                               |
|                | `optimizer_weight_decay`             | `1e-4` (weight decay)                                                                                         |
|                | `optimizer_grad_clip_norm`           | `10.0` (gradient clipping norm)                                                                               |
|                | `compile_model`                      | `False` (applies `torch.compile`)                                                                             |
| Multi-task     | `tasks`                              | `None` (two or more prompts train a task embedding; `None` reads a multi-task list from the training dataset) |

Inputs require at least one image feature (`observation.image` or
`observation.images.*`) or `observation.environment_state`; `action` is a
required output. Multiple camera views are supported when they share the same
shape, and `observation.state` is optional.

## Export

ACT supports Torch, OpenVINO, ONNX, and ExecuTorch backends:

```python
policy.export("./exports", backend="openvino")
```

See [Export & Inference Guide](../how-to/export-inference.md).
