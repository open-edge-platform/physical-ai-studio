---
sidebar_position: 8
sidebar_label: PatchPolicy
---

# PatchPolicy

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/patch_policy)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[patch__policy]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)
[![Paper](https://img.shields.io/badge/arXiv-2607.18236-b31b1b?logo=arxiv)](https://arxiv.org/abs/2607.18236)

Patch Policy (`PatchPolicy`) uses image patches from a pretrained vision encoder
to predict a short sequence of robot actions. It supports diffusion and Behavior
Transformer (VQ-BeT) action heads; the default encoder is DINOv2 and the default
head is VQ-BeT. See the [paper](https://arxiv.org/abs/2607.18236) and
[upstream code](https://github.com/gaoyuezhou/patch_policy).

Predictions use only images; joint state is ignored. The encoder input images
have shape `[batch, history, channels, height, width]` with pixels in `[0, 1]`.

## At a Glance

| Item                | Value                                                                              |
| ------------------- | ---------------------------------------------------------------------------------- |
| Policy class        | `physicalai.policies.PatchPolicy` (`physicalai.policies.patch_policy.PatchPolicy`) |
| Config / model      | `PatchPolicyConfig` / `PatchPolicyModel`                                           |
| Default encoder     | `dinov2` (also `webssl`, `resnet18`)                                               |
| Default action head | `behavior_transformer` (or `diffusion`)                                            |
| Extra               | `physicalai-train[patch_policy]`                                                   |
| Export backends     | Torch, OpenVINO                                                                    |

## Architecture

![PatchPolicy architecture diagram](../assets/policies/patch-policy-architecture.svg)

## Installation

```bash
uv add 'physicalai-train[patch_policy]'
```

## Quick Start

```python
import torch

from physicalai.data import Feature, FeatureType, Observation
from physicalai.policies import PatchPolicy

input_features = [
    Feature(name="overview", ftype=FeatureType.VISUAL, shape=(3, 480, 640)),
    Feature(name="wrist", ftype=FeatureType.VISUAL, shape=(3, 480, 640)),
]
output_features = [Feature(name="action", ftype=FeatureType.ACTION, shape=(6,))]

policy = PatchPolicy(
    input_features=input_features,
    output_features=output_features,
    compile_model=False,
).eval()

# Supply history frames oldest first; images are resized/preprocessed internally.
observation = Observation(
    images={
        "overview": torch.rand(1, 2, 3, 480, 640),
        "wrist": torch.rand(1, 2, 3, 480, 640),
    },
)
with torch.inference_mode():
    actions = policy(observation)
```

Train with a shipped recipe:

```bash
physicalai fit --config configs/physicalai/patch_policy/pusht/dinov2-vqbet.yaml
physicalai fit --config configs/physicalai/patch_policy/so101/pick-and-place-dinov2-vqbet.yaml
physicalai fit --config configs/physicalai/patch_policy/so101/conveyor-dinov2-vqbet.yaml
```

## Configuration

`PatchPolicyConfig` defines the feature, architecture, and horizon contract.
The `PatchPolicy` constructor exposes the common subset.

| Group       | Option                                                              | Default                                                   |
| ----------- | ------------------------------------------------------------------- | --------------------------------------------------------- |
| Features    | `input_features` / `output_features`                                | Required resolved schemas                                 |
|             | `action_dim`                                                        | Flattened width of output action features                 |
|             | `tasks`                                                             | `[]` (ordered fixed-task prompts)                         |
| Horizon     | `n_obs_steps`                                                       | `2`                                                       |
|             | `chunk_size` / `n_action_steps`                                     | `5` / `1`                                                 |
| Encoder     | `encoder_name`                                                      | `"dinov2"` (also `webssl`, `resnet18`)                    |
|             | `encoder_output`                                                    | `"patches"` (also `cls`, `average`)                       |
|             | `image_size`                                                        | `(224, 224)`                                              |
| Action head | `action_head`                                                       | `"behavior_transformer"` (or `"diffusion"`)               |
|             | `hidden_dim` / `num_layers` / `num_heads`                           | `384` / `8` / `8`                                         |
|             | `dropout` / `embedding_dropout`                                     | `0.0` / `0.0`                                             |
| Diffusion   | `num_train_timesteps` / `num_inference_steps`                       | `100` / `100`                                             |
|             | `beta_schedule`                                                     | `"squaredcos_cap_v2"` (also `linear`, `scaled_linear`)    |
|             | `prediction_type`                                                   | `"epsilon"` (or `"sample"`)                               |
|             | `clip_sample` / `clip_sample_range`                                 | `True` / `1.0`                                            |
|             | `eta`                                                               | `1.0`                                                     |
| Inference   | `use_random_input_noise`                                            | `True` (the policy constructor arg is `use_random_noise`) |
| VQ-BeT      | `vq_latent_dim` / `vq_num_embeddings`                               | `512` / `16`                                              |
|             | `vq_num_groups` / `vq_action_scale`                                 | `2` / `500.0`                                             |
|             | `offset_loss_weight` / `secondary_code_weight` / `focal_loss_gamma` | `10.0` / `0.5` / `2.0`                                    |
| Optimizer   | `optimizer_lr` / `optimizer_weight_decay`                           | `3e-4` / `1e-4`                                           |
|             | `compile_model`                                                     | `False` (compiles the frozen encoder)                     |

Validation requires at least one visual input feature, `action_dim` matching the
flattened output action features, `hidden_dim` divisible by `num_heads`, and
`n_action_steps` in `[1, chunk_size]`. Task conditioning requires zero or at
least two non-empty unique prompts; a single prompt remains unconditioned.

## Notes

- `PatchPolicy.from_config(config)` initializes pretrained encoder weights by
  default; pass `encoder_pretrained=False` to skip them. Checkpoint loading
  restores saved weights without downloading encoder artifacts.
- Multi-task conditioning maps exact task prompts to integer task indices.
  Exports declare a `task_index` input and a Runtime `task_index` preprocessor,
  so prompts must exactly match those saved in the checkpoint.
- Fresh VQ-BeT tokenizer fitting supports only LeRobot datasets and
  single-device training.
- Diffusion with the default `clip_sample=True` requires action min/max
  statistics before training, prediction, or export. Deliberate raw-action
  diffusion without statistics requires `clip_sample=False`.
- To resume with the complete saved model config and optimizer state, use
  `PatchPolicy.load_from_checkpoint(checkpoint)` with
  `Trainer(...).fit(policy, datamodule=data, ckpt_path=checkpoint)`.

## Export

Patch Policy supports Torch and OpenVINO export:

```python
from physicalai.policies import PatchPolicy

policy = PatchPolicy.load_from_checkpoint("path/to/model.ckpt", map_location="cpu").eval()
policy.export("exports/patchpolicy-openvino", backend="openvino")
```

For deterministic export checks, pass `use_random_noise=False`.
