---
sidebar_position: 1
sidebar_label: ACT
---

# ACT

Action Chunking with Transformers (ACT) predicts a chunk of future actions from
observations using a transformer-based policy. See
[Zhao et al. 2023](https://arxiv.org/abs/2304.13705).

## At a Glance

| Item                  | Value                                                                  |
| --------------------- | ---------------------------------------------------------------------- |
| Policy class          | `physicalai.policies.ACT` (`physicalai.policies.act.ACT`)              |
| Config / model        | `ACTConfig` / `ACTModel`                                               |
| Pretrained checkpoint | `pretrained_name_or_path=None` by default (lazy initialization)        |
| Export backends       | Torch, OpenVINO, ONNX, ExecuTorch                                      |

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

| Group              | Option                             | Default                              | Notes                                                        |
| ------------------ | ---------------------------------- | ------------------------------------ | ------------------------------------------------------------ |
| Input / output     | `n_obs_steps`                      | `1`                                  | Observation steps passed to the policy.                      |
|                    | `chunk_size`                       | `100`                                | Predicted action chunk length.                               |
|                    | `n_action_steps`                   | `100`                                | Actions executed per invocation; must not exceed `chunk_size`. |
| Vision             | `vision_backbone`                  | `"resnet18"`                         | Torchvision ResNet backbone.                                 |
|                    | `pretrained_backbone_weights`      | `"ResNet18_Weights.IMAGENET1K_V1"`   | `None` disables pretrained backbone weights.                 |
|                    | `replace_final_stride_with_dilation` | `False`                            | Replaces the final 2x2 stride with a dilated convolution.    |
|                    | `image_size`                       | `(384, 384)`                         | Policy constructor default.                                  |
|                    | `use_imagenet_stats`               | `True`                               | Normalizes 3-channel images with ImageNet mean/std.          |
| Transformer        | `pre_norm`                         | `False`                              | Pre-norm transformer blocks.                                 |
|                    | `dim_model`                        | `512`                                | Hidden dimension.                                            |
|                    | `n_heads`                          | `8`                                  | Attention heads.                                             |
|                    | `dim_feedforward`                  | `3200`                               | Feed-forward expansion dimension.                            |
|                    | `feedforward_activation`           | `"relu"`                             | Feed-forward activation.                                     |
|                    | `n_encoder_layers`                 | `4`                                  | Encoder layers.                                              |
|                    | `n_decoder_layers`                 | `1`                                  | Decoder layers.                                              |
| VAE                | `use_vae`                          | `True`                               | Variational objective with an extra VAE encoder.             |
|                    | `latent_dim`                       | `32`                                 | VAE latent dimension.                                        |
|                    | `n_vae_encoder_layers`             | `4`                                  | VAE encoder layers.                                          |
|                    | `kl_weight`                        | `10.0`                               | KL-divergence loss weight when `use_vae` is enabled.         |
| Inference          | `temporal_ensemble_coeff`          | `None`                               | Enables temporal ensembling; `n_action_steps` must be `1` when set. |
| Training           | `dropout`                          | `0.1`                                | Transformer dropout.                                         |
|                    | `optimizer_lr`                     | `1e-5`                               | Learning rate.                                               |
|                    | `optimizer_lr_backbone`            | `1e-5`                               | Backbone learning rate.                                      |
|                    | `optimizer_weight_decay`           | `1e-4`                               | Weight decay.                                                |
|                    | `optimizer_grad_clip_norm`         | `10.0`                               | Gradient clipping norm.                                      |
|                    | `compile_model`                    | `False`                              | Applies `torch.compile`.                                     |
| Multi-task         | `tasks`                            | `None`                               | Two or more prompts train a task embedding; `None` reads a multi-task list from the training dataset. |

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
