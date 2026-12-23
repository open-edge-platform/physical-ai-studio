---
sidebar_position: 99
sidebar_label: Third-Party (LeRobot)
---

# Third-Party Policies (LeRobot)

[![GitHub](https://img.shields.io/badge/GitHub-Source-181717?logo=github)](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/src/physicalai/policies/lerobot)
[![Install](https://img.shields.io/badge/Extra-physicalai--train[lerobot]-blue)](#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE)

PhysicalAI integrates third-party LeRobot policies in two ways:

1. **Lightning wrappers** under `physicalai.policies.lerobot` that delegate to
   the native LeRobot policy. Named aliases provide stable class paths and
   `isinstance` checks; a dynamic wrapper covers the rest of LeRobot's registry.
2. **Native framework engine plugin** (`LeRobotEngine`) that runs LeRobot's own
   configuration, CLI, and trainer in a locked worker environment.

## At a Glance

| Item            | Value                            |
| --------------- | -------------------------------- |
| Package         | `physicalai.policies.lerobot`    |
| Named aliases   | 8 curated aliases                |
| Dynamic wrapper | `LeRobotPolicy(policy_name=...)` |
| Native engine   | `LeRobotEngine`                  |
| Extra           | `physicalai-train[lerobot]`      |

## Architecture

![LeRobot integration architecture diagram](../assets/policies/lerobot-architecture.svg)

## Installation

```bash
uv add 'physicalai-train[lerobot]'
```

## Quick Start

```python
from physicalai.policies import get_policy
from physicalai.policies.lerobot import ACT, Diffusion, LeRobotPolicy

# Named alias through the factory
policy = get_policy("act", source="lerobot", optimizer_lr=1e-4)

# Dynamic selection
policy = LeRobotPolicy(policy_name="diffusion", optimizer_lr=1e-4)
```

Train with LeRobot's native CLI:

```bash
physicalai train lerobot --policy.type=act --dataset.repo_id=lerobot/pusht --steps=20000
```

## Configuration

LeRobot wrappers are configured through LeRobot's own `PreTrainedConfig`
dataclasses (`ACTConfig`, `DiffusionConfig`, and so on); YAML configs target the
alias class path. See [Named Aliases](#named-aliases) and
[Dynamic Wrapper](#dynamic-wrapper) for configuration examples, and
[Native LeRobot Engine](#native-lerobot-engine) for running LeRobot's own
`TrainPipelineConfig`.

## Named Aliases

Each alias lives in `physicalai/policies/lerobot/aliases.py` as a thin
`NamedLeRobotPolicy` subclass binding a fixed `POLICY_NAME`. Configuration
flows through LeRobot's own `PreTrainedConfig` dataclasses (`ACTConfig`,
`DiffusionConfig`, and so on).

| Alias       | `POLICY_NAME` | Notes                                                                                                                                                                                                                     |
| ----------- | ------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ACT`       | `act`         | LeRobot ACT (Action Chunking Transformer) policy.                                                                                                                                                                         |
| `Diffusion` | `diffusion`   | LeRobot Diffusion Policy.                                                                                                                                                                                                 |
| `SmolVLA`   | `smolvla`     | LeRobot SmolVLA policy.                                                                                                                                                                                                   |
| `PI0`       | `pi0`         | LeRobot PI0 policy.                                                                                                                                                                                                       |
| `PI05`      | `pi05`        | LeRobot PI0.5 policy.                                                                                                                                                                                                     |
| `PI0Fast`   | `pi0_fast`    | LeRobot PI0Fast policy.                                                                                                                                                                                                   |
| `Groot`     | `groot`       | NVIDIA GR00T-N1. Upstream hardcodes `flash_attention_2`, unavailable on CPU and on GPUs without `flash-attn`; equivalence is registered as `xfail`.                                                                       |
| `XVLA`      | `xvla`        | LeRobot X-VLA. Upstream `XVLAConfig` requires an explicit `vision_config` kwarg that cannot be derived from a `LeRobotDataset` alone, so `from_dataset` is not exercised; direct construction with `vision_config` works. |

The package also defines:

- `SUPPORTED_POLICIES`: the eight named alias names above.
- `VALIDATED_EQUIVALENCE_POLICIES`: the subset currently covered by the
  wrapper-vs-native equivalence suite (`act`, `diffusion`, `smolvla`).

## Dynamic Wrapper

`LeRobotPolicy(policy_name=...)` accepts any LeRobot-registered policy name.
Names outside the curated named set (for example `vqbet`, `tdmpc`, or `sac`)
are routed as a best-effort escape hatch and emit a one-time `UserWarning`.
`get_policy(name, source="lerobot")` dispatches named policies to their alias and
other names to `LeRobotPolicy`.

```python
from physicalai.policies import get_policy
from physicalai.policies.lerobot import ACT, Diffusion, LeRobotPolicy

# Named alias through the factory
policy = get_policy("act", source="lerobot", optimizer_lr=1e-4)

# Dynamic selection
policy = LeRobotPolicy(policy_name="diffusion", optimizer_lr=1e-4)
```

Common wrapper entry points:

- `ACT.from_dataset("lerobot/pusht", dim_model=512)`: builds features from the
  dataset and returns an `ACT` instance.
- `ACT.from_pretrained("path/to/saved_dir")`: loads a LeRobot-compatible saved
  directory or Hugging Face Hub repo.
- `ACT.load_from_checkpoint("path/to/model.ckpt")`: loads a Lightning
  checkpoint.
- `ACT(config=ACTConfig(...), input_features=..., output_features=...)`:
  eager construction; omit features to extract them lazily during `setup()`.

YAML configs target the alias class path, for example:

```yaml
model:
  class_path: physicalai.policies.lerobot.ACT
  init_args:
    policy_config:
      dim_model: 512
      chunk_size: 100
      optimizer_lr: 1.0e-5
```

See [LeRobot Policy Integration](../explanation/policy/lerobot.md) for the
wrapper design, validation tiers, and implementation details.

## Native LeRobot Engine

`LeRobotEngine` keeps LeRobot's own configuration and trainer instead of wrapping
its model in Lightning. It serializes a LeRobot `TrainPipelineConfig` and runs
LeRobot inside its locked worker environment (`physicalai.isolate`). The host and
worker LeRobot versions must match.

```python
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.act.configuration_act import ACTConfig
from physicalai.engine import Engine
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine

engine = LeRobotEngine()
config = TrainPipelineConfig(
    dataset=DatasetConfig(repo_id="lerobot/pusht"),
    policy=ACTConfig(device="cuda", push_to_hub=False),
    steps=20_000,
)
run = engine.train(config)
package = engine.export(run, "exports/act", backend="native")
model = Engine.load(package)
```

From the CLI, everything after the framework name is passed through to LeRobot's
native CLI unchanged:

```bash
physicalai train lerobot --policy.type=act --dataset.repo_id=lerobot/pusht --steps=20000
physicalai train lerobot --policy.type=act --policy.device=xpu --dataset.repo_id=lerobot/pusht
physicalai train --interpreter /opt/lerobot/bin/python lerobot --help
```

LeRobot's `--policy.device` selects both the training device and the matching
managed worker torch extra. `physicalai engine prepare`, `list`, and `prune`
manage the cached environments.

The plugin packages the native `pretrained_model/` folder with a Runtime
manifest. Its Runtime adapter runs LeRobot's own preprocessor,
`select_action()`, postprocessor, and reset inside the installed plugin. The
plugin enforces structural safety checks for policy identifiers, rejects
reward-model training, and validates saved checkpoint processors use registered
steps or `lerobot.*` classes with plain `.safetensors` state files.

See [Native Framework Engines and Policy Plugins](../explanation/policy/engine-and-frameworks.md)
for the engine API, worker environments, enablements, and Runtime package
details.

## Export

Use the native engine backend to export a trained run:

```python
package = engine.export(run, "exports/act", backend="native")
```

The package includes the native `pretrained_model/` folder and a Runtime
manifest. See [Native LeRobot Engine](#native-lerobot-engine) for the Runtime
adapter and safety checks.
