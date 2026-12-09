# Native Framework Engines and Policy Plugins

Robotics policies come from different frameworks, each with its own configuration, training loop, checkpoint format and inference processing. Reimplementing those recipes in one training loop can change their behavior. Engines let a framework or model repository keep its own training, while Physical AI provides one place to discover engines, launch native training in isolated environments, and load the results through Runtime.

A new model is enabled in the earliest of these stages that meets its quality and deployment needs:

1. **Framework plugin**: expose the policies a training framework already supports, such as LeRobot.
2. **Repository plugin**: support one model from its own repository, early.
3. **Enablement**: add a capability, such as accelerator training or an optimized export, preferably upstream.
4. **First-party policy**: implement the policy in Studio when an external integration is too fragile.

## Architecture

```text
Python API / pai CLI / Studio
            │
            ▼
Engine registry (`physicalai.engines`)
  ├── Trainer: first-party Lightning training, in-process
  ├── LeRobotEngine: LeRobot's own config, CLI and trainer, in a locked worker environment
  ├── StarVLAEngine: StarVLA's YAML configs, CLI, multi-GPU torchrun, and OpenVINO export
  └── other framework or repository engines, added as plugins
            │
locked worker environments (`physicalai.isolate`)
            ▼
native checkpoint → Runtime package → InferenceModel ← plugin RuntimeAdapter
```

Engines and plugins do not import Studio. Studio owns presentation, projects, training targets and jobs; Runtime loads packages through the plugins' registered inference adapters.

## Engine API

`Engine` packages models for Runtime and reports capabilities; `TrainingEngine` adds native training. An engine that only packages or exports models subclasses `Engine`, and `pai train` rejects it.

```python
class Engine(ABC):
    framework: ClassVar[str]
    env: ClassVar[Environment | None] = None                          # the engine's own environment
    policy_envs: ClassVar[Mapping[str, Environment]] = {}              # environments for specific policies
    enablements: ClassVar[tuple[Enablement, ...]] = ()

    def export(self, source, output_path, backend=None, **options) -> Path: ...   # abstract
    def policies(self) -> list[str]: ...                                          # abstract
    def capabilities(self, policy: str) -> Capabilities: ...
    def checkpoint_path(self, source: Run | str | Path) -> Path: ...              # a run of this engine, or a path


class TrainingEngine(Engine):
    native_cli: ClassVar[str | None] = None                                             # e.g. "lerobot-train"
    def cli(self, argv: Sequence[str], *, interpreter: Path | None = None) -> int: ...   # runs native_cli by default
    def train(self, config, hooks=None) -> Run: ...
    def run(self, settings, *, dataset, output_dir, device, hooks=None, interpreter=None) -> Run: ...
    def config_schema(self, policy: str) -> dict: ...                                   # abstract
```

`Engine.get(name)` returns an engine class, `Engine.create(name, **options)` an instance, and `Engine.load(package)` a Runtime model. Both are typed as the base `Engine` for plugin engines; import a plugin's class to use its own methods with type checking. `Run` describes a native run; `TrainHooks` receives progress and can request cancellation.

### First party: Trainer

`physicalai.train.Trainer` is the first-party engine. It inherits Lightning's `fit`, `validate`, `test` and `predict` unchanged, and can also be selected by name:

```python
from physicalai.engine import Engine

trainer = Engine.create("physicalai", max_epochs=10, precision="bf16-mixed", accelerator="gpu")
trainer.fit(policy, datamodule=data)
Trainer.export(policy, "exports/act", backend="openvino")  # the backend is required
```

### LeRobot

`LeRobotEngine` keeps LeRobot's own configuration and trainer. It serializes a `TrainPipelineConfig` and runs LeRobot in its locked worker environment; the host and worker LeRobot versions must match.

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

### StarVLA

`StarVLAEngine` trains StarVLA's VLM and world-model frameworks (`QwenGR00T`, `QwenPI`, `QwenOFT`, `QwenFast`, `CosmoPredict2*`, `Wan*`) using StarVLA's own YAML configs and `KEY=VALUE` dotlist overrides in locked CUDA worker environments declared via `policy_envs` (with no default fallback environment). Setting `all_devices=True` with `device="cuda"` supervises multi-GPU data-parallel `torchrun` training across all visible GPUs while relaying rank-0 progress events and coordinated cancellation across ranks.

```python
from pathlib import Path
from physicalai.engine import Engine

starvla = Engine.get("starvla")
run = starvla.run(
    {"config_yaml": "plugins/policies/starvla/configs/qwengroot_libero.yaml", "all_devices": False},
    dataset=Path("/path/to/datasets"),
    output_dir=Path("/path/to/runs/starvla"),
    device="cuda:0",
)
native_pkg = starvla.export(
    run,
    "exports/starvla-native",
    backend="native",
    io="plugins/policies/starvla/configs/libero_io.json",
)
ov_pkg = starvla.export(
    run,
    "exports/starvla-ov",
    backend="openvino",
    io="plugins/policies/starvla/configs/libero_io.json",
)  # QwenGR00T/QwenPI/QwenOFT on Qwen3-VL
model = Engine.load(ov_pkg)
```

`StarVLAEngine.export()` accepts `io` as an `IoSpec`, `ModalityIoSpec`, or JSON file path (such as `configs/libero_io.json`) and produces two package formats:

- **Native packages (`.starvla`)**: safetensors checkpoint, local backbone weights, and `package.json`, executed by the plugin's native adapter in an isolated CUDA worker.
- **OpenVINO packages (`.starvla_ov`)**: converted on CPU in the `qwengr00t-openvino` enablement environment and run in-process by the Tier-3 pure-NumPy + OpenVINO adapter with zero `physicalai.isolate`, `torch`, or StarVLA imports.

The plugin also ships two optional bridges:

- **`physicalai_starvla_policy_plugin.serve`** (`[serve]` extra): exposes any native or OpenVINO Runtime package over StarVLA's msgpack-over-WebSocket policy-server protocol so upstream benchmark clients run unchanged.
- **`physicalai_starvla_policy_plugin.rlinf`**: exports plugin runs into StarVLA's checkpoint layout for RLinf post-training and validates/imports RLinf's safetensors weights back into a plugin run for Runtime packaging.

Other engines register through the `physicalai.engines` entry-point group and define their own constructor and methods. A plugin's base install registers its Runtime adapter; `physicalai-train` is needed only for training.

## CLI

```bash
pai train lerobot --policy.type=act --dataset.repo_id=lerobot/pusht --steps=20000
pai train lerobot --help
pai train --interpreter /opt/lerobot/bin/python lerobot --config_path=./train_config.json
```

Everything after the framework name goes to the framework's own CLI unchanged, with its streams and exit status. `--interpreter` comes before the framework name and runs a user-managed environment as is. Device selection stays native: LeRobot's `--policy.device` picks the matching worker environment, and the engine detects the hardware when it is not set.

## Worker environments

Conflicting framework and Runtime dependencies are never installed into one interpreter. `physicalai.isolate` owns
both locked environment declarations (`Environment`) and the unified cross-process worker primitive (`Worker`), so
Studio training/export and Runtime share one environment model, one canonical cache key, and one
pickle-free framed protocol (`PAI1`):

| `Environment` field | Purpose                                                                                                                                            |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `source`            | `BundledProject` (a project and lock shipped in the plugin) or `GitProject` (a framework's own project at a commit, optionally with patch series). |
| `name`, `owner`     | Environment identifier (`default`, a policy family, or an enablement) and owning engine name recorded as isolate cache labels.                     |
| `profiles`          | Mapping from accelerator profile (`cpu`, `cuda`, `xpu`) to `SyncProfile(python=..., extras=...)`.                                                  |
| `package`           | Primary framework distribution whose installed version `Worker` verifies against `uv.lock` before importing any handler code.                      |

Worker handlers are plain Python functions or classes with zero `physicalai` imports:

- `run_worker` and `run_job` launch `physicalai.isolate.Worker`, which isolates protocol streams onto private `O_CLOEXEC` descriptors (redirecting framework `print()` and child processes to `stderr`) and injects `ctx` (`ctx.progress(...)`, `ctx.raise_if_cancelled(...)`, `ctx.run_subprocess(...)`) into handlers that accept it.
- `run_cli(env, command, entrypoint=...)` runs a native command or worker handler through `isolate.run()` with inherited terminal streams and foreground terminal hand-over so prompts and Ctrl+C work naturally; `TrainingEngine.cli()` uses it for `native_cli`.
- `visible_devices(device)` returns the `CUDA_VISIBLE_DEVICES` setting for `cuda:N` relative to the caller's own mask.
- Runtime's `InferenceModel` and `RuntimeAdapter` stay pure, atomic, and in-process (zero `isolate` dependency); `Engine` orchestrates isolated environments for training, export, and any Day-1 native evaluation before a standalone OpenVINO/ONNX export exists.

[Add a Model Plugin](../../how-to/engine/add-a-model-plugin.md) lists the pieces a new plugin writes.

Environments are cached by source and sync profile under `~/.cache/physicalai/isolate/<key>` (`PHYSICALAI_ISOLATE_CACHE` overrides it), a cache Studio shares with Runtime. `Environment.prepare()` records `env.*` labels on every named environment it prepares, so `engine list` and `engine prune` manage those environments while leaving unlabeled environments untouched. A bundled project's lock must be current (`uv sync --locked`); an upstream Git project's lock is installed as is (`uv sync --frozen`). The worker verifies its framework version during the `hello` handshake before importing any handler code.

The LeRobot plugin ships a unified worker project under `envs/train/`, built for CPU, CUDA 13.2 (`cu132`) and XPU, matching Studio's host build. Because LeRobot 0.7 shares one non-conflicting dependency pin set across all compatible policy extras, every policy trains in the single locked `envs/train/` environment (per accelerator). `Engine.policy_envs` remains available if a future policy family requires conflicting dependencies.

```bash
pai engine prepare lerobot --accelerator cuda   # pre-provision the training environment
pai engine list                                 # show the engine's cached environments
pai engine prune                                # remove those no installed engine declares
```

## Runtime packages

The LeRobot engine packages the native `pretrained_model/` folder with a Runtime manifest. The plugin's Runtime adapter runs LeRobot's own preprocessor, `select_action()`, postprocessor and reset, one step at a time; executable code stays in the installed plugin, not the package.

The plugin exposes the full LeRobot 0.7 policy catalog across training, the CLI, and native packaging while enforcing structural safety checks: policy identifiers must be well-formed, reward-model training is rejected, and saved checkpoint processors must use registered steps or `lerobot.*` classes with plain `.safetensors` state files (no symlinks or path traversal). Policy families that may fetch unpinned remote code log a warning.

## Enablements

An engine declares capabilities it has validated for each policy. An enablement that needs different code or dependencies brings its own environment:

```python
Enablement(
    name="openvino",
    provides={"acme_policy": {"export": ("openvino",)}},
    env=Environment(
        source=GitProject(upstream, commit, patches=series),
        profiles={"cpu": SyncProfile(python="3.12")},
        name="openvino",
        owner="acme",
        package="acme",
    ),
)
```

A capability is offered only after a test passes: for training, the native run uses the expected device and recipe; for export, the package loads through the plugin's Runtime adapter and matches the native model's actions.

Changes are contributed upstream first, and a plugin then pins the upstream release. Until then, an enablement can apply a patch series to a pinned upstream commit:

| Series             | Patches live                                   | Pinned by                                           |
| ------------------ | ---------------------------------------------- | --------------------------------------------------- |
| `PublishedPatches` | In another repository at an immutable revision | Per-file SHA-256 digests and the resulting Git tree |
| `BundledPatches`   | In the plugin, reviewed in this repository     | Digests computed from the files; optional tree pin  |

Runtime applies patches with `git am` to a clean cached checkout only, never to a user's checkout or a model package. Moving the same patches between repositories keeps the environment's identity. Applying another team's patches requires SDL and license review.
