# Physical AI LeRobot Policy Plugin

This plugin connects LeRobot's native trainer and policy format to Physical AI. It provides a `LeRobotEngine` under the `physicalai.engines` entry-point group and a Runtime adapter under `physicalai.inference.adapters`. The adapter owns LeRobot preprocessing, stateful action selection, postprocessing, and episode reset; robot installations do not need `physicalai-train`.

## Install

The plugin's base install stays lightweight (`physicalai`, `numpy`, `openvino`, `safetensors` — zero PyTorch, zero LeRobot, zero `physicalai-train`) so edge robots can load exported Tier 3 OpenVINO `.lerobot-bundle` packages directly:

- **Edge robot (exported OpenVINO bundles):** `uv add physicalai-lerobot-policy-plugin`
- **Edge robot with unseen VLA prompts (Tier 3 OpenVINO):** `uv add 'physicalai-lerobot-policy-plugin[vla]'`
- **Robot running unexported native `.lerobot` checkpoints:** `uv add 'physicalai-lerobot-policy-plugin[native]'`
- **Studio / training host:** `uv add 'physicalai-lerobot-policy-plugin[train]'` (or via `library/`'s `--extra lerobot`)

For library development, install the host torch variant that matches the machine and the LeRobot engine extra from `library/`:

```bash
uv sync --extra cu132 --extra lerobot
```

Use `--extra cpu` or `--extra xpu` instead when appropriate. This host extra controls host-side PyTorch and first-party training; it does not select LeRobot's managed worker. The worker has its own locked CPU, CUDA 13.2 (`cu132`), and XPU torch variants and follows LeRobot's native device selection.

## Native CLI

`pai train lerobot` passes native arguments to LeRobot's `lerobot-train` command. The worker's standard output, standard error, and exit code are passed through unchanged:

```bash
pai train lerobot --policy.type=act --policy.device=cuda --dataset.repo_id=lerobot/pusht --steps=20000 \
  --policy.push_to_hub=false --trackio.push_to_hub=false
pai train lerobot --policy.type=act --policy.device=xpu --dataset.repo_id=lerobot/pusht \
  --policy.push_to_hub=false --trackio.push_to_hub=false
pai train --interpreter /opt/lerobot/bin/python lerobot --help
```

LeRobot pushes the trained policy and its Trackio logs to the Hugging Face Hub by default. `--policy.push_to_hub=false` is required unless you also pass `--policy.repo_id`, and `--trackio.push_to_hub=false` keeps Trackio logs local (`trackio show`) instead of syncing them to a Space. `LeRobotEngine.run()` defaults both to `false` unless its settings or `config_path` file set them.

When fine-tuning a pretrained policy whose camera names differ from your dataset's, map them with `--rename_map`, for example `--rename_map='{"observation.images.front": "observation.images.camera1"}'`. The dataset may have fewer cameras than the pretrained policy; see [Runtime Packages](#runtime-packages) for how export handles that.

LeRobot's native `--policy.device` selects the policy device and matching worker torch extra (`cuda` → `cu132`, `xpu` → `xpu`, `cpu` → `cpu`). If the native config does not specify a device, the engine detects available XPU, then CUDA, then CPU without relying on the host torch build. Native arguments pass through unchanged. `--interpreter` skips managed provisioning; the supplied Python must already have the torch build required by the native device.

Prepare a managed environment ahead of time (or while building an image), inspect its lock and size, and remove stale environments with:

```bash
pai engine prepare lerobot --accelerator xpu
pai engine list
pai engine prune
```

Managed environments are prepared by Runtime's `physicalai.isolate` `UvProvider` with the `uv` installed alongside Studio (the `uv` package), falling back to `uv` on `PATH`. `pai engine prepare --accelerator` selects which worker profile to pre-provision; a later training call still follows its native device setting or automatic hardware detection. Python config objects passed to `LeRobotEngine.train()` must match the worker's exact LeRobot version; native CLI flags and config files only need to satisfy the plugin's supported version range.

## Python API

```python
from lerobot.configs.default import DatasetConfig
from lerobot.configs.train import TrainPipelineConfig
from lerobot.policies.act.configuration_act import ACTConfig
from physicalai.engine import Engine
from physicalai_lerobot_policy_plugin.engine import LeRobotEngine

config = TrainPipelineConfig(
    dataset=DatasetConfig(repo_id="lerobot/pusht"),
    policy=ACTConfig(push_to_hub=False, device="cuda"),
    steps=20_000,
)

engine = LeRobotEngine()
run = engine.train(config)  # policy.device selects the matching worker torch extra
package = engine.export(run, "exports/act")
model = Engine.load(package)
```

`Engine.get("lerobot")` returns the class, and `Engine.create("lerobot")` creates an engine instance. `LeRobotEngine.run()` accepts native settings and overrides `dataset.repo_id`, `dataset.root`, `output_dir`, and `policy.device` with its standard inputs. Its `device` argument selects both the LeRobot device and matching worker torch extra; use `device="auto"` for hardware-aware detection.

LeRobot's worker projects and locks ship as plugin package data under `envs/train/` (training) and `envs/export/` (OpenVINO and ExecuTorch OpenVINO export). All compatible LeRobot 0.7 policy extras share the single locked `envs/train/` training environment (per accelerator: `cpu`, `cu132`, `xpu`), while `envs/export/` serves both export enablements. Runtime `physicalai.isolate` synchronizes each project into the shared cache keyed by its source and Python/extras profile and records `env.*` labels so `pai engine list` and `pai engine prune` track them (and `pai engine prune` cleans up older per-family environments). Training, export, and Tier 2 ExecuTorch bundle inference run through dedicated worker modules under `worker/{train,export,bundle}.py` over `physicalai.isolate.Worker`'s pickle-free `PAI1` protocol (with version handshakes, streaming progress, and cooperative cancellation).

## Runtime Packages

Exporting a LeRobot checkpoint produces a Runtime package under one of three backends:

- `native` (default): packages the unchanged `pretrained_model/` files under a `.lerobot` artifact directory. The native Runtime adapter loads LeRobot's saved pre/postprocessor pipelines in-process, calls `select_action()`, and forwards resets to the policy and processors. _(Note: host-side native loading requires any policy-specific optional extras — such as `lerobot[groot]` or `lerobot[pi]` — to be installed in the host environment; exported `openvino` and `executorch_openvino` bundles have no such host dependency.)_
- `openvino`: compiles the policy inside the isolated `envs/export/` worker to direct OpenVINO IR (`.xml` + `.bin`, with optional NNCF `fp16` / `int8` / `int4` weight compression) inside a dual-compatible `.lerobot-bundle` package. The bundle Runtime adapter executes it in-process using only `openvino`, `numpy`, and `safetensors` (zero PyTorch, zero LeRobot, zero `physicalai.isolate`).
- `executorch_openvino`: compiles the policy inside `envs/export/` to ExecuTorch `.pte` with the OpenVINO delegate inside a `.lerobot-bundle` package. The bundle Runtime adapter verifies environment provenance with `isolate.require_environment(...)` and runs `worker/bundle.py`'s `BundlePolicy` handler through `EXPORT_ENV.worker(...)` (or a user-managed `--interpreter` via `isolate.ExternalInterpreter`), keeping PyTorch out of RAM (`torch_loaded=False`).

Bundle export reads the robot's observations from the dataset the checkpoint was trained on, which `train_config.json` records: the exported bundle takes the dataset's camera and state names and shapes, and the saved preprocessor applies the training `rename_map`. This matters for fine-tuned VLAs, whose `config.json` keeps the pretrained policy's input features (for example SmolVLA's three 256×256 cameras or Pi0.5's 32-dimension state): a pretrained camera the dataset does not provide is left out of the bundle, and the policy handles its absence as it did in training. If the dataset is not at its recorded path on the exporting machine, or the checkpoint comes from the Hub, pass it with `--export_options.dataset=<path or repo_id>`; without a dataset, the export falls back to `config.json`'s input features.

The plugin exposes the full LeRobot 0.7 policy catalog across training, `cli()`, native packaging, and bundle export while enforcing structural safety checks (`validation.py`): valid policy identifiers, `lerobot.*` processor classes and safe `.safetensors` state files without symlinks or path traversal, strict `export.json` `runtime_imports` allowlisting, and reward-model training rejection. Policy families known to fetch unpinned remote Hugging Face code (`fineart_vla`, `gaussian_actor`, `groot`, `pi0_fast`, `wall_x`) log a warning when selected.

## Robot Deployment (`RobotRuntime`)

Ready-to-edit `physicalai run --config` YAML templates live under [`configs/`](configs/):

| Topology                          | Template                                                                         | Robot Host Requirements                                                           |
| --------------------------------- | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| **A. Tier-3 OpenVINO local**      | [`configs/runtime_openvino_local.yaml`](configs/runtime_openvino_local.yaml)     | `physicalai-lerobot-policy-plugin` (zero `torch`, `lerobot`, `isolate`)           |
| **B. Tier-2 ExecuTorch / native** | [`configs/runtime_executorch_local.yaml`](configs/runtime_executorch_local.yaml) | `physicalai-lerobot-policy-plugin` + `pai engine prepare lerobot` (or `[native]`) |
| **C. Remote Zenoh client**        | [`configs/runtime_remote_client.yaml`](configs/runtime_remote_client.yaml)       | `physicalai[transport]` only (zero `torch`, `lerobot`, `openvino`, plugin)        |

```bash
# Local (Topology A / B):
physicalai run --config plugins/policies/lerobot/configs/runtime_openvino_local.yaml --run.duration_s=60

# Offboard server + thin client (Topology C; tunnel `physicalai inference port lerobot-so101` over SSH):
physicalai inference serve --name lerobot-so101 --export-dir exports/lerobot_ov --device GPU
physicalai run --config plugins/policies/lerobot/configs/runtime_remote_client.yaml --run.duration_s=60
```

Use `SyncExecution()` + `ReplaceSmoother` for step-for-step `lerobot-rollout` parity (and for stateful `chunk_size == 1` policies such as Diffusion or temporal-ensemble ACT); switch stateless chunkers (`ACT`, `SmolVLA`, `Pi0.5`, `X-VLA`) to `AsyncExecution(request_threshold=0.5)` + `LerpSmoother(duration_frames=5)` for smoother motion. Dynamic unseen prompts on Tier-3 VLA bundles require the optional `[vla]` extra (`tokenizers>=0.20`).

## Development Checks

The plugin has no lockfile of its own: `library/uv.lock` locks it as an editable path dependency, so its tests run in the library environment. From the repository root, run the focused contract tests with the torch extra you installed (`cpu`, `cu132` or `xpu`):

```bash
uv run --project library --extra cu132 --extra tests --extra lerobot \
    pytest library/tests/unit/engine plugins/policies/lerobot/tests
```

uv also reads this plugin's `[tool.uv.sources]` when it resolves the library, so its `physicalai` pin must match `plugins/policies/gr00t/pyproject.toml`, `library/pyproject.toml`, and `application/backend/pyproject.toml`; move all four together and refresh both lockfiles.

Optional public-dataset training checks are gated because they download data and start the isolated worker:

```bash
PHYSICALAI_RUN_LEROBOT_INTEGRATION=1 \
PHYSICALAI_LEROBOT_DEVICE=auto \
PHYSICALAI_LEROBOT_TEST_STEPS=5 \
HF_LEROBOT_HOME=/path/to/lerobot-cache \
uv run --project library --extra cu132 --extra tests --extra lerobot \
    pytest library/tests/integration/test_engine_lerobot_hf_training.py::test_native_lerobot_training_matches_engine_on_pinned_pusht -s
```
