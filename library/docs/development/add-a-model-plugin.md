---
sidebar_position: 2
sidebar_label: Add a Model Plugin
---

# Add a Model Plugin

A model plugin lets an `Engine` orchestrate an external framework or model repository inside its own locked
`physicalai.isolate` environment (training, export, CLI, or Day-1 native evaluation) and produce self-contained
Runtime deployment packages (OpenVINO IR, ONNX, etc.) that run directly in `InferenceModel` with zero workers
and zero framework dependencies.

```text
physicalai.isolate   (Pure infrastructure — stdlib only, lazy numpy: Environment, cache, run(), Worker)
        │                                          │
        │ used by orchestrators (Engines)          │ composed directly by Tier 1/2 plugin
        ▼                                          │ RuntimeAdapters (~40 LoC) — NOT inference core!
Engine               (train / cli / run / export)  ▼
        │ writes Runtime package             Plugin RuntimeAdapter (entry point)
        │                                      • Tier 1/2: delegates to isolate.Worker
        │                                      • Tier 3:   in-process OV/ONNX (zero isolate)
        ▼                                          │
physicalai.inference (Pure atomic runtime — ZERO isolate, ZERO workers: InferenceModel, RuntimeAdapter,
                      ComponentRegistry, OpenVINOAdapter, ONNXAdapter, RemoteInferenceModel)
```

The LeRobot plugin (`plugins/policies/lerobot`) is a complete example. See
[Native Framework Engines](../explanation/policy/engine-and-frameworks.md) for the concepts.

## Plugin Directory Layout

Organize policy plugins around four pillars (plus an optional `enablements/` folder for temporary
upstream patches or compiler backends). Entry points stay identical whether a plugin starts flat
or grows into subpackages:

```toml
[project.entry-points."physicalai.engines"]
acme = "physicalai_acme_policy_plugin.engine:AcmeEngine"

[project.entry-points."physicalai.inference.adapters"]
acme = "physicalai_acme_policy_plugin.runtime:register"
```

### Minimal plugin (single environment, single adapter)

```text
plugins/policies/acme/
├── README.md
├── pyproject.toml
├── src/physicalai_acme_policy_plugin/
│   ├── __init__.py          # Docstring only (zero imports)
│   ├── envs/
│   │   ├── __init__.py      # DEFAULT_ENV (physicalai.isolate only)
│   │   └── default/
│   │       ├── pyproject.toml
│   │       └── uv.lock
│   ├── engine.py            # AcmeEngine(TrainingEngine) — Studio side (physicalai-train)
│   ├── runtime.py           # register() + RuntimeAdapter — Robot side (NO physicalai-train)
│   └── worker.py            # Plain Python handlers: train(), export() (ZERO physicalai imports)
└── tests/
    ├── test_engine.py
    ├── test_runtime.py
    └── test_worker.py
```

### Rich plugin (multiple environments, multiple adapters, temporary enablements)

When a plugin grows, upgrade `engine.py` → `engine/` and `runtime.py` → `runtime/` while keeping the
exact same entry points and dependency boundaries:

```text
plugins/policies/acme/
├── README.md
├── pyproject.toml
├── src/physicalai_acme_policy_plugin/
│   ├── __init__.py          # Docstring only (zero imports)
│   ├── envs/                # Locked worker envs (data + physicalai.isolate declarations)
│   │   ├── __init__.py      # TRAIN_ENV, EXPORT_ENV, WORKER_FILE
│   │   ├── train/{pyproject.toml, uv.lock}
│   │   └── export/{pyproject.toml, uv.lock}
│   ├── engine/              # Studio side (requires physicalai-train)
│   │   ├── __init__.py      # AcmeEngine
│   │   ├── cli.py           # CLI flag parsing, settings flattening, schema
│   │   └── packaging.py     # Runtime package creation & manifests
│   ├── runtime/             # Robot/Runtime side (NO physicalai-train)
│   │   ├── __init__.py      # register(registry) — zero-cost lazy adapter registration
│   │   ├── native.py        # Native/Tier 1 adapter
│   │   └── openvino.py      # Tier 3 torch-free OpenVINO executor
│   ├── worker.py            # Isolated subprocess handlers (ZERO physicalai imports)
│   └── enablements/         # Temporary upstream patches/backends (delete once upstreamed)
└── tests/
```

Dependency rules enforced by this layout:

- Keep base `dependencies` in `pyproject.toml` lightweight for edge deployment, and put heavy host
  frameworks behind optional extras (`[native]`, `[train]`).
- `envs/` imports only `physicalai.isolate` (stdlib-only) so both Studio and Runtime can share it.
- `engine/` (or `engine.py`) owns everything requiring `physicalai-train`.
- `runtime/` (or `runtime.py`) owns Runtime inference and must never import `physicalai-train` or
  eagerly load `torch`/`openvino` during `register()`.
- `worker.py` and `enablements/` have zero `physicalai` imports and run strictly inside isolated
  worker environments.
- Every plugin owns its unit tests under `plugins/policies/<name>/tests/`.

## Minimal pieces

| Piece           | What the plugin writes                                                                                | Shared code it uses                                                                 |
| --------------- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Locked env      | `env/pyproject.toml` + `uv.lock` (or a `GitProject` at a commit) declared as an `isolate.Environment` | `physicalai.isolate.Environment` (one canonical `Environment.key()` & cache labels) |
| Worker handlers | Plain Python functions/classes (`train(ctx, ...)`, `export(...)`, ...) — zero `physicalai` imports    | `physicalai.isolate.Worker` (`PAI1` framing, private `O_CLOEXEC` stdio, checks)     |
| Engine glue     | A `TrainingEngine` subclass (`policies()`, `config_schema()`, `run()`, `native_cli`)                  | `run_worker`, `run_job`, `run_cli`, `visible_devices` from `physicalai.engine`      |
| Packaging       | `export()`: writes a self-contained Runtime package (OpenVINO IR / ONNX / native) + `manifest.json`   | `Engine.checkpoint_path`, `staged_package`, `copy_files` from `physicalai.engine`   |

### Locked environment

Declare each environment with `physicalai.isolate.Environment` (stdlib-only, no `physicalai-train` import):

```python
from importlib import resources

from physicalai.isolate import BundledProject, Environment, SyncProfile

ENV = Environment(
    source=BundledProject(resources.files(__package__) / "env"),  # pyproject.toml + uv.lock
    profiles={"cuda": SyncProfile(python="3.12")},
    name="default",
    owner="acme",
    package="acme",  # distribution whose locked version Worker verifies before importing handler code
    version_spec=">=1.0,<2.0",  # optional range for user-managed --interpreter without host framework deps
    distribution="physicalai-acme-policy-plugin",
)
```

Ship `env/` in the wheel with `force-include`, as `plugins/policies/lerobot/pyproject.toml` does.

### Worker handlers (plain Python)

Worker code runs inside the locked environment through `physicalai.isolate.Worker`. Handlers are plain Python
functions or classes — no protocol imports, no `sys.argv` JSON parsing, no `if __name__ == "__main__":` boilerplate.
Handlers that declare a `ctx` parameter automatically receive the worker context (`ctx.progress(...)`,
`ctx.raise_if_cancelled(...)`, `ctx.run_subprocess(...)`, `ctx.hosted`, `ctx.project`):

```python
# acme_plugin/_worker.py (zero physicalai imports; directly unit-testable)
def train(ctx, flags: list[str], steps: int, output_dir: str) -> dict[str, str]:
    ctx.run_subprocess(["acme-train", *flags], total=steps)
    return {"output_dir": output_dir, "checkpoint": f"{output_dir}/last"}


def export_openvino(model_path: str, output_dir: str, precision: str = "fp16") -> dict[str, float]:
    # Export jobs return structured metrics directly (no sidecar JSON files).
    ...
    return {"cosine": 0.9999}
```

Multi-file workers simply pass a folder as `entrypoint` (e.g. `resources.files(__package__) / "_worker"`) and name
the module in `handler=` (e.g. `handler="train"`); `isolate.Worker` stages only that folder onto `sys.path`.

### Training & export glue

```python
from importlib import resources
from pathlib import Path

from physicalai.engine import TrainingEngine, copy_files, run_job, run_worker, staged_package, visible_devices
from physicalai.inference.manifest import Manifest, MetadataSpec, ModelSpec, PolicySource, PolicySpec

from .environments import ENV

_WORKER = resources.files(__package__) / "_worker.py"


class AcmeEngine(TrainingEngine):
    framework = "acme"
    env = ENV
    native_cli = "acme-train"  # `pai train acme ...` runs it with inherited terminal streams

    @classmethod
    def run(cls, settings, *, dataset, output_dir, device, hooks=None, interpreter=None):
        flags = [f"--data={dataset}", f"--output={output_dir}", *to_flags(settings)]
        return run_worker(
            ENV,
            _WORKER,
            kwargs={"flags": flags, "steps": settings["steps"], "output_dir": str(output_dir)},
            device="cuda",
            hooks=hooks,
            interpreter=interpreter,
            extra_env=visible_devices(device),
        )

    @classmethod
    def export(cls, source, output_path, backend="openvino", **options) -> Path:
        checkpoint = cls.checkpoint_path(source)
        with staged_package(output_path, sources=(checkpoint,)) as package:
            if backend == "openvino":
                metrics = run_job(
                    ENV,
                    _WORKER,
                    "export_openvino",
                    kwargs={"model_path": str(checkpoint), "output_dir": str(package / "model")},
                )
            else:
                copy_files(checkpoint, package / "policy.acme", ("config.json", "*.safetensors"))
            Manifest(
                policy=PolicySpec(name="acme_policy", source=PolicySource()),
                model=ModelSpec(artifacts={"openvino": "model/policy.xml"}),
                metadata=MetadataSpec(created_by="physicalai-acme-policy-plugin"),
            ).save(package / "manifest.json")
        return Path(output_path)
```

`visible_devices("cuda:N")` returns `CUDA_VISIBLE_DEVICES` for the caller's N-th visible GPU, relative to the
caller's existing mask. The same `train` handler serves `pai train` when `cli()` calls
`run_cli(ENV, argv, entrypoint=_WORKER)`: there `ctx.hosted` is false, `ctx.progress()` is a no-op, and
`isolate.run()` hands the terminal foreground to the child so interactive prompts and Ctrl+C work cleanly.

### Deployment inference

Core `physicalai.inference` (`InferenceModel`, `RuntimeAdapter`, `OpenVINOAdapter`, `ONNXAdapter`,
`RemoteInferenceModel`) stays 100% pure with zero `isolate` or worker coupling:

- **Tier 3 (Pure Edge):** Exported OpenVINO / ONNX packages load directly into `InferenceModel(export_dir)`
  in-process — `isolate` is never imported or invoked.
- **Tier 1 / Tier 2 (Day-1 Native or Patched Hybrid):** Register a thin `RuntimeAdapter` under
  `physicalai.inference.adapters` that composes `physicalai.isolate.Worker` directly (~40–60 LoC) and
  implements `load()`, `predict()`, `reset()`, and `close()`. `InferenceModel.reset()` invokes
  `adapter.reset()` automatically, so plugins do not need `*ResetCallback` manifest entries.
- **Remote Deployment:** Any package loaded by `InferenceModel` can be served over Zenoh via
  `InferenceServer` and consumed from a constrained robot with `RemoteInferenceModel`.

### Regression case

In-repo plugins add one entry to `CASES` in `library/tests/regression/test_plugin.py`: native settings,
the native reference policy, the Runtime input mapping, and the weights file. Record its golden with
`--update-golden`; see `library/tests/regression/README.md`.

## Customization hooks

| Need                                                   | Hook                                                                                                                          |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- |
| Check or translate the native command line             | Override `cli()`; call `super().cli()` for the plain passthrough                                                              |
| Map Studio settings to the model's own config          | `run()` and `config_schema()`                                                                                                 |
| Train in process (patch the trainer, read its tracker) | Plain Python `train(ctx, ...)` calling `ctx.progress(...)` and `ctx.raise_if_cancelled(...)`                                  |
| Same worker for `pai train` and Studio                 | `run_cli(env, argv, entrypoint=_WORKER)`: `ctx.hosted` is false and the worker gets the terminal foreground                   |
| Structured export / schema / rollout jobs in a worker  | `run_job(env, entrypoint, "export_openvino", kwargs={...})` returns any JSON/NumPy dict directly                              |
| Different dependencies per policy family               | `policy_envs` mapping policy names to `Environment`s                                                                          |
| Patched framework or extra export formats              | `Enablement(env=Environment(source=GitProject(..., patches=...), profiles={...}), provides={"*": {"export": ("openvino",)}})` |
| Environment variables or a user-managed interpreter    | `extra_env=`, `interpreter=` on `run_worker`, `run_job`, and `run_cli`                                                        |
