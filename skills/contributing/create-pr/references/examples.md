# PR Description Examples

Use these to calibrate length, diagram density, and what belongs in `## Verification & Regressions`. Adapt headings and depth to the PR; delete any section that adds no signal.

## Example 1: Small fix (CI is sufficient)

Notice: no architecture diagram, no `## Verification & Regressions` (covered by unit tests in CI), no file list.

````markdown
## Goal

Reject swapped leader/follower robot roles before constructing a runtime environment so invalid configs fail fast with a validation error instead of timing out during serial open. Fixes #1628.

## Concept

```python
# Before: role mismatch only surfaced later inside driver.connect()
env = build_runtime_env(leader=follower_cfg, follower=leader_cfg)

# After: validated at schema boundary before hardware initialization
validate_robot_roles(leader_cfg, follower_cfg)  # raises ValueError on mismatch
```
````

## Example 2: Feature or architecture change (with non-CI hardware evidence)

Notice: ASCII ownership diagram, concise API/pseudocode contract, non-CI parity metrics plus explicit untested gaps, and zero CI pass/fail table.

````markdown
## Goal

Let each ML framework keep its native training API and locked dependencies while sharing Engine discovery, `pai` CLI routing, and Runtime packaging. This is a proof of concept for extension; optimized export enablements and Studio UI wiring are out of scope.

Design doc: `library/docs/explanation/policy/engine-and-frameworks.md`.

## Concept

### Architecture

```text
Python API                  pai CLI                     Studio (follow-up)
    │                           │                        consumes schema/capabilities
    └──────────────┬────────────┴────────────────────────┘
                   ▼
             Engine registry (`physicalai.engines`)
               ├── Trainer (Engine, Lightning.Trainer)     first-party, in-process
               ├── LeRobotEngine                           native config/CLI, locked worker
               └── Future framework plugins                tailored APIs
                               │
                    Engine metadata + Runtime isolate
                               ▼
                  native checkpoint / Runtime package
                               ▼
       Runtime InferenceModel ◄── plugin RuntimeAdapter (owns pre/post)
```

### Contract

```python
# First-party stays unchanged (subclasses Lightning Trainer directly)
trainer = Engine.create("physicalai", max_epochs=10, accelerator="gpu")
trainer.fit(ACT(), datamodule=data)

# External framework runs inside its locked worker env with native config
engine = Engine.create("lerobot")
run = engine.train(lerobot_train_config)
package = engine.export(run, "exports/act")
model = Engine.load(package)  # Runtime InferenceModel
```

- `Engine.get(name)` returns the engine **class**; `Engine.create(name, **opts)` constructs it.
- Engines never import Studio; plugins expose neutral metadata (policies, schemas, capabilities).
- Worker accelerator extras (`cpu`, `cuda`, `xpu`) derive from the framework's native device flag rather than the host torch build.

## Verification & Regressions

Opt-in GPU checks run on RTX A6000 (LeRobot `0.6.1`, PyTorch `2.11.0+cu128`, not executed in GitHub CI):

- **Training parity (ACT / PushT, 5 steps, `cudnn_deterministic=True`)**: native vs. Engine losses and final weights matched (`rtol=1e-6`, `atol=1e-7`). Under default nondeterministic cuDNN, cross-process max loss delta was `0.0021`.
- **Runtime inference parity (pretrained ACT & Diffusion, CUDA, 3 obs + reset/replay)**: max action delta `0.0` for both policies.

**Not verified in this PR:**

- XPU worker provisioning and training (no XPU host run).
- `Trainer.export()` → `InferenceModel` end-to-end path.

## Follow-ups

- Depends on `physicalai` Runtime isolate PR (#8).
- Wire Studio catalog/UI/job submission to consume `Engine.policies()`, `config_schema()`, and `capabilities()`.
````
