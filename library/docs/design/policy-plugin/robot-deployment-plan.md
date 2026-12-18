# Policy Plugin Robot Deployment Execution Plan

> **Status (`2026-12-17`):** Tier 1 / Phase 1 software work (`WP1`–`WP4` and `WP5a`) is **merged** (`openvinotoolkit/physicalai#547`, Studio `#1608`, `#1626`), and GR00T (`#1560`) is merged on `feat/policy-plugins`. Remaining work is tracked live on GitHub (`pai-board`): hardware & Intel accelerator readiness in [#1649](https://github.com/open-edge-platform/physical-ai-studio/issues/1649), GR00T onboarding in [#1197](https://github.com/open-edge-platform/physical-ai-studio/issues/1197), policy validation in [#1535](https://github.com/open-edge-platform/physical-ai-studio/issues/1535), and Studio App integration (`T2.1`–`T2.3`) under [#1500](https://github.com/open-edge-platform/physical-ai-studio/issues/1500) / [#1349](https://github.com/open-edge-platform/physical-ai-studio/issues/1349). See [lerobot-plugin-and-validation-handover.md](./lerobot-plugin-and-validation-handover.md) for current details.

Execution plan for deploying policy-plugin exports (`lerobot`, `gr00t`, `starvla`, and future plugins) onto physical and simulated robots through `physicalai.runtime.RobotRuntime` first, and Physical AI Studio's application second — while maintaining **verified closed-loop behavioral parity** with each upstream framework's official deployment route.

Related design documents and PRs:

- [LeRobot E2E Validation & Enablement Plan](./lerobot-e2e-validation-plan.md) — prerequisite training parity, EMA/PEFT checkpoints, Studio Gyms & `Benchmark` parity, and CLI pipeline (`V0`, `E1`–`E6`, `V1`)
- [LeRobot Plugin & Validation Handover](./lerobot-plugin-and-validation-handover.md) — current state, workarounds, and handover guide
- [Policy Integration Experience](./policy-integration-experience.md)
- [ADR 0004 — Official checkpoints and Runtime inference adapters](./0004-official-checkpoints-and-runtime-inference.md)
- [Consolidating `InferenceModel`, `Execution`, and `PolicySource` for `inferencekit`](../inference-architecture-consolidation.md)
- Studio PRs (merged on `feat/policy-plugins`): `#1557` (`physicalai.isolate.Worker`), `#1558` (LeRobot 29 policies), `#1559` (LeRobot direct OpenVINO Tier-3 + ExecuTorch OpenVINO Tier-2), `#1560` (Isaac-GR00T N1.7), `#1608` (`WP2`–`WP4` manifest/adapters/Zenoh contracts), `#1626` (`WP5a` Runtime parity + MuJoCo smoke); `#1561` (StarVLA, closed)
- Runtime repo: [`openvinotoolkit/physicalai`](https://github.com/openvinotoolkit/physicalai) (`#506` [merged], `#511` [merged], `#544` [merged], `#547` [`WP1`, merged], `#510` [open], `#512` / PR `#542` [open, review-blocked], `#551` [open])

---

## 1. Problem Statement & Core Principles

PRs `#1558`–`#1561` validated training, export, and standalone inference through `InferenceModel`. However, running `InferenceModel.select_action(obs)` in a script does not guarantee end-to-end robot deployment. Real robot execution runs through two higher-level layers:

1. **Physical AI Runtime (`openvinotoolkit/physicalai`):** `RobotRuntime` + `PolicySource` + `SyncExecution` / `AsyncExecution` / `RTCExecution` + `ChunkedActionQueue` / `LerpSmoother` + `SharedRobot` / `SharedCamera`, invoked via `physicalai run --config runtime.yaml` (with local `InferenceModel` or offboard `physicalai inference serve` + `RemoteInferenceModel`).
2. **Physical AI Studio Application (`application/backend` + `application/ui`):** `RuntimeSession` (`RobotWorker`, `CameraWorker`, shared-memory `Store`, `ModelWorker`, and `ModelControl` reusing `PolicySource`), plus portable `runtime.yaml` zip export via `services/runtime_export.py`.

### Governing Principles

1. **`RobotRuntime` is the canonical deployment engine across all policy plugins.**
   Every plugin deploys through the same `InferenceModel` / `RemoteInferenceModel` → `PolicySource` → `RobotRuntime` contract so hardware drivers, camera capture, safety callbacks, telemetry, and portable YAML configs are built once (`N + M`, not `N × M`).
2. **Supporting both the upstream framework's official deployment route and `RobotRuntime` is essential for behavioral parity.**
   Single-step tensor parity (`InferenceModel` vs. PyTorch) is necessary but not sufficient for real robots. Closed-loop behavior depends on observation assembly, camera ordering, RGB/dtype scaling, observation history, `n_action_steps`, queue refill timing, smoothing/interpolation, and episode `reset()`. Keeping upstream deployment compatibility (`lerobot-rollout`, GR00T eval/server, StarVLA `[serve]`) provides a **closed-loop golden reference oracle** to verify exact behavioral equivalence and rapidly isolate policy issues vs. runtime-loop issues on physical hardware.
3. **Two-tier execution order: `openvinotoolkit/physicalai` first, Studio application second.**
   - **Tier 1 (Priority 1):** Complete and prove standalone robot deployment and closed-loop parity in `openvinotoolkit/physicalai` + `plugins/policies/*` (`physicalai run` and `physicalai inference serve`). Within Tier 1, execute **Phase 1 (Runtime contracts + LeRobot plugin)** first since LeRobot (`#1558`, `#1559`) is merged on `feat/policy-plugins`, then onboard **Phase 2 (GR00T / StarVLA)** onto the same Runtime contracts once merged.
   - **Tier 2 (Priority 2):** Wire policy plugins into Studio's `application/backend` and `application/ui` end-to-end (training, model registry, export — **not available today**), then connect them to Studio's `RuntimeSession` and portable `runtime.yaml` export.
4. **Strict backward compatibility and zero regression on existing first-party policies.**
   - All `Manifest` / `ModelSpec` additions in `openvinotoolkit/physicalai` must be **additive and optional** (`default=None`, omitted on save via `exclude_defaults=True`) so existing exported packages remain byte-compatible.
   - Existing first-party policies (`ACT`, `SmolVLA`, `Pi0.5`, `XR0`, `RLDX1`, `MolmoAct2`, `Diffusion`, etc.) must require **zero** changes and continue passing their existing export, inference, and runtime test suites unchanged.
   - Startup input validation (`InferenceModel.validate_inputs()`) must respect the **preprocessor boundary**: first-party manifests declare post-preprocessor `input_features` (e.g., `float32` CHW `(3, H, W)` images, `task_index`, or RTC inputs), whereas `PolicySource` supplies raw `uint8` HWC frames and `task` strings before preprocessors run.
   - Existing LeRobot APIs (`LeRobotEngine.export()`, `InferenceModel(pkg).select_action(obs)`, and dual compatibility with `lerobot-rollout`) must continue to work unchanged.

---

## 2. Code-Level Gap Audit (Why `InferenceModel` Alone Isn't Ready for `RobotRuntime` / Studio)

| #      | Gap                                                                              | Affected Components                                                                                         | Impact Today                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------ | -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **G1** | **Empty `input_features` / `output_features` / `chunk_size` in `manifest.json`** | `plugins/policies/.../engine/packaging.py`; `physicalai/inference/{manifest,model}.py`                      | Shapes and camera names live only in plugin-private JSON. Studio's `runtime_session/model.py:model_inputs()` rejects empty `input_features`; `_order_cameras()`, `InferenceModel.chunk_size`, `InferenceServer` metadata, and `#512` startup validation also depend on `manifest.json`. Because `SinglePass` takes no constructor args, `chunk_size` needs an optional `ModelSpec.chunk_size` field rather than `runner` args.                                                               |
| **G2** | **Single-camera observation key mismatch**                                       | `physicalai/runtime/action_sources/policy.py` vs. `plugins/policies/lerobot/.../runtime/{native,bundle}.py` | With 1 camera, `PolicySource` sends bare `{"images": ndarray}`. GR00T and StarVLA handle this via `extract_images(..., default_camera=...)`, but both LeRobot adapters drop bare `images: ndarray` and raise `KeyError`. `LeRobotRuntimeAdapter` must also inspect `config.image_features` during `load()` to resolve the sole visual key.                                                                                                                                                   |
| **G3** | **Chunking, history & carry ownership mismatch**                                 | `LeRobotRuntimeAdapter.predict()`, `LeRobotBundleAdapter.predict()`, `RemoteInferenceModel`                 | `LeRobotRuntimeAdapter` calls 1-step `select_action()`, which also manages `n_obs_steps > 1` queues, ACT temporal ensembling, `n_action_steps`, and 2D postprocessors — so `predict_action_chunk()` cannot be swapped blindly across all 29 policies. History/carry `.lerobot-bundle` exports return `(1, 1, action_dim)`, and delegating history to `PolicySource.ObservationHistory` currently breaks `RemoteInferenceModel` (no `observation_history` or `ObservationWindow` wire codec). |
| **G4** | **Deployment footprint (in-process native vs. Tier 2 vs. Tier 3)**               | `gr00t`, `starvla` native, `lerobot` (`native` in-process + `executorch_openvino` Tier 2)                   | `executorch_openvino`, `gr00t`, and `starvla` native spawn `isolate.Worker` venvs, while native `.lerobot` imports `torch` + `lerobot` in-process via `[native]`. Thin robot SBCs cannot host these locally and must use offboard GPU serving (`physicalai inference serve` → `RemoteInferenceModel`).                                                                                                                                                                                       |
| **G5** | **Runtime CLI, serve cleanup & Studio app plumbing**                             | `physicalai/cli/inference.py`; `application/backend/src/{schemas/job.py,services/,workers/model_worker.py}` | `physicalai inference serve --backend` restricts choices to `("auto", "openvino", "onnx")`, and `_serve()` omits `model.close()` in `finally:` (leaking Tier-2 workers on exit). Studio does not yet wire `Engine` plugins (`ExportBackend` is hardcoded) and `ModelWorker.lifecycle()` also omits `model.close()`.                                                                                                                                                                          |

---

## 3. Deployment Strategy: Generic vs. Framework-Specific

### 3.1 Deployment Topologies (All Plugins)

Every plugin package should map cleanly onto one of three `RobotRuntime` topologies without changing robot drivers or control-loop code:

| Topology                                                       | Where Inference Runs                                                                                                                   | Robot Host Dependencies                                                                     | Applicable Plugin Backends                                                                                      |
| -------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| **A. On-device Tier 3 (in-process)**                           | Inside `RobotRuntime` process (Intel CPU / Arc iGPU / NPU)                                                                             | `physicalai` + `openvino` + `numpy` + lightweight plugin (**zero `torch`, zero `isolate`**) | LeRobot `openvino` (`.lerobot-bundle`), StarVLA `starvla_openvino` (`.starvla_ov`), _(future: Tier-3 GR00T OV)_ |
| **B. On-device Tier 2 (isolated worker) / native workstation** | Local `physicalai.isolate.Worker` subprocess (or in-process `[native]` env on a GPU workstation)                                       | `physicalai` + `uv` + locked plugin env (or `[native]` + `torch` for native `.lerobot`)     | LeRobot `executorch_openvino` (Tier 2) / `native` (in-process), GR00T (`native` / `openvino`), StarVLA `native` |
| **C. Offboard GPU Server + Thin Robot Client**                 | GPU workstation runs `physicalai inference serve --export-dir <pkg>` over Zenoh; robot runs `RobotRuntime` with `RemoteInferenceModel` | `physicalai` only (**zero ML / plugin / `torch` / `uv` deps on robot**)                     | **All plugins** — primary path for heavy CUDA VLAs (GR00T 3B, StarVLA Qwen3-VL, LeRobot native VLAs)            |

### 3.2 Framework-Specific Strategy & Official-Route Interop

| Framework                         | Official Upstream Route                                                         | Role in Our Plan                                                                                                           | Interop & Parity Approach                                                                                                                                                                                                                                                                                                                                                          |
| --------------------------------- | ------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **LeRobot** (`#1558`, `#1559`)    | `lerobot-rollout` (`--policy.path=...` or `--bundle.path=...`)                  | **Both: `RobotRuntime` primary + `lerobot-rollout` dual-compatible**                                                       | Preserve unmodified `pretrained_model/` and `<policy>.lerobot-bundle/` inside Runtime packages so the exact same artifact runs in both `RobotRuntime` and `lerobot-rollout`. Use `lerobot-rollout` as the closed-loop parity oracle and keep it available for upstream-only workflows (`--strategy.type=dagger`, `sentry`, `highlight`, native LeRobot RTC, `--interactive=true`). |
| **Isaac-GR00T** (`#1560`)         | ZMQ `RobotInferenceServer` + `Gr00tRobotInferenceClient` (`gr00t.eval.service`) | **`RobotRuntime` primary** (local or Zenoh `RemoteInferenceModel`); optional ZMQ bridge only for external sim/eval clients | Use upstream GR00T eval/inference scripts as the closed-loop parity reference (LIBERO + SO-101 embodiment). Do not replace `RobotRuntime` with ZMQ for real robots; use Runtime's Zenoh `InferenceServer` + `RemoteInferenceModel` instead. Track Tier-3 pure-OpenVINO promotion as a follow-up to remove the Python 3.10 `isolate.Worker` requirement on OpenVINO edge devices.   |
| **StarVLA** (`#1561`)             | WebSocket/msgpack model server (`deployment/model_server`)                      | **`RobotRuntime` primary** + keep existing `[serve]` extra strictly for upstream benchmark clients                         | StarVLA has no robot driver layer. Keep `physicalai_starvla_policy_plugin.serve` (wrapping `InferenceModel`) as the parity oracle against LIBERO/SimplerEnv clients while deploying robots via Tier-3 `.starvla_ov` or offboard Tier-2 `.starvla` in `RobotRuntime`.                                                                                                               |
| **Future plugins** (`rldx`, etc.) | Framework-dependent                                                             | **Generic rule:** Always target `RobotRuntime` via `InferenceModel`; never duplicate robot loops                           | Keep native artifacts intact when cheap for upstream CLI interop; expose any framework RPC protocol only as an optional thin wrapper around `InferenceModel` for external eval harnesses.                                                                                                                                                                                          |

### 3.3 Achieving Exact 1:1 Behavioral Parity (`Parity Mode` vs. `Enhanced Mode`)

Even with identical model outputs, `RobotRuntime` and upstream loops such as `lerobot-rollout` use **different control-loop defaults**. Parity validation must compare apples-to-apples in **Parity Mode** first, then measure runtime enhancements separately:

| Control-Loop Setting            | `lerobot-rollout` (Sync Default)    | `RobotRuntime` / `PolicySource` Default                                                           | `RobotRuntime` **Parity Mode**                                                                                                                          |
| ------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Queue refill threshold          | Drain entire chunk (`0.0`)          | `SyncExecution(request_threshold=0.5)`                                                            | `SyncExecution(request_threshold=0.0)`                                                                                                                  |
| Chunk-seam smoothing            | None                                | `ChunkedActionQueue(smoother=LerpSmoother(5))`                                                    | `ChunkedActionQueue(smoother=None)` (`ReplaceSmoother`)                                                                                                 |
| Sub-cycle interpolation         | None (1 command per cycle at `fps`) | `LinearInterpolator(multiplier=1)` (1 command/cycle; `interpolator=None` constructs this default) | `LinearInterpolator(multiplier=1)` (explicit; no substeps)                                                                                              |
| Effective action horizon        | Policy `n_action_steps`             | Full chunk unless trimmed                                                                         | Export `ActionChunkTrimmer(n_action_steps=...)` (bundles) or slice to `n_action_steps` (native)                                                         |
| Queue ownership                 | Inside `policy.select_action()`     | Inside `PolicySource` (`ChunkedActionQueue`)                                                      | Stateless chunking policies return full chunks via `predict_action_chunk()`; history/temporal-ensemble/carry policies stay `chunk_size=1` sync stepping |
| Remote image codec (Topology C) | N/A (local)                         | `RemoteInferenceModel(image_codec="jpeg")` (lossy)                                                | `RemoteInferenceModel(image_codec="raw")` (lossless)                                                                                                    |
| RNG / precision                 | Seeded noise / optional AMP         | Seeded adapter (`seed=...`)                                                                       | Match seed + precision                                                                                                                                  |

Once 1:1 closed-loop equivalence is proven in **Parity Mode**, enabling `AsyncExecution`, `LerpSmoother`, and `LinearInterpolator` becomes an explicit, measurable improvement for smooth real-robot motion.

---

## 4. Tier 1 Execution Plan — `openvinotoolkit/physicalai` & Plugin Runtime Adapters (Priority 1)

**Objective:** Deploy policy-plugin exports headlessly on robots via `physicalai run --config runtime.yaml` (local Tier 3, local Tier 2, or remote `RemoteInferenceModel`) with proven closed-loop behavioral parity against each framework's official deployment route — with **zero dependency on Studio's GUI/backend** and **zero regression on existing first-party policies**.

**Phasing within Tier 1:**

- **Phase 1 (Immediate Scope — WP1 through WP5):** `openvinotoolkit/physicalai` generic Runtime contracts + `plugins/policies/lerobot` (already merged on `feat/policy-plugins` via `#1558` and `#1559`).
- **Phase 2 (Follow-on Plugins):** Apply the exact same WP2–WP5 pattern to `plugins/policies/gr00t` (pending `#1560` merge) and `plugins/policies/starvla` (pending re-scope/re-open of `#1561`).

### WP1 — Runtime Contract Fixes (`openvinotoolkit/physicalai`) _(covers T1.1 / T1.3 runtime side)_

- **Repos / Files:**
  - `openvinotoolkit/physicalai`: `src/physicalai/inference/manifest.py`, `src/physicalai/inference/model.py`, `src/physicalai/runtime/action_sources/policy.py`, `src/physicalai/cli/inference.py`, `tests/unit/{inference,runtime}/`.
- **Work:**
  - **Additive `ModelSpec.chunk_size`:** Add optional `chunk_size: int | None = Field(default=None, ge=1, strict=True)` to `ModelSpec` (omitted when `None` via `exclude_defaults=True` so existing manifests stay byte-identical). Update `InferenceModel.chunk_size` precedence to: `manifest.model.chunk_size` → existing `manifest.model.runner` `init_args`/`flat_params` → `1`. Do **not** pass `chunk_size` into `SinglePass` (which takes no constructor args).
  - **Dynamic `--backend` in `physicalai inference serve`:** Remove hardcoded `choices=("auto", "openvino", "onnx")` in `cli/inference.py` and validate against `{"auto", *adapter_registry.names()}` after adapter entry-point discovery.
  - **Clean adapter shutdown on serve exit:** Call `model.close()` inside `finally:` in `cli/inference.py:_serve()` after `server.stop()` so Tier-2 `isolate.Worker` subprocesses never leak on `SIGINT`/`SIGTERM`.
  - **First-party-safe startup validation (`InferenceModel.validate_inputs(obs)`, per `physicalai#512` part 1):**
    - No-op when `not self.input_features` (and safe no-op on `RemoteInferenceModel` when no local manifest features are present).
    - Validate `STATE` presence and last dimension (handling 1D `(D,)`, 2D `(1, D)`, and `ObservationWindow` tuples).
    - Validate `VISUAL` camera keys (explicitly accepting bare `"images"` ndarray when the model declares exactly 1 `VISUAL` feature; otherwise requiring matching `images.<cam>` or nested `images[<cam>]`) and 3D/4D image rank.
    - **Respect the preprocessor boundary:** Do **not** reject raw `uint8` HWC frames when `input_features` declares post-preprocessor `float32` CHW, do **not** reject camera resolutions resized by preprocessors/adapters, and ignore preprocessor/RTC-synthesized `COMMON` / `LANGUAGE` / `RTC_INPUTS` keys (`task_index`, `noise`, etc.).
    - Invoke `self._model.validate_inputs(observation)` inside `PolicySource.warmup()` before commanding hardware.
  - **Optional queue flush on task switch:** Add `flush_queue: bool = False` (backward-compatible default) to `PolicySource.set_task()` so callers can opt into immediate action-queue clearing on `/subtask` transitions.
- **Acceptance Criteria:**
  - Full existing `openvinotoolkit/physicalai` test suite and all first-party policy export/inference flows pass with zero regressions.
  - `InferenceModel.chunk_size` reports accurate chunk size for `SinglePass` packages; `physicalai inference serve` accepts plugin backends and calls `model.close()` on exit.
  - Unit tests cover first-party-style manifests (CHW `float32` + `task_index` + `ObservationWindow`) alongside plugin-style manifests (1-cam bare `"images"`, 2-cam, bad state dim, missing camera).

### WP2 — LeRobot Manifest & Adapter Contract Fixes (`physical-ai-studio`, `plugins/policies/lerobot`) _(covers T1.1 / T1.2)_

- **Repos / Files:**
  - `physical-ai-studio`: `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/{engine/packaging.py,runtime/native.py,runtime/bundle.py}`, `plugins/policies/lerobot/tests/{test_packaging,test_runtime_native,test_runtime_bundle}.py`.
- **Work:**
  - **Populate `manifest.json` (`input_features`, `output_features`, `chunk_size`) with zero `torch`/`lerobot` import:**
    - **Native (`.lerobot`):** Parse `pretrained_model/config.json` (`input_features`, `output_features`, `n_action_steps`, `n_obs_steps`, `temporal_ensemble_coeff`) into `InferenceFeature` `ComponentSpec`s (`STATE` as `"state"`, `VISUAL` as `"images.<cam>"` or `"images"` in training camera order, `ACTION` as `"action"`), and set `ModelSpec.chunk_size` to the effective chunk size (`n_action_steps` for stateless chunking; `1` for history/temporal-ensemble/1-step policies).
    - **Bundle (`.lerobot-bundle`):** Derive `input_features`, `output_features`, and `chunk_size` from `export.json` + `test.safetensors` header (stripping leading tick axis when `history`/`carry`/`first_runs` is non-empty, adding `LANGUAGE` `"task"` when `task_tokens` is set, and setting `chunk_size=1` when `history` is non-empty or `min(bundle_chunk_len, n_action_steps)` otherwise).
    - Emit `ComponentSpec` (`class_path` + `init_args`) directly compatible with Studio's `runtime_session/model.py:model_inputs()`. Keep unmodified `pretrained_model/` and `<policy>.lerobot-bundle/` intact.
  - **Fix single-camera handling (G2) in both LeRobot adapters:**
    - `runtime/bundle.py`: Map bare `inputs["images"]` (`np.ndarray`) via `physicalai.inference.utils.extract_images(..., default_camera=...)` (plus handle `observation.image`) when `frame_shapes` has 1 visual key.
    - `runtime/native.py`: Inspect `config.image_features` during `load()` to record expected visual key(s) and map bare `inputs["images"]` when `len(image_features) == 1`.
  - **Fix chunking & stateful/history ownership safely (G3):**
    - **Native (`runtime/native.py`):** Detect chunking capability at `load()`:
      - _Stateless chunking policies_ (`n_obs_steps <= 1`, `temporal_ensemble_coeff is None`, `n_action_steps > 1`, callable `predict_action_chunk`, verified 3D postprocessor): call `predict_action_chunk()`, slice `[:, :n_action_steps, :]`, postprocess, return `(1, n_action_steps, action_dim)`. `InferenceModel.select_action()` remains backward-compatible (returns 1-D `(action_dim,)` via `InferenceModel._action_buffer`).
      - _History / temporal-ensemble / 1-step policies_ (`n_obs_steps > 1`, `temporal_ensemble_coeff` set, or `n_action_steps == 1`): keep `select_action()` returning `(1, 1, action_dim)` with manifest `chunk_size=1`.
    - **Bundle (`runtime/bundle.py`):**
      - _Stateless bundles (`has_history=False`):_ Return `(1, chunk_len, action_dim)` (trimmed by `ActionChunkTrimmer` when `n_action_steps` is set).
      - _History-bearing bundles (`has_history=True`):_ Keep internal history + `get_action()` returning `(1, 1, action_dim)` with manifest `chunk_size=1` in Phase 1 so **both** local and `RemoteInferenceModel` topologies work without requiring `ObservationWindow` over Zenoh. Guard/warn against overlapping `AsyncExecution` on `has_history` or `carry`/`first_runs` bundles.
- **Acceptance Criteria:**
  - `InferenceModel(pkg)` exposes populated `input_features`, `output_features`, and accurate `chunk_size` for `.lerobot` and `.lerobot-bundle`, and passes Studio's `model_inputs()` schema parser.
  - `InferenceModel._order_cameras()` reorders multi-camera observations consistently; both adapters pass 1-camera (`{"images": ndarray}`) and ≥2-camera tests.
  - Stateless chunking policies (ACT, SmolVLA, Pi0, Pi0.5, X-VLA) expose `chunk_size > 1` to `SyncExecution`/`AsyncExecution`; history/temporal-ensemble policies (Diffusion, VQ-BeT) continue working without regression.

### WP3 — Runtime Pin Bump, Remote Zenoh Serving & Config Templates (`physical-ai-studio`) _(covers T1.3 plugin side)_

- **Repos / Files:**
  - `physical-ai-studio`: `plugins/policies/lerobot/pyproject.toml`, `plugins/policies/lerobot/configs/{runtime_openvino_local.yaml,runtime_executorch_local.yaml,runtime_remote_client.yaml}`, `plugins/policies/lerobot/README.md`.
- **Work:**
  - Pin `physicalai` in `plugins/policies/lerobot/pyproject.toml` to the WP1 commit.
  - Validate `physicalai inference serve --name <id> --export-dir <pkg>` + `RemoteInferenceModel` inside `RobotRuntime` for `.lerobot` (native), `.lerobot-bundle` (Tier-3 OpenVINO), and `.lerobot-bundle` (Tier-2 ExecuTorch), including `reset()` propagation, `image_codec="raw"` vs `"jpeg"`, and 0 orphan worker processes on server shutdown.
  - Publish copy-pasteable `runtime.yaml` templates for Topologies A, B, and C.
- **Acceptance Criteria:**
  - A thin robot host with **only `physicalai` installed** (no `torch`, no plugin packages, no `uv`) runs `physicalai run --config runtime_remote_client.yaml` using `RemoteInferenceModel` end-to-end and shuts down cleanly.

### WP4 — Automated `RobotRuntime` + `PolicySource` Contract Test Suite (`physical-ai-studio`) _(covers T1.4)_

- **Repos / Files:**
  - `physical-ai-studio`: `plugins/policies/lerobot/tests/test_runtime_contract.py` (with reusable mock `Robot`/`Camera` harness structured for Phase 2 GR00T/StarVLA reuse).
- **Work:**
  - Execute exported packages through **`RobotRuntime` + `PolicySource`** (not just `InferenceModel` directly) using a mock `Robot` and synthetic `Camera`s:
    - 1-camera (`{"images": ndarray}`) and 2-camera (`{"images.cam_a": ..., "images.cam_b": ...}`, including reversed camera order);
    - `SyncExecution` (Parity Mode `request_threshold=0.0, smoother=None` and default `0.5` + `LerpSmoother`) and `AsyncExecution` (verifying `inference_count` and chunk overlap);
    - Multi-episode `PolicySource.reset()`;
    - `validate_inputs()` fail-fast check on mismatched state dim or missing camera before commanding the mock robot;
    - Clean `RobotRuntime.disconnect()` and `InferenceServer` shutdown asserting **0 orphan `isolate.Worker` processes**.
- **Acceptance Criteria:**
  - Fast CPU CI gate for LeRobot (native + Tier-3 OpenVINO + Tier-2 ExecuTorch); catches manifest, single-camera, chunking, validation, reset, and process-leak regressions automatically.

### WP5 — Closed-Loop Behavioral Parity Harness & Hardware Gate (`physical-ai-studio`) _(covers T1.5 / T1.6)_

- **Repos / Files:**
  - `physical-ai-studio`: `plugins/policies/lerobot/tests/integration/test_closed_loop_parity.py` (or shared harness under `library/tests/regression/`), plus parity results recorded in this document.
- **Work:**
  - Feed identical deterministic observation streams (recorded real-robot episodes and/or seeded MuJoCo env with fixed RNG seeds) through **both** `lerobot-rollout` (`--policy.path` and `--bundle.path`) and `RobotRuntime` in **Parity Mode** (`SyncExecution(request_threshold=0.0)`, `ChunkedActionQueue(smoother=None)`, `LinearInterpolator(multiplier=1)`, and `image_codec="raw"` for remote tests).
  - Cover at least one stateless chunking policy (e.g., ACT / SmolVLA) and one history-bearing policy (e.g., Diffusion), asserting step-by-step action equivalence across multiple chunks and across episode `reset()` boundaries (`max_abs_diff == 0.0` / `<= 1e-6` for deterministic same-backend replays; within bundle `export.json` `tolerance` for PyTorch vs. OpenVINO IR).
  - **Physical robot hardware gate (SO-101 / OpenArm):** Compare `lerobot-rollout` vs. `physicalai run --config runtime.yaml` (Parity Mode, then `AsyncExecution` + `LerpSmoother`) on Topology A (Tier-3 OpenVINO `.lerobot-bundle` on Intel Core Ultra / Arc iGPU) and Topology C (`RemoteInferenceModel` to CUDA workstation).
  - **Phase 2 & follow-up hardening (non-blocking for Phase 1):**
    - Onboard GR00T (`#1560`) and StarVLA (`#1561`) onto WP2–WP5 once merged, and verify closed-loop parity against GR00T eval (LIBERO + SO-101) and StarVLA `[serve]` (LIBERO/SimplerEnv).
    - Promote GR00T OpenVINO from Tier 2 (`isolate.Worker`) to **Tier 3** pure-OpenVINO.
    - Wire `ActionSafetyCallback` (finite checks, joint bounds, velocity limits — `physicalai#512` / `#502`) into default robot configs.
    - Evaluate `ObservationWindow` support over Zenoh (`RemoteInferenceModel`) and RTC (`RTCExecution`) support for flow-matching plugins.

---

## 5. Tier 2 Execution Plan — Studio Application (`application/backend` + `application/ui`) (Priority 2)

**Objective:** Bring Tier 1's proven policy plugins and `RobotRuntime` deployment flow into Studio's GUI and backend.

> **Important Prerequisite Scope:** Today, policy plugins (`physicalai.engine.Engine`: LeRobot, GR00T, StarVLA) exist only in `library/` and `plugins/policies/*` (CLI/Python API). They are **not yet wired into Studio's `application/backend` or `application/ui`** for end-to-end training, model management, or export. **T2.1 is therefore a substantial prerequisite effort** before plugins can run inside Studio's `RuntimeSession` (`T2.2`) or portable export (`T2.3`).

### T2.1 — Prerequisite: Wire Policy Plugins into Studio Application E2E (Training, Model Registry & Export)

- **Repos / Files:** `application/backend/src/{api,schemas,services,workers}/`, `application/ui/src/features/models/` & `routes/models/`.
- **Work:**
  - **Plugin & policy discovery:** Discover installed `physicalai.engine.Engine` plugins, their policies, training config schemas, and supported export backends dynamically (replacing hardcoded first-party policy lists and `schemas/job.py:ExportBackend`).
  - **Training execution (local & remote trainer):** Route plugin training jobs through `Engine.run()` via `physicalai.isolate.Worker` (`PAI1` progress streaming + cooperative cancellation), without importing plugin ML frameworks into the FastAPI backend process.
  - **Checkpoint & artifact storage (per ADR `0004`):** Persist official upstream checkpoints and plugin provenance (`plugin`, `framework`, `environment`, `available_backends`) without assuming Lightning's `model.ckpt` layout.
  - **Plugin export jobs:** Expose plugin `Engine.export()` options (e.g. OpenVINO/ExecuTorch/native, quantization `fp16`/`int8`/`int4`, `n_action_steps`, modality `IoSpec` derived from Studio's environment/dataset features) and update `Model.available_backends` + OpenAPI types (`npm run build:api`).
  - **UI training wizard & model details:** Allow selecting plugin frameworks/policies, configuring options, viewing plugin provenance/capabilities, and triggering plugin exports.
- **Acceptance Criteria:**
  - A user can record a dataset in Studio, train a LeRobot / GR00T / StarVLA model from the Studio UI, export a Runtime package, and see the exported backend(s) on the model card.

### T2.2 — Connect Plugin Exports to Studio `RuntimeSession` (`ProcessModel` / `ModelWorker` / `ModelControl`)

- **Repos / Files:** `application/backend/src/runtime_session/{model.py,controls/model.py}`, `application/backend/src/workers/model_worker.py`.
- **Work:**
  - **Manifest-driven loading:** Because Tier 1 (`WP2`) populates `manifest.model.input_features` in `ComponentSpec` (`init_args`) format, `runtime_session/model.py:model_inputs()` validates follower joint count and cameras and builds `ModelWorker.images` uniformly for plugin and first-party exports.
  - **Worker lifecycle, cleanup & env pre-warming:** Ensure `ModelWorker.lifecycle()` calls `InferenceModel.close()` in its `finally` path so Tier-2 `isolate.Worker` child processes never leak when unloading models, switching controls, or closing websockets. Pre-warm/provision Tier-2 `isolate.Worker` environments outside `ModelWorker` startup so a cold `uv sync` cannot trip `ModelWorker.ready_timeout_s = 300.0`.
  - **Device routing:** Map plugin backend device conventions (OpenVINO `CPU`/`GPU`/`AUTO` vs. PyTorch `cuda`/`cpu`/`auto`) cleanly through `/api/system/devices/inference`.
  - **Optional remote inference in Studio:** Allow `ModelWorker` / `ProcessModel` to attach to a remote `physicalai inference serve` endpoint (`RemoteInferenceModel`) when Studio runs on a machine without a discrete GPU for Tier-2 VLAs.
- **Acceptance Criteria:**
  - Live inference in Studio's workspace drives a connected robot (or MuJoCo twin) using exported LeRobot, GR00T, and StarVLA packages, with clean load/unload and zero orphan processes.

### T2.3 — Portable `RobotRuntime` Export from Studio (`services/runtime_export.py`)

- **Repos / Files:** `application/backend/src/services/runtime_export.py`, `application/backend/src/services/model_download_service.py`, `application/backend/src/api/models.py`.
- **Work:**
  - Update `policy_source_fragment()` and download endpoints to accept plugin backends and emit `backend: "auto"` (or the manifest's registered backend) into `runtime.yaml`.
  - Support generating **both** local `InferenceModel` and offboard `RemoteInferenceModel` `runtime.yaml` recipes (with matching `physicalai inference serve` + `physicalai run` instructions and plugin install requirements in the bundle `README.md`).
  - Optionally expose a `Parity Mode` (`request_threshold=0.0`, no smoother/interpolator) vs. `Smoothed Async` preset in `ExecutionConfig` that round-trips identically between Studio `ModelControl` and exported `runtime.yaml`.
- **Acceptance Criteria:**
  - Downloading a plugin model bundle from Studio and running `physicalai run --config runtime.yaml` on a robot host works out of the box (after replacing any `CHANGE_ME` device paths) and matches Studio's `ModelControl` behavior.

---

## 6. Sequencing & Exit Criteria

```text
Tier 1 / Phase 1 — openvinotoolkit/physicalai + plugins/policies/lerobot  (Priority 1)
  [WP1: Runtime contracts]  (openvinotoolkit/physicalai: chunk_size, serve, validate_inputs)
            │
            ▼
  [WP2: LeRobot manifest + adapter fixes]  (features, 1-cam, chunking/history)
            │
            ▼
  [WP3: Runtime pin bump + Remote Zenoh serving + runtime.yaml templates]
            │
            ▼
  [WP4: RobotRuntime + PolicySource CI contract test suite]
            │
            ▼
  [WP5: Closed-loop parity harness (lerobot-rollout vs RobotRuntime) + HW gate]
            │
            ▼
Tier 1 / Phase 2 — Onboard GR00T (#1560) & StarVLA (#1561) onto WP2–WP5 once merged
            │
══════════════════════════════════════════╪══════════════════════════════════
Tier 2 / Phase 3 — Studio Application (application/backend + application/ui) (Priority 2)
            ▼
  [T2.1 Prerequisite: Wire plugins into Studio E2E]
  (discovery, training jobs, checkpoints, export, UI)
            │
            ▼
  [T2.2 RuntimeSession]  +  [T2.3 Portable runtime.yaml]
```

### Exit Criteria

- **Tier 1 / Phase 1 Done (Runtime + LeRobot):**
  - Existing first-party policies (`ACT`, `SmolVLA`, `Pi0.5`, `XR0`, `RLDX1`, `MolmoAct2`, etc.) pass existing export, inference, and runtime tests with **zero regressions**.
  - LeRobot `.lerobot` and `.lerobot-bundle` (Tier-3 OpenVINO + Tier-2 ExecuTorch) emit complete `manifest.json` features + `chunk_size` and pass the `RobotRuntime` + `PolicySource` contract suite (1-cam & multi-cam, sync & async, validation, reset & clean worker teardown).
  - Closed-loop parity is verified against `lerobot-rollout` in Parity Mode (including `image_codec="raw"` over `RemoteInferenceModel`).
  - At least one full end-to-end physical robot rollout succeeds via `physicalai run --config runtime.yaml` (both local Tier-3 OpenVINO and remote Zenoh `RemoteInferenceModel`).
- **Tier 1 / Phase 2 Done (GR00T & StarVLA):**
  - GR00T and StarVLA emit complete `manifest.json` features, pass the shared `RobotRuntime` contract suite, and verify closed-loop parity against GR00T eval and StarVLA `[serve]`.
- **Tier 2 / Phase 3 Done (Studio Application):**
  - Policy plugins are wired end-to-end into Studio's backend and UI (train → export → live inference in `RuntimeSession` with clean `model.close()` & pre-warmed envs → download portable `runtime.yaml` zip → run via `physicalai run`).
