# Policy Plugin Robot Deployment Execution Plan

Execution plan for deploying policy-plugin exports (`lerobot`, `gr00t`, `starvla`, and future plugins) onto physical and simulated robots through `physicalai.runtime.RobotRuntime` first, and Physical AI Studio's application second — while maintaining **verified closed-loop behavioral parity** with each upstream framework's official deployment route.

Related design documents and PRs:

- [Policy Integration Experience](./policy-integration-experience.md)
- [ADR 0004 — Official checkpoints and Runtime inference adapters](./0004-official-checkpoints-and-runtime-inference.md)
- [Consolidating `InferenceModel`, `Execution`, and `PolicySource` for `inferencekit`](../inference-architecture-consolidation.md)
- Studio PRs: `#1557` (`physicalai.isolate.Worker`), `#1558` (LeRobot 29 policies), `#1559` (LeRobot direct OpenVINO Tier-3 + ExecuTorch OpenVINO Tier-2), `#1560` (Isaac-GR00T N1.7), `#1561` (StarVLA multi-GPU + Tier-3 OpenVINO)
- Runtime repo: [`openvinotoolkit/physicalai`](https://github.com/openvinotoolkit/physicalai) (`RobotRuntime`, `PolicySource`, `InferenceModel`, `RemoteInferenceModel`, `physicalai#506`, `#510`, `#512`)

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
   - **Tier 1 (Priority 1):** Complete and prove standalone robot deployment and closed-loop parity in `openvinotoolkit/physicalai` + `plugins/policies/*` (`physicalai run` and `physicalai inference serve`).
   - **Tier 2 (Priority 2):** Wire policy plugins into Studio's `application/backend` and `application/ui` end-to-end (training, model registry, export — **not available today**), then connect them to Studio's `RuntimeSession` and portable `runtime.yaml` export.

---

## 2. Code-Level Gap Audit (Why `InferenceModel` Alone Isn't Ready for `RobotRuntime` / Studio)

| # | Gap | Affected Components | Impact Today |
| --- | --- | --- | --- |
| **G1** | **Empty `input_features` / `output_features` / `chunk_size` in `manifest.json`** | `plugins/policies/{lerobot,gr00t,starvla}/.../engine/packaging.py` | Shapes and camera names live only in plugin-private `export.json` / `package.json`. Studio's `runtime_session/model.py:model_inputs()` sees `state_size=0` and `images={}` and rejects every plugin export. `InferenceModel._order_cameras()`, `InferenceModel.chunk_size`, and startup input validation (`physicalai#512`) also depend on `manifest.json`. |
| **G2** | **Single-camera observation key mismatch** | `physicalai/runtime/action_sources/policy.py:_to_model_input()` vs. `plugins/policies/lerobot/.../runtime/{native,bundle}.py` | With 1 camera, `PolicySource` sends `{"images": ndarray}` (not `images.<cam>` and not a dict). GR00T and StarVLA handle this via `physicalai.inference.utils.extract_images(..., default_camera=...)`, but both LeRobot adapters drop bare `images: ndarray` and fail with `KeyError` on any 1-camera robot. |
| **G3** | **Chunking & history ownership mismatch** | `LeRobotRuntimeAdapter.predict()`, history-bearing `LeRobotBundleAdapter.predict()` | `LeRobotRuntimeAdapter` calls `policy.select_action()` (returning `(1, action_dim)` with a hidden internal queue) instead of `predict_action_chunk()`. History-bearing `.lerobot-bundle` exports (`Diffusion`, `VQ-BeT`, `LingBot-VA`, `Multi-Task DiT`) also return `(1, 1, action_dim)`. Under `PolicySource`, `chunk_size == 1` breaks `AsyncExecution` overlap and causes `LerpSmoother` to re-blend every tick. |
| **G4** | **Deployment footprint (Tier 2 vs. Tier 3 on robot hardware)** | `gr00t` (native + OV), `starvla` (native), `lerobot` (native + `executorch_openvino`) | Tier-2 adapters spawn `physicalai.isolate.Worker` venvs (often requiring CUDA or Python 3.10). Thin robot SBCs cannot host these locally and must use offboard GPU serving (`physicalai inference serve` → `RemoteInferenceModel`). |
| **G5** | **Runtime CLI & Studio app plumbing** | `physicalai/cli/inference.py`; `application/backend/src/schemas/job.py`, `services/training_backends/`, `services/runtime_export.py` | `physicalai inference serve --backend` restricts choices to `("auto", "openvino", "onnx")`. Studio's application does not yet wire `physicalai.engine.Engine` plugins for training, export, or backend discovery (`ExportBackend` is hardcoded to `onnx \| openvino \| torch \| executorch`). |

---

## 3. Deployment Strategy: Generic vs. Framework-Specific

### 3.1 Deployment Topologies (All Plugins)

Every plugin package should map cleanly onto one of three `RobotRuntime` topologies without changing robot drivers or control-loop code:

| Topology | Where Inference Runs | Robot Host Dependencies | Applicable Plugin Backends |
| --- | --- | --- | --- |
| **A. On-device Tier 3 (in-process)** | Inside `RobotRuntime` process (Intel CPU / Arc iGPU / NPU) | `physicalai` + `openvino` + `numpy` + lightweight plugin (**zero `torch`, zero `isolate`**) | LeRobot `openvino` (`.lerobot-bundle`), StarVLA `starvla_openvino` (`.starvla_ov`), *(future: Tier-3 GR00T OV)* |
| **B. On-device Tier 2 (isolated worker)** | Local `physicalai.isolate.Worker` subprocess on robot/edge workstation | `physicalai` + `uv` + locked plugin env (+ CUDA if native) | LeRobot `executorch_openvino`, GR00T (`native` / `openvino`), StarVLA `native` |
| **C. Offboard GPU Server + Thin Robot Client** | GPU workstation runs `physicalai inference serve --export-dir <pkg>` over Zenoh; robot runs `RobotRuntime` with `RemoteInferenceModel` | `physicalai` only (**zero ML / plugin / `torch` / `uv` deps on robot**) | **All plugins** — primary path for heavy CUDA VLAs (GR00T 3B, StarVLA Qwen3-VL, LeRobot native VLAs) |

### 3.2 Framework-Specific Strategy & Official-Route Interop

| Framework | Official Upstream Route | Role in Our Plan | Interop & Parity Approach |
| --- | --- | --- | --- |
| **LeRobot** (`#1558`, `#1559`) | `lerobot-rollout` (`--policy.path=...` or `--bundle.path=...`) | **Both: `RobotRuntime` primary + `lerobot-rollout` dual-compatible** | Preserve unmodified `pretrained_model/` and `<policy>.lerobot-bundle/` inside Runtime packages so the exact same artifact runs in both `RobotRuntime` and `lerobot-rollout`. Use `lerobot-rollout` as the closed-loop parity oracle and keep it available for upstream-only workflows (`--strategy.type=dagger`, `sentry`, `highlight`, native LeRobot RTC, `--interactive=true`). |
| **Isaac-GR00T** (`#1560`) | ZMQ `RobotInferenceServer` + `Gr00tRobotInferenceClient` (`gr00t.eval.service`) | **`RobotRuntime` primary** (local or Zenoh `RemoteInferenceModel`); optional ZMQ bridge only for external sim/eval clients | Use upstream GR00T eval/inference scripts as the closed-loop parity reference (LIBERO + SO-101 embodiment). Do not replace `RobotRuntime` with ZMQ for real robots; use Runtime's Zenoh `InferenceServer` + `RemoteInferenceModel` instead. Track Tier-3 pure-OpenVINO promotion as a follow-up to remove the Python 3.10 `isolate.Worker` requirement on OpenVINO edge devices. |
| **StarVLA** (`#1561`) | WebSocket/msgpack model server (`deployment/model_server`) | **`RobotRuntime` primary** + keep existing `[serve]` extra strictly for upstream benchmark clients | StarVLA has no robot driver layer. Keep `physicalai_starvla_policy_plugin.serve` (wrapping `InferenceModel`) as the parity oracle against LIBERO/SimplerEnv clients while deploying robots via Tier-3 `.starvla_ov` or offboard Tier-2 `.starvla` in `RobotRuntime`. |
| **Future plugins** (`rldx`, etc.) | Framework-dependent | **Generic rule:** Always target `RobotRuntime` via `InferenceModel`; never duplicate robot loops | Keep native artifacts intact when cheap for upstream CLI interop; expose any framework RPC protocol only as an optional thin wrapper around `InferenceModel` for external eval harnesses. |

### 3.3 Achieving Exact 1:1 Behavioral Parity (`Parity Mode` vs. `Enhanced Mode`)

Even with identical model outputs, `RobotRuntime` and upstream loops such as `lerobot-rollout` use **different control-loop defaults**. Parity validation must compare apples-to-apples in **Parity Mode** first, then measure runtime enhancements separately:

| Control-Loop Setting | `lerobot-rollout` (Sync Default) | `RobotRuntime` / `PolicySource` Default | `RobotRuntime` **Parity Mode** |
| --- | --- | --- | --- |
| Queue refill threshold | Drain entire chunk (`0.0`) | `SyncExecution(request_threshold=0.5)` | `SyncExecution(request_threshold=0.0)` |
| Chunk-seam smoothing | None | `ChunkedActionQueue(smoother=LerpSmoother(5))` | `ChunkedActionQueue(smoother=None)` |
| Sub-cycle interpolation | None (1 command per cycle at `fps`) | `LinearInterpolator()` (substeps + `goal_time`) | `interpolator=None` |
| Effective action horizon | Policy `n_action_steps` | Full chunk unless trimmed | Export `ActionChunkTrimmer(n_action_steps=...)` |
| Queue ownership | Inside `policy.select_action()` | Inside `PolicySource` (`ChunkedActionQueue`) | Adapter returns full chunks via `predict_action_chunk()` |
| RNG / precision | Seeded noise / optional AMP | Seeded adapter (`seed=...`) | Match seed + precision |

Once 1:1 closed-loop equivalence is proven in **Parity Mode**, enabling `AsyncExecution`, `LerpSmoother`, and `LinearInterpolator` becomes an explicit, measurable improvement for smooth real-robot motion.

---

## 4. Tier 1 Execution Plan — `openvinotoolkit/physicalai` & Plugin Runtime Adapters (Priority 1)

**Objective:** Any exported package from LeRobot, GR00T, or StarVLA deploys headlessly on robots via `physicalai run --config runtime.yaml` (local Tier 3, local Tier 2, or remote `RemoteInferenceModel`) with proven closed-loop behavioral parity against each framework's official deployment route. Zero dependency on Studio's GUI/backend.

### T1.1 — Standardize `manifest.json` Across All Policy Plugins
- **Repos / Files:**
  - `openvinotoolkit/physicalai`: `src/physicalai/inference/data/features.py`, `src/physicalai/inference/manifest.py` (`UINT8` dtype & explicit image layout per `physicalai#506`).
  - `physical-ai-studio`: `plugins/policies/lerobot/.../engine/packaging.py`, `plugins/policies/gr00t/.../engine/packaging.py`, `plugins/policies/starvla/.../engine/{packaging,openvino_packaging}.py`.
- **Work:**
  - Populate `manifest.model.input_features` (`STATE` dimension/dtype and `VISUAL` camera names, shapes, dtypes/layouts) and `manifest.model.output_features` (`ACTION` shape/dtype) for all 3 plugins (native and OpenVINO/ExecuTorch exports).
  - Record `chunk_size` in manifest metadata/runner spec so `InferenceModel.chunk_size` is accurate instead of defaulting to `1`.
  - Record `observation_history` in `manifest.json` where required by temporal policies.
  - Keep native upstream artifacts intact inside each package (`pretrained_model/`, `<policy>.lerobot-bundle/`).
- **Acceptance Criteria:**
  - Loading any exported package via `InferenceModel(pkg)` exposes populated `input_features`, `output_features`, and accurate `chunk_size` without touching plugin-private files.
  - `InferenceModel._order_cameras()` reorders multi-camera observations consistently across all 3 plugins.

### T1.2 — Fix `PolicySource` ↔ Plugin Adapter Contracts
- **Repos / Files:**
  - `physical-ai-studio`: `plugins/policies/lerobot/.../runtime/{native,bundle}.py`.
  - `openvinotoolkit/physicalai`: `src/physicalai/runtime/action_sources/policy.py`, `src/physicalai/inference/utils/observation.py`.
- **Work:**
  - **Fix single-camera handling in LeRobot adapters:** Support bare `inputs["images"]` (`np.ndarray`) emitted by `PolicySource._to_model_input()` when a robot has 1 camera — reusing `physicalai.inference.utils.extract_images(..., default_camera=...)` (matching GR00T and StarVLA).
  - **Fix chunking in `LeRobotRuntimeAdapter` (native `.lerobot`):** Expose full action chunks via `predict_action_chunk()` (instead of calling 1-step `select_action()`), delegating action queueing uniformly to `PolicySource`'s `ChunkedActionQueue` (per ADR `0004`: *exactly one component owns action queues*).
  - **Clarify stateful/history bundle contract (`has_history=True`):** Either delegate observation history buffering to `PolicySource`'s `ObservationHistory` via `manifest.observation_history`, or explicitly enforce/document `chunk_size=1` sync stepping for history-bearing bundles (`Diffusion`, `VQ-BeT`, `LingBot-VA`, `Multi-Task DiT`) so `AsyncExecution` cannot silently drop intermediate frames.
  - **Task switching alignment:** Confirm `PolicySource.set_task()` behavior across multi-task VLAs (and consider an optional `flush_queue=True` flag to match `lerobot-rollout`'s immediate action-queue drop on `/subtask`).
- **Acceptance Criteria:**
  - All 3 plugins run cleanly under `PolicySource` with both 1-camera and ≥2-camera robots.
  - `SyncExecution` and `AsyncExecution` discover true `chunk_size > 1` on chunking policies (ACT, SmolVLA, Pi0, Pi0.5, X-VLA, GR00T, StarVLA) and properly overlap inference with action execution.

### T1.3 — Unblock Offboard Serving & Startup Validation in `physicalai` Runtime
- **Repos / Files:**
  - `openvinotoolkit/physicalai`: `src/physicalai/cli/inference.py`, `src/physicalai/inference/remote/{server,client}.py`, `src/physicalai/inference/model.py`, `src/physicalai/runtime/action_sources/policy.py`.
- **Work:**
  - Relax `--backend` choices in `physicalai inference serve` (`cli/inference.py`) from hardcoded `("auto", "openvino", "onnx")` to allow `"auto"` or any registered adapter name.
  - Add fail-fast input schema validation (`InferenceModel.validate_inputs()` called in `PolicySource.connect()` / `warmup()`, per `physicalai#512`) so camera-name or state-dimension mismatches fail clearly before commanding hardware.
  - Validate `physicalai inference serve --export-dir <pkg>` + `RemoteInferenceModel` inside `RobotRuntime` for all 3 plugins (especially Tier-2 CUDA plugins: GR00T, StarVLA native, LeRobot native), including `reset()` propagation and clean shutdown.
- **Acceptance Criteria:**
  - `physicalai inference serve --name <id> --export-dir <pkg>` serves LeRobot, GR00T, and StarVLA packages over Zenoh.
  - A robot host with **only `physicalai` installed** (no `torch`, no plugin packages, no `uv`) runs `physicalai run --config runtime_remote.yaml` using `RemoteInferenceModel` end-to-end.

### T1.4 — Automated `RobotRuntime` + `PolicySource` Contract Test Suite
- **Repos / Files:**
  - `physical-ai-studio`: `library/tests/` + `plugins/policies/{lerobot,gr00t,starvla}/tests/`.
- **Work:**
  - Add a shared contract test harness that executes exported packages through **`RobotRuntime` + `PolicySource`** (not just `InferenceModel` directly) using a mock/MuJoCo `Robot` and synthetic `Camera`s:
    - 1-camera and 2-camera configurations;
    - `SyncExecution` (Parity Mode `request_threshold=0.0, smoother=None` and default mode) and `AsyncExecution`;
    - Multi-episode `PolicySource.reset()`;
    - Clean `RobotRuntime.disconnect()` asserting **0 orphan `isolate.Worker` processes**.
- **Acceptance Criteria:**
  - Runs in CI for LeRobot (native + bundle), GR00T, and StarVLA; catches manifest, single-camera, chunking, reset, and process-leak regressions automatically.

### T1.5 — Closed-Loop Behavioral Parity Harness (Official Route vs. `RobotRuntime`)
- **Repos / Files:**
  - `physical-ai-studio`: `plugins/policies/{lerobot,gr00t,starvla}/tests/integration/` (or shared parity harness under `library/tests/regression/`), plus example configs under each plugin's `configs/` / `README.md`.
- **Work:**
  - Feed identical deterministic observation streams (recorded real-robot episodes and/or MuJoCo/LIBERO simulation environments with fixed RNG seeds) through **both** the framework's official route and `RobotRuntime` in **Parity Mode**:
    - **LeRobot:** `lerobot-rollout` (`--policy.path` and `--bundle.path`) vs. `RobotRuntime` (`lerobot` and `lerobot_bundle` OpenVINO/ExecuTorch).
    - **GR00T:** Upstream GR00T evaluation/inference loop vs. `RobotRuntime` (native + OpenVINO, LIBERO and SO-101 embodiment).
    - **StarVLA:** StarVLA `[serve]` evaluation path vs. `RobotRuntime` (native + Tier-3 `.starvla_ov`).
  - Assert step-by-step action-trajectory equivalence across multiple chunks and across episode `reset()` boundaries (within expected numerical tolerance for quantized/OpenVINO backends, and exact `max_abs_diff == 0.0` for deterministic same-backend replays).
  - Publish copy-pasteable `runtime.yaml` templates for each plugin covering Topology A (local Tier 3), Topology B (local Tier 2), and Topology C (remote `RemoteInferenceModel`).
- **Acceptance Criteria:**
  - Documented parity report for all 3 plugins proving closed-loop trajectory match between the official deployment route and `RobotRuntime`.

### T1.6 — Physical Robot Hardware Gate & Tier-1 Follow-Ups
- **Work:**
  - Run live physical robot evaluation (e.g., SO-101 / OpenArm) comparing:
    1. LeRobot checkpoint/bundle on `lerobot-rollout` vs. `physicalai run --config runtime.yaml` (Parity Mode, then `AsyncExecution` + `LerpSmoother`).
    2. Fine-tuned GR00T and StarVLA policies via `physicalai run` (Topology C `RemoteInferenceModel` on CUDA workstation, and Topology A Tier-3 `.starvla_ov` / `.lerobot-bundle` on Intel Core Ultra / Arc iGPU).
  - **Follow-up hardening (non-blocking for initial rollout, tracked on Runtime roadmap):**
    - Promote GR00T OpenVINO from Tier 2 (`isolate.Worker`) to **Tier 3** pure-OpenVINO (matching StarVLA `.starvla_ov` and LeRobot `.lerobot-bundle`).
    - Wire `ActionSafetyCallback` (finite checks, joint bounds, velocity limits — `physicalai#512` / `#502`) into default robot configs.
    - Evaluate RTC (`RTCExecution`) support for flow-matching plugins where upstream exposes inpainting inputs.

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
  - **Manifest-driven loading:** Because Tier 1 (`T1.1`) populates `manifest.model.input_features`, `runtime_session/model.py:model_inputs()` validates follower joint count and cameras and builds `ModelWorker.images` uniformly for plugin and first-party exports.
  - **Worker lifecycle & cleanup:** Ensure `ModelWorker` calls `InferenceModel.close()` in its `finally` / teardown path so Tier-2 `isolate.Worker` child processes never leak when unloading models, switching controls, or closing websockets.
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
Tier 1 — openvinotoolkit/physicalai + plugins/policies/*  (Priority 1)
  [T1.1 Manifest contract] ──┐
  [T1.2 PolicySource/Adapter]├─► [T1.4 RobotRuntime CI contract tests]
  [T1.3 Serve CLI + Remote] ─┘            │
                                          ▼
                             [T1.5 Closed-loop parity harness]
                             (lerobot-rollout / GR00T / StarVLA vs RobotRuntime)
                                          │
                                          ▼
                             [T1.6 Real-robot hardware gate]
                                          │
══════════════════════════════════════════╪══════════════════════════════════
Tier 2 — Studio Application (application/backend + application/ui) (Priority 2)
                                          ▼
                   [T2.1 Prerequisite: Wire plugins into Studio E2E]
                   (discovery, training jobs, checkpoints, export, UI)
                                          │
                                          ▼
                   [T2.2 RuntimeSession]  +  [T2.3 Portable runtime.yaml]
```

### Exit Criteria

- **Tier 1 Done:**
  - All 3 plugins (`lerobot`, `gr00t`, `starvla`) emit complete `manifest.json` features and pass the `RobotRuntime` + `PolicySource` contract suite (1-cam & multi-cam, sync & async, reset & clean worker teardown).
  - Closed-loop parity is verified against `lerobot-rollout`, GR00T eval, and StarVLA `[serve]` in Parity Mode.
  - At least one full end-to-end physical robot rollout succeeds via `physicalai run --config runtime.yaml` (both local Tier-3 OpenVINO and remote Zenoh `RemoteInferenceModel`).
- **Tier 2 Done:**
  - Policy plugins are wired end-to-end into Studio's backend and UI (train → export → live inference in `RuntimeSession` → download portable `runtime.yaml` zip → run via `physicalai run`).
