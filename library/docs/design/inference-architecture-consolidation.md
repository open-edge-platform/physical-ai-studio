# Consolidating `InferenceModel`, `Execution`, and `PolicySource` for `inferencekit` and Physical AI

Design proposal addressing user confusion between `InferenceModel` and `PolicySource`, auditing the current inference/runtime component boundaries, and establishing a clean, five-component `InferenceModel` architecture that supports extracting a domain-agnostic **`inferencekit`** package (shared across Vision, Audio, and Robotics) while removing user-facing `PolicySource` boilerplate from `RobotRuntime`.

Related documents:

- [Policy Plugin Robot Deployment Execution Plan](./policy-plugin/robot-deployment-plan.md)
- [ADR 0004 — Official checkpoints and Runtime inference adapters](./policy-plugin/0004-official-checkpoints-and-runtime-inference.md)
- Runtime Inference Core design: `openvinotoolkit/physicalai` (`docs/design/components/inferencekit.md`, `docs/design/components/runtime-system/`)

---

## 1. The Problem: Why `PolicySource` vs. `InferenceModel` Confuses Users

A user's mental model for deploying a policy is simple: *"I have a `robot`, `cameras`, and a `model`. Run the model on the robot."*

Today, running one model on a robot requires assembling **five nested concepts** across `physicalai.inference` and `physicalai.runtime`:

```python
# Current API — wrapper tax and split responsibilities
model = InferenceModel("./exports/smolvla_ov", device="GPU")
source = PolicySource(
    model=model,
    execution=AsyncExecution(request_threshold=0.5),
    action_queue=ChunkedActionQueue(smoother=LerpSmoother()),
    task="pick up cube",
)
runtime = RobotRuntime(robot=so101, cameras=cams, action_source=source, fps=30)
```

This creates concrete confusion for users and maintainers:

1. **Wrapper tax:** Users already hold an `InferenceModel` and do not expect to wrap it in a separate `PolicySource` just to pass it to `RobotRuntime`. The same friction bloats `runtime.yaml` with an extra indentation layer.
2. **Duplicated action queues:** `InferenceModel.select_action()` already maintains a hidden `self._action_buffer` deque, while `PolicySource` maintains a separate `ChunkedActionQueue`.
3. **Conflicting execution concepts:** `InferenceModel` owns `runner` (*"how inference runs"*), while `PolicySource` owns `execution` (*"how inference runs"*).
4. **Split ownership of `task` and `observation_history`:** `InferenceModel(obs)` reads `obs["task"]` and `manifest.observation_history`, yet `PolicySource` separately owns `task=`, `set_task()`, and `ObservationHistory`.

---

## 2. First-Principles Component Audit

Before consolidating `PolicySource` into `InferenceModel`, every existing abstraction in `physicalai.inference` and `physicalai.runtime` must justify its boundary. Auditing the actual codebase reveals **two structural smells** that must be fixed first:

### Finding A: `InferenceRunner` is a redundant ghost abstraction → replace with `Execution`
- Across both `openvinotoolkit/physicalai` and `physical-ai-studio` (including all policy plugins: LeRobot, GR00T, StarVLA), there is **only one** `InferenceRunner` implementation: `SinglePass` (4 lines: `return dict(adapter.predict(inputs))`).
- Every multi-graph or iterative model built in practice (`OpenVINOBundleExecutor` 18-part DAGs, `StarVLAOpenVINOAdapter` 3-graph flow matching, `Gr00tRuntimeAdapter`) lives inside **`RuntimeAdapter`**, because `InferenceRunner` only receives a single adapter and cannot hold multiple compiled graphs, constants, or KV caches.
- The original intent of `Runner` — customizing execution beyond a single forward pass — overlaps directly with `Execution`. Keeping both `Runner` and `Execution` creates ambiguity.
- **Decision:** Replace `InferenceRunner` with **`Execution`**.

### Finding B: `Callback` is overloaded with stateful functional transforms → make strictly read-only
- Today `Callback.on_predict_start` and `on_predict_end` can rewrite input/output dicts.
- Because `Preprocessor` lacked `reset()`, stateful functional transforms leaked into `Callback` (e.g., `Rldx1VtcWindowCallback` for temporal image windowing, and legacy `*ResetCallback` shims prior to `RuntimeAdapter.reset()`).
- Consequently, passing `callbacks=[]` to disable telemetry silently breaks model correctness.
- **Decision:** Make `Callback` **strictly read-only observability** (latency, throughput, logging, tracing) and add an optional no-op `reset()` hook to `Preprocessor` and `Postprocessor`.

---

## 3. Target Architecture: 5 Orthogonal Components in `InferenceModel`

Removing `InferenceRunner`, fixing `Callback`, and moving `Execution` into `InferenceModel` leaves **five strictly orthogonal components** in domain-agnostic **`inferencekit`**:

```text
model(inputs)
  │
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Execution.__call__(inputs, step_fn)          ◄── inferencekit ABC          │
│                                                                            │
│  • SyncExecution(input_buffer=..., output_queue=...)                       │
│  • AsyncExecution(input_buffer=..., output_queue=...)                      │
│  • RTCExecution(AsyncExecution)              ◄── physicalai.inference      │
│                                                                            │
│   Only when a new forward pass is needed (sync or on background worker)    │
│   ──────────────────────────────────► step_fn(obs):                        │
│                                         1. callbacks.on_predict_start (RO) │
│                                         2. preprocessors (resettable)      │
│                                         3. adapter.predict(prepared)       │
│                                         4. postprocessors (resettable)     │
│                                         5. callbacks.on_predict_end (RO)   │
└────────────────────────────────────────────────────────────────────────────┘
```

### Component Boundaries (Zero Overlap)

| Component | Single Responsibility | Mutates Data? | Stateful? | Owned by Manifest vs. Deployment? |
| --- | --- | --- | --- | --- |
| **`Adapter`** (`RuntimeAdapter`) | **What & where compute runs:** loads model artifact(s) on a backend/device (OpenVINO, ONNX, Torch, plugin bundle/worker, or `RemoteZenohAdapter`) and runs one forward pass (`load`, `predict`, `reset`, `close`, optional `predict_async`). | Model compute | Optional (KV cache, worker) | **Manifest** (`artifacts`) + `device` at load |
| **`Preprocessor`** | **Input transform** per forward pass (`__call__`, optional `reset`). | Yes (inputs) | Optional (e.g., frame window) | **Manifest** (model-intrinsic) + optional override |
| **`Postprocessor`** | **Output transform** per forward pass (`__call__`, optional `reset`). | Yes (outputs) | Optional | **Manifest** (model-intrinsic) + optional override |
| **`Execution`** | **When & how calls are scheduled** across caller invocations, wrapping `step_fn` (sync, async, pipelined futures, tick-rate `input_buffer`, `output_queue` + smoothing, RTC). | Orchestrates timing/buffering | Yes (threads, queues, history) | **Deployment / Caller** (`SyncExecution()` default; manifest may hint) |
| **`Callback`** | **Read-only observability** (`on_load`, `on_predict_start`, `on_predict_end`, `on_reset`, `on_close`) for timing, throughput, logging, and telemetry forwarding. | **Never** | Telemetry only | **Caller / Deployment** |

### Why Placing `Execution` *Around* `step_fn` Works Everywhere

1. **Tick-rate `ObservationHistory` without wasting CPU on heavy preprocessors:**
   While popping cached actions on ticks $1 \dots K-1$, `Execution` updates its lightweight `input_buffer` (`ObservationHistory`) and returns immediately. Heavy `preprocessors` (resize, normalization, VLM tokenization) run inside `step_fn` only when a new chunk is inferred — and off the control thread under `AsyncExecution`.
2. **One action queue, never two:**
   `InferenceModel._action_buffer` is removed. Single-step robotics stepping (`select_action`) and real-time control (`RobotRuntime`) share the exact same `ActionQueue` mechanism inside `Execution`.
3. **Clean thread & worker teardown:**
   `InferenceModel.close()` stops `execution` (joining background threads) before closing `adapter` (shutting down `isolate.Worker` / OpenVINO / Zenoh). `InferenceModel.reset()` invalidates in-flight async work, clears buffers/queues, and resets preprocessors, postprocessors, and adapter atomically under one lock.
4. **Remote GPU serving and Studio `ModelWorker` remain cleanly separated:**
   Because remote/IPC transport is a `RuntimeAdapter` (`RemoteZenohAdapter` or Studio's `BusWorkerAdapter`), the process/network boundary stays intact without duplicating `InferenceModel`:
   - **GPU server / Studio `ModelWorker`:** `InferenceModel(export_dir, execution=SyncExecution())` — runs `manifest.json` preprocessors + neural network + postprocessors when an RPC request arrives.
   - **Robot SBC / Studio `ModelControl`:** `InferenceModel(adapter=RemoteZenohAdapter(...), preprocessors=[], postprocessors=[], execution=AsyncExecution(input_buffer=..., output_queue=ActionQueue(...)))` — runs real-time observation history, chunk queueing, and `LerpSmoother` locally at 30–100 Hz while `step_fn` calls the remote GPU over Zenoh.

---

## 4. Composable `Execution` (Avoiding `Chunked*` Class Explosion)

Rather than multiplying classes (`DirectExecution`, `SyncExecution`, `AsyncExecution`, `ChunkedSyncExecution`, `ChunkedAsyncExecution`, `LatestFrameExecution`), separate **concurrency** (owned by `inferencekit`) from **buffering/queueing** (composable arguments):

### In `inferencekit` (100% Domain-Agnostic)
- **`SyncExecution(input_buffer=None, output_queue=None)`** *(default)*:
  - With `output_queue=None` (default): calls `step_fn(inputs)` synchronously and returns the output dict (zero overhead — covers Vision batch, `InferenceServer`, and latency benchmarks).
  - With `output_queue=...`: calls `step_fn` only when `output_queue.needs_refill()`, pushes the result, and returns `output_queue.pop()`.
- **`AsyncExecution(input_buffer=None, output_queue=None, watchdog_timeout_s=30.0)`**:
  - Exposes `submit(inputs) -> Future[dict]` for Vision throughput pipelining (delegating to `adapter.predict_async` / OpenVINO `AsyncInferQueue` when supported, or a background worker thread).
  - For real-time streaming (`__call__(inputs)`), updates `input_buffer`, checks `output_queue.needs_refill()`, records a `request_token = output_queue.begin_request()`, runs `step_fn` off-thread, pushes `(result, request_token=...)` when complete, and pops the next output without blocking.
- **Tiny protocols in `inferencekit`:**
  - `InputBuffer` (`record(inputs) -> dict`, `reset()`) — e.g., sliding video window or robotics `ObservationHistory`.
  - `OutputQueue` (`needs_refill()`, `begin_request() -> int`, `push(output, *, request_token: int)`, `pop() -> dict`, `reset()`) — built-in `LatestResultQueue` for non-blocking Vision live overlays.

### In `physicalai.inference` (Robotics Implementations)
- **`ActionQueue(request_threshold=0.5, smoother=LerpSmoother(5))`** — implements `inferencekit.OutputQueue`: handles `offset = total_pops - request_token` chunk slicing, `LerpSmoother` / `ReplaceSmoother` blending, and hold-last safety.
- **`ObservationHistory(spec)`** — implements `inferencekit.InputBuffer` (auto-wired from `manifest.observation_history` when not overridden).
- **`RTCExecution(AsyncExecution)`** — dedicated subclass for Real-Time Chunking, because RTC is a distinct algorithmic inpainting loop (`execution_horizon`, `max_guidance_weight`, `fps`, injecting `prev_chunk_left_over` + `inference_delay` into `step_fn` via `RTCActionQueue`).

### Resulting User API Across Domains

```python
# 1. Vision — batch / single-frame (default SyncExecution)
detector = inferencekit.InferenceModel("./exports/yolo_ov", device="GPU")
detections = detector({"image": frame})

# 2. Vision — live webcam overlay (non-blocking latest detections)
detector = inferencekit.InferenceModel(
    "./exports/yolo_ov",
    device="GPU",
    execution=AsyncExecution(output_queue=LatestResultQueue()),
)

# 3. Vision — high-throughput video pipeline (OpenVINO AsyncInferQueue)
detector = inferencekit.InferenceModel("./exports/yolo_ov", device="GPU", execution=AsyncExecution())
future = detector.submit({"image": frame})

# 4. Robotics — Parity Mode (exact 1:1 match with lerobot-rollout)
model = physicalai.inference.InferenceModel(
    "./exports/smolvla_ov",
    device="GPU",
    execution=SyncExecution(output_queue=ActionQueue(request_threshold=0.0, smoother=None)),
)

# 5. Robotics — Smooth Async (recommended real-robot default)
model = physicalai.inference.InferenceModel(
    "./exports/smolvla_ov",
    device="GPU",
    execution=AsyncExecution(output_queue=ActionQueue(request_threshold=0.5, smoother=LerpSmoother(5))),
)

# 6. Robotics — RTC (slow VLA)
model = physicalai.inference.InferenceModel(
    "./exports/pi05_ov",
    device="GPU",
    execution=RTCExecution(execution_horizon=15, max_guidance_weight=5.0, fps=30.0),
)
```

---

## 5. Naming & Backward Compatibility

Keep the public robotics class name **`physicalai.inference.InferenceModel`** by subclassing `inferencekit.InferenceModel`:

```python
# physicalai/inference/model.py
from inferencekit import InferenceModel as _InferenceModel


class InferenceModel(_InferenceModel):
    """Robotics specialization of inferencekit.InferenceModel."""

    def set_task(self, task: str | None) -> None: ...
    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray: ...
    def select_action(self, observation: dict[str, Any]) -> np.ndarray: ...
    @property
    def chunk_size(self) -> int: ...
```

Why `physicalai.inference.InferenceModel(_InferenceModel)` is preferred over introducing a new `PolicyModel` / `Policy` name:

- **100% backward compatible** with all existing Python code, docs, skills, Studio `ModelWorker`, and `runtime.yaml` (`class_path: physicalai.inference.InferenceModel`).
- **Avoids collision** with `physicalai.policies.Policy` (Lightning training class in `physicalai-train`).
- **Domain subclasses stay natural** in other ecosystems (`model_api.DetectionModel(_InferenceModel)` for Vision; `physicalai.inference.InferenceModel(_InferenceModel)` for Robotics).

---

## 6. Eliminating User-Facing `PolicySource` in `RobotRuntime`

Once `Execution`, `ActionQueue`, `LerpSmoother`, `ObservationHistory`, and `set_task()` live on `InferenceModel`, only ~30 lines of glue remain between `InferenceModel` and `RobotRuntime`:

1. Converting `(RobotObservation, Mapping[str, Frame]) → dict` and extracting `output["action"]`.
2. Attaching a read-only `Callback` forwarding inference/queue metrics to `RobotRuntime`'s `_CallbackBus`.
3. Calling `model.reset()` on `connect` and `model.close()` on `disconnect`.

Instead of exposing a mandatory `PolicySource` wrapper to users, **`RobotRuntime` accepts `action_source: ActionSource | InferenceModel` directly** and uses that ~30-line bridge privately when given an `InferenceModel` (while keeping `ActionSource` public for `TeleopSource` and custom controllers):

```python
# After — two concepts only: Model and RobotRuntime
model = InferenceModel(
    "./exports/smolvla_ov",
    device="GPU",
    task="pick up cube",
    execution=AsyncExecution(output_queue=ActionQueue(request_threshold=0.5, smoother=LerpSmoother(5))),
)

with RobotRuntime(robot=so101, cameras=cams, action_source=model, fps=30) as runtime:
    runtime.run(duration_s=60)
```

And `runtime.yaml` drops an entire layer of nesting:

```yaml
class_path: physicalai.runtime.RobotRuntime
init_args:
  robot: { ... }
  cameras: { ... }
  fps: 30.0
  action_source:
    class_path: physicalai.inference.InferenceModel
    init_args:
      export_dir: ./exports/smolvla_ov
      device: GPU
      task: "pick up cube"
      execution:
        class_path: inferencekit.AsyncExecution
        init_args:
          output_queue:
            class_path: physicalai.inference.ActionQueue
            init_args:
              request_threshold: 0.5
              smoother:
                class_path: physicalai.inference.LerpSmoother
                init_args: { duration_frames: 5 }
```

*(For backward compatibility during migration, `PolicySource` can be kept as a deprecated thin alias/shim before removal in a later minor release.)*

---

## 7. Manifest vs. Deployment Config Rule

Wiring everything through the same `ComponentSpec` / `Config` mechanism does **not** mean baking deployment choices into `manifest.json`:

- **`manifest.json` (model-intrinsic truth + optional defaults):** `artifacts`, `input_features`, `output_features`, model-intrinsic `preprocessors` & `postprocessors` (normalizers, tokenizers, `ActionChunkTrimmer`, `BinaryGripper`), `chunk_size`, `observation_history` spec, and an optional default `execution` (usually `SyncExecution()`).
- **`runtime.yaml` / constructor kwargs (deployment-time policy):** `execution` (`SyncExecution`, `AsyncExecution`, `RTCExecution`, `ActionQueue`, `LerpSmoother`), `device`, `task`, `callbacks`, `robot`, `cameras`, `fps`, `interpolator`, and safety callbacks.

This ensures the **exact same exported package** runs unchanged across `InferenceServer` (`SyncExecution()`), Parity Mode (`SyncExecution(output_queue=ActionQueue(0.0, None))`), smooth real-robot deployment (`AsyncExecution(...)`), and Vision pipelines.

---

## 8. Phased Execution (Aligned with Two-Tier Deployment Plan)

This consolidation is **decoupled from and complementary to** the [Two-Tier Robot Deployment Execution Plan](./policy-plugin/robot-deployment-plan.md):

1. **Phase 0 (Do not block Tier-1 robot parity):** Complete Tier-1 plugin manifest features, LeRobot 1-camera/chunking fixes, and closed-loop parity against `lerobot-rollout` / GR00T / StarVLA on the current Runtime API.
2. **Phase 1 (Clean internal boundaries in `openvinotoolkit/physicalai`):**
   - Add optional `reset()` to `Preprocessor` / `Postprocessor`; migrate `Rldx1VtcWindowCallback` to a `Preprocessor`; make `Callback` strictly read-only.
   - Introduce `Execution`, `InputBuffer`, and `OutputQueue` ABCs inside `physicalai.inference` (decoupled from `physicalai.runtime._callback_bus`, using `Callback` hooks instead).
   - Replace `InferenceRunner` (`SinglePass`) with `Execution` (`SyncExecution` default) and remove `InferenceModel._action_buffer`.
   - Move `ActionQueue`, `LerpSmoother`, `ObservationHistory`, and `RTCExecution` to compose with `SyncExecution` / `AsyncExecution` inside `physicalai.inference`.
   - Update `RobotRuntime` to accept `InferenceModel` directly (with a private ~30-line bridge and deprecated `PolicySource` shim); update `RemoteInferenceModel` / `InferenceServer` to use `RemoteZenohAdapter` + `SyncExecution()`.
3. **Phase 2 (Extract standalone `inferencekit` package):**
   - Move the domain-agnostic core (`InferenceModel`, `Manifest`, `RuntimeAdapter`, `Preprocessor`, `Postprocessor`, `Execution`, `SyncExecution`, `AsyncExecution`, `InputBuffer`, `OutputQueue`, `LatestResultQueue`, `Callback`, `RemoteZenohAdapter`, OpenVINO/ONNX adapters) into standalone `inferencekit`.
   - Keep `physicalai.inference.InferenceModel(inferencekit.InferenceModel)` plus robotics adapters, pre/postprocessors, `ActionQueue`, `LerpSmoother`, `ObservationHistory`, and `RTCExecution` in `physicalai`.
   - Consume `inferencekit` directly from Vision (`model_api`) and Robotics (`physicalai`) with zero duplicated infrastructure.
