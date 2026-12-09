# Inference & Runtime Architecture Consolidation (`inferencekit`, `physicalai.graph`, and `RobotRuntime`)

> **Status:** Agreed (Option B — Graph-Centric Execution with a lean `RobotRuntime` facade).

Design decision resolving user confusion between `InferenceModel` and `PolicySource`, cleaning up component boundaries in `physicalai.inference` ahead of extracting a standalone **`inferencekit`** package, and aligning inference execution with **`physicalai.graph`** (`openvinotoolkit/physicalai#543`).

Related documents and PRs:

- [Policy Plugin Robot Deployment Execution Plan](./policy-plugin/robot-deployment-plan.md)
- [ADR 0004 — Official checkpoints and Runtime inference adapters](./policy-plugin/0004-official-checkpoints-and-runtime-inference.md)
- Graph runtime PR: `openvinotoolkit/physicalai#543` (`feat: runtime nodes and grouping`)
- Runtime Inference Core design: `openvinotoolkit/physicalai` (`docs/design/components/inferencekit.md`, `docs/design/components/runtime-system/`)

---

## 1. The Problem: `PolicySource` vs. `InferenceModel` Confusion & Overlapping Layers

A user's mental model for deploying a policy is simple: *"I have a `robot`, `cameras`, and a `model`. Run the model on the robot."*

Before consolidation, running one model on a robot required assembling **five nested concepts** across `physicalai.inference` and `physicalai.runtime` — and even `physicalai.graph` (`#543`) had to wrap `PolicySource` inside `PolicyNode` with a private `_CallbackBus(())` workaround:

```python
# Legacy API — wrapper tax and split responsibilities
model = InferenceModel("./exports/smolvla_ov", device="GPU")
source = PolicySource(
    model=model,
    execution=AsyncExecution(request_threshold=0.5),
    action_queue=ChunkedActionQueue(smoother=LerpSmoother()),
    task="pick up cube",
)
runtime = RobotRuntime(robot=so101, cameras=cams, action_source=source, fps=30)
```

Auditing the actual codebase surfaced **four overlapping abstractions**:

1. **`PolicySource` wrapper tax & split brain:** Users already hold an `InferenceModel` and do not expect to wrap it in `PolicySource` just to hand it to `RobotRuntime` or `PolicyNode`. Meanwhile, `InferenceModel.select_action()` had its own hidden `_action_buffer` deque duplicating `PolicySource`'s `ChunkedActionQueue`, and `task` / `observation_history` were split across both classes.
2. **`InferenceRunner` is currently unused beyond `SinglePass` *(open for team discussion)*:** Across both `openvinotoolkit/physicalai` and `physical-ai-studio` (including all policy plugins: LeRobot, GR00T, StarVLA), only `SinglePass` (4 lines: `return dict(adapter.predict(inputs))`) exists today. Real multi-graph/iterative pipelines (`OpenVINOBundleExecutor`, `StarVLAOpenVINOAdapter`, `Gr00tRuntimeAdapter`) currently live inside `RuntimeAdapter` because `InferenceRunner` only receives one adapter. Whether to drop `InferenceRunner` or keep it strictly for backend-agnostic multi-pass loops is tracked as an open discussion in Section 4.
3. **`Callback` is overloaded with data transforms:** `Callback.on_predict_start` / `on_predict_end` could return replacement dicts, so stateful transforms (e.g., `Rldx1VtcWindowCallback`, legacy `*ResetCallback`) leaked into `Callback` because `Preprocessor` lacked `reset()`. Disabling telemetry (`callbacks=[]`) silently broke model correctness.
4. **Competing schedulers (`AsyncExecution`/`RTCExecution` threads vs. `physicalai.graph` threads):** Hand-rolled daemon threads inside `AsyncExecution` / `RTCExecution` duplicate what `physicalai.graph`'s executor is designed to schedule, creating hidden "threads inside threads" when composed inside a multi-rate graph.

---

## 2. Architectural Decision: Option A vs. Option B

Two clean architectures were evaluated (analogous to **Ultralytics `model.predict()`** vs. **PyTorch Lightning `Trainer(model)` / ROS 2 Graph**):

| Dimension | Option A: Model-Centric *(not chosen)* | **Option B: Graph-Centric + Lean `RobotRuntime` *(Agreed)*** |
| --- | --- | --- |
| **Where threads, queues, smoothing & RTC live** | Inside `InferenceModel(execution=...)` | Inside **`physicalai.graph`** (`InferenceNode`, `ActionQueueNode`, `ObservationHistoryNode`, `RTCNode`) |
| **What `InferenceModel` is** | Smart stateful predictor owning background threads and action queues | **Pure, passive, thread-free compute** (`obs → outputs` / `obs → chunk`), plus optional backend-level `predict_async` / OpenVINO `AsyncInferQueue` for Vision throughput |
| **Thread & rate ownership** | Hidden worker threads inside `model`; Graph cannot schedule or inspect them | **One scheduler (`Graph`) owns all threads, rates, deadlines, queues, and teardown** — zero "threads inside threads" |
| **User ergonomics** | Pass `InferenceModel` directly | **Lean `RobotRuntime` wraps `Graph`**, giving simple users a 2-line API (`RobotRuntime(robot, cameras, model, ...)`) while power users compose `Graph` directly |
| **`inferencekit` purity** | Must define robotics-friendly `OutputQueue` / `InputBuffer` protocols | **100% pure & minimal** — zero robotics scheduling concepts |
| **Studio alignment** | Still single-rate in `RobotRuntime` | Multi-rate natively (e.g., 100 Hz robot, 30 Hz cameras, async inference, 30 Hz recording), aligning with Studio's `RuntimeSession` requirements |

### Agreed Decision (**Option B**)
- **`physicalai.graph` owns all runtime execution, threads, action queues, smoothing (`LerpSmoother`), tick-rate `ObservationHistory`, and `RTC`.**
- **`PolicySource` is removed.**
- **A new, lean `RobotRuntime` wraps `physicalai.graph`** so standard users never have to construct a `Graph` manually — eliminating massive legacy boilerplate (`RobotRuntime` loop + `PolicySource` + separate `Sync`/`Async`/`RTC` thread managers) while keeping full `Graph` power underneath.
- **`inferencekit.InferenceModel` stays pure, passive, and zero-thread** (for robotics control loops), making it trivially reusable across Vision (`model_api`), Audio, Robotics, Gym evals, `InferenceServer`, Studio `ModelWorker`, and `physicalai.graph`.

---

## 3. Clean 4-Layer Target Architecture

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ Layer 1: inferencekit  (100% domain-agnostic — Vision, Audio, Robotics)    │
│                                                                            │
│  InferenceModel(export_dir, backend="auto", device="auto", ...)            │
│    Core components (NO robot threads/queues; Runner open for discussion):  │
│      1. Adapter (RuntimeAdapter)  — load / predict / reset / close         │
│                                     (+ optional predict_async / OV         │
│                                      AsyncInferQueue for Vision throughput)│
│      2. Preprocessor              — input transform (__call__, reset)      │
│      3. Postprocessor             — output transform (__call__, reset)     │
│      4. Callback                  — non-mutating on data (return None;     │
│                                     callbacks=[] is always safe)           │
│      5. [TBD] Runner              — open team discussion (see Section 4)   │
│    Remote serving: InferenceServer + RemoteZenohAdapter (domain-agnostic)  │
└───────────────────┬──────────────────────────────────┬─────────────────────┘
                    │                                  │
     ┌──────────────▼──────────────┐    ┌──────────────▼─────────────────────┐
     │ Layer 2a: model_api (Vision)│    │ Layer 2b: physicalai.inference     │
     │                             │    │                                    │
     │  DetectionModel(_Model)     │    │  InferenceModel(_InferenceModel)   │
     │  • Resize / NMS / Masks     │    │  • 100% backward-compatible name   │
     │  • optional AsyncInferQueue │    │  • predict_action_chunk(obs)       │
     │    for batch/video FPS      │    │  • set_task(), chunk_size,         │
     │                             │    │    camera ordering                 │
     │                             │    │  • Robotics Pre/Postprocessors:    │
     │                             │    │    JointFrame, BinaryGripper,      │
     │                             │    │    ActionChunkTrimmer,             │
     │                             │    │    ModalityIoSpec                  │
     │                             │    │  • Policy plugins: LeRobot, GR00T, │
     │                             │    │    StarVLA (zero control threads!) │
     └─────────────────────────────┘    └──────────────┬─────────────────────┘
                                                       │
                                        ┌──────────────▼─────────────────────┐
                                        │ Layer 3: physicalai.graph          │
                                        │ (Single owner of threads & queues) │
                                        │                                    │
                                        │  • CameraNode, RobotObservationNode│
                                        │    RobotActionNode, RobotResource  │
                                        │  • TeleopNode                      │
                                        │  • InferenceNode(model)            │
                                        │    (sync in group OR async worker) │
                                        │  • ActionQueueNode(smoother=...)   │
                                        │    (ChunkedActionQueue + Lerp)     │
                                        │  • ObservationHistoryNode(spec)    │
                                        │  • RTCNode / RTCActionQueue        │
                                        │  • SafetyNode / InterpolatorNode   │
                                        └──────────────┬─────────────────────┘
                                                       │
                                        ┌──────────────▼─────────────────────┐
                                        │ Layer 4: RobotRuntime (Lean Facade)│
                                        │                                    │
                                        │  • Wraps Graph for 90% of users    │
                                        │  • Takes (robot, cameras, model,   │
                                        │    mode="sync"|"async"|"rtc", ...) │
                                        │  • NO PolicySource!                │
                                        │  • Parity Mode matches upstream    │
                                        │    (e.g., lerobot-rollout 1:1)     │
                                        └────────────────────────────────────┘
```

---

## 4. Component Boundaries (Zero Overlap)

### Inside `inferencekit.InferenceModel`

| Component | Single Responsibility | Mutates Pipeline Data? | Stateful? | Owned by Manifest vs. Caller? |
| --- | --- | --- | --- | --- |
| **`Adapter`** (`RuntimeAdapter`) | **What & where compute runs:** loads model artifact(s) on a backend/device (OpenVINO, ONNX, Torch, plugin bundle/worker, or `RemoteZenohAdapter`) and runs one forward pass (`load`, `predict`, `reset`, `close`, optional `predict_async`). | Model compute | Optional (KV cache, worker) | **Manifest** (`artifacts`) + `device` at load |
| **`Preprocessor`** | **Input transform** per forward pass (`__call__`, optional `reset`). | Yes (inputs) | Optional (e.g., frame window) | **Manifest** (model-intrinsic) + optional override |
| **`Postprocessor`** | **Output transform** per forward pass (`__call__`, optional `reset`). | Yes (outputs) | Optional | **Manifest** (model-intrinsic) + optional override |
| **`Callback`** | **Instrumentation & lifecycle side effects** (`on_load`, `on_predict_start`, `on_predict_end`, `on_reset`, `on_close`) for timing, throughput, profiling, logging, tracing, and telemetry. | **Never (`return None`)** | Telemetry / side effects | **Caller / Deployment** |
| **`Runner`** *(TBD)* | **Open team discussion** — see below. | — | — | **Manifest** (if kept) |

#### Clarification on `Callback` (Alignment with PyTorch Lightning)
Like PyTorch Lightning callbacks, `Callback` hooks may perform side effects (profiling, logging, telemetry, lifecycle notifications, external stop signals) rather than being strictly read-only on external state. However — also like Lightning — **`on_predict_start` and `on_predict_end` must return `None` and must never act as a data-transform pipeline**:
- Input/output transforms belong exclusively in `Preprocessor` and `Postprocessor` (with optional `reset()` for stateful transforms such as `Rldx1VtcWindow`).
- Passing `callbacks=[]` must **always** be safe and never alter model outputs.
- Action filtering / safety clamping in robot control belongs in a `physicalai.graph` node (e.g., `SafetyNode`), not a model callback.

#### Open Team Discussion: Keep or Drop `InferenceRunner`?
We should align with the team before making a final call on `InferenceRunner`:

- **Case for dropping `InferenceRunner`:** Today only `SinglePass` exists across both repos and all plugins. Multi-graph and iterative models (`OpenVINOBundleExecutor`, `StarVLAOpenVINOAdapter`, `Gr00tRuntimeAdapter`) live inside `RuntimeAdapter` because they manage multiple compiled sub-models, constants, and KV caches. Removing `InferenceRunner` simplifies `InferenceModel`, `manifest.json`, and `inferencekit`.
- **Case for keeping `InferenceRunner` (strictly scoped):** Keep `InferenceRunner` if we expect **backend-agnostic multi-pass algorithms** shared across OpenVINO, ONNX, and Torch without duplicating the loop in every adapter (e.g., an iterative denoising/diffusion loop, autoregressive token decoding, or tiled Vision inference — potentially accepting multiple named adapters if needed).
- **Non-negotiable boundary either way:** If `InferenceRunner` stays, its scope is strictly **within a single `model(inputs)` call** — cross-tick robot scheduling, threads, `ActionQueue`, `LerpSmoother`, and `RTC` belong solely in `physicalai.graph`.

What is **explicitly removed** from `InferenceModel`:
- **`self._action_buffer` / hidden queuing** — removed from `inferencekit`; real-time action queueing lives in `physicalai.graph` (`ActionQueueNode` / `RTCActionQueue`). *(A minimal sync `select_action()` helper on `physicalai.inference.InferenceModel` may remain solely for simple single-threaded Gym/notebook loops if needed, or delegate to a lightweight `ActionQueue`.)*
- **Data-mutating `Callback` hooks** — `on_predict_start` / `on_predict_end` return `None`; stateful transforms like `Rldx1VtcWindowCallback` move to `Preprocessor` subclasses implementing `reset()`.

### Naming & Backward Compatibility

Keep **`physicalai.inference.InferenceModel`** as a thin subclass of **`inferencekit.InferenceModel`**:

```python
from inferencekit import InferenceModel as _InferenceModel


class InferenceModel(_InferenceModel):
    """Robotics specialization of inferencekit.InferenceModel (pure obs -> chunk)."""

    def set_task(self, task: str | None) -> None: ...
    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray: ...
    @property
    def chunk_size(self) -> int: ...
```

- **100% backward compatible** with existing Python scripts, docs, Studio `ModelWorker`, `InferenceServer`, and `runtime.yaml` (`class_path: physicalai.inference.InferenceModel`).
- **Avoids collision** with `physicalai.policies.Policy` (Lightning training class in `physicalai-train`).
- **Works identically for local and remote inference:** `InferenceServer` runs `InferenceModel(export_dir)` on the GPU host; the robot's `InferenceNode` runs `InferenceModel(adapter=RemoteZenohAdapter(...))` (or `RemoteInferenceModel`) while `ActionQueueNode` + `LerpSmoother` + `ObservationHistoryNode` run locally on the robot's `Graph`!

---

## 5. User Experience: Lean `RobotRuntime` Facade vs. Direct `Graph`

### Standard Users (90% of Deployments — Zero Graph Boilerplate, Zero `PolicySource`)

`RobotRuntime` builds and executes the underlying `physicalai.graph.Graph` for you:

```python
# Simple, Ultralytics-clean UX — backed by physicalai.graph under the hood
model = InferenceModel("./exports/smolvla_ov", device="GPU", task="pick up cube")

with RobotRuntime(
    robot=so101,
    cameras=cams,
    model=model,              # or teleop=leader — no PolicySource wrapper!
    fps=30,
    mode="async",             # "sync" | "async" | "rtc"
) as runtime:
    runtime.run(duration_s=60)
```

For **Parity Mode** (verifying exact 1:1 closed-loop equivalence against `lerobot-rollout` — see [Robot Deployment Plan](./policy-plugin/robot-deployment-plan.md)):

```python
with RobotRuntime(
    robot=so101,
    cameras=cams,
    model=model,
    fps=30,
    mode="sync",
    request_threshold=0.0,
    smoother=None,
    interpolator=None,
) as runtime:
    runtime.run(duration_s=60)
```

### Power Users & Multi-Rate Systems (Direct `physicalai.graph`)

Users needing custom multi-rate topologies (100 Hz robot control, 30 Hz cameras, async VLA inference, concurrent dataset recording, Vision safety detectors, or human-in-the-loop takeover) wire `Graph` directly using the exact same pure `InferenceModel`:

```text
CameraNode (30 Hz) ──────────┐
                             ├─► ObservationHistoryNode ─► InferenceNode(model) [worker thread]
RobotObservationNode (100 Hz)┘                                    │ (action chunk)
                                                                  ▼
                                                     ActionQueueNode(LerpSmoother) [100 Hz group]
                                                                  │ (single action)
                                                                  ▼
                                                          SafetyNode ─► RobotActionNode
```

---

## 6. Manifest vs. Deployment Config Rule

- **`manifest.json` (model-intrinsic truth):** `artifacts`, `input_features`, `output_features`, model-intrinsic `preprocessors` & `postprocessors` (normalizers, tokenizers, `ActionChunkTrimmer`, `BinaryGripper`), `chunk_size`, and `observation_history` spec. Never hard-locks sync/async/RTC or smoothing policy.
- **`runtime.yaml` / `RobotRuntime` / `Graph` (deployment-time policy):** `mode` (`sync` / `async` / `rtc`), `request_threshold`, `smoother`, `interpolator`, `device`, `task`, `robot`, `cameras`, `fps`, and safety/telemetry nodes.

The **exact same exported package** runs unchanged across `InferenceServer`, Studio `ModelWorker`, Gym benchmarks, `lerobot-rollout` Parity Mode, and smooth async/RTC `Graph` deployments.

---

## 7. Phased Execution (Aligned with Tier-1 / Tier-2 Deployment Plan)

1. **In parallel with Tier-1 plugin parity (`T1.1`–`T1.6`):**
   - Complete plugin `manifest.json` `input_features`/`output_features`, LeRobot single-camera & full-chunk fixes, and closed-loop parity against `lerobot-rollout` / GR00T / StarVLA — all of which directly feed into the pure `InferenceModel` contract.
2. **In `openvinotoolkit/physicalai` (`#543` follow-ups):**
   - Move `ActionQueue` / `LerpSmoother`, `ObservationHistory`, and `Sync`/`Async`/`RTC` worker scheduling into `physicalai.graph` nodes (`InferenceNode`, `ActionQueueNode`, `ObservationHistoryNode`, `RTCNode`), removing `PolicySource` and the `_CallbackBus(())` workaround.
   - Replace legacy single-loop `RobotRuntime` with the lean `Graph`-backed `RobotRuntime` facade.
   - Clean up `physicalai.inference`: add optional `reset()` to `Preprocessor`/`Postprocessor`, migrate `Rldx1VtcWindowCallback` to a `Preprocessor`, make `Callback` hooks non-mutating on data (`return None`), and resolve the open team discussion on whether to drop or keep `InferenceRunner`.
3. **Standalone `inferencekit` extraction:**
   - Extract the domain-agnostic core (`InferenceModel`, `Manifest`, `RuntimeAdapter`, `Preprocessor`, `Postprocessor`, `Callback`, `[TBD] InferenceRunner`, `RemoteZenohAdapter`, OpenVINO/ONNX adapters, optional `AsyncInferQueue` support for Vision) into standalone `inferencekit`.
   - Keep `physicalai.inference.InferenceModel(_InferenceModel)` and robotics adapters/processors in `physicalai`.
