# LeRobot Policy Plugin End-to-End Validation & Enablement Plan

> **Status (`2026-12-17`):** Waves A–C (`V0`, `E1`–`E5`, `WP1`–`WP4`, `V1`) and software/simulation `WP5a` are **complete and merged** on `feat/policy-plugins` / Runtime `main` (`physicalai#547`, Studio `#1579`, `#1580`, `#1581`, `#1582`, `#1605`, `#1608`, `#1619`, `#1620`, `#1621`, `#1626`, `#1627`, and green PR `#1635`). Live tracking has moved to GitHub under Epic [#1500](https://github.com/open-edge-platform/physical-ai-studio/issues/1500), LeRobot Feature [#1647](https://github.com/open-edge-platform/physical-ai-studio/issues/1647) (`#1648`, `#1649`), and Validation Epic [#1535](https://github.com/open-edge-platform/physical-ai-studio/issues/1535). See [lerobot-plugin-and-validation-handover.md](./lerobot-plugin-and-validation-handover.md) for the up-to-date handover summary.

Orchestration plan for validating and completing the **full LeRobot policy plugin pipeline** — from dataset ingestion and **training parity with upstream `lerobot-train`**, through checkpoint/EMA/PEFT handling, multi-backend export (`native`, `openvino`, `executorch_openvino`), **Physical AI Studio Gyms & `Benchmark` closed-loop evaluation**, and the unified CLI (`pai train` → `pai export` → `pai benchmark` → `physicalai run`) — as the prerequisite companion to the [Policy Plugin Robot Deployment Execution Plan](./robot-deployment-plan.md).

This document is structured for **orchestrator-led multi-agent delegation**: every work item (`V0`, `E1`–`E6`, `V1`) defines explicit dependencies, non-overlapping file ownership, exact code-level specifications, verification commands, acceptance gates, and required handoff reports.

Related design documents and PRs:

- [Policy Plugin Robot Deployment Execution Plan](./robot-deployment-plan.md) — Tier 1 `RobotRuntime` deployment (`WP1`–`WP5`) and Tier 2 Studio application (`T2.1`–`T2.3`)
- [Policy Integration Experience](./policy-integration-experience.md)
- [ADR 0002 — Upstream-first integrations and external contributors](./0002-upstream-first-policy-integration.md)
- [ADR 0003 — Upstream APIs and dataset contracts as the source of truth](./0003-upstream-apis-as-source-of-truth.md)
- [ADR 0004 — Official checkpoints and Runtime inference adapters](./0004-official-checkpoints-and-runtime-inference.md)
- Studio PRs on `feat/policy-plugins`: `#1556` (offline golden regression suite), `#1557` (`physicalai.isolate.Worker`), `#1558` (canonical LeRobot layout + 29 LeRobot 0.7 policies), `#1559` (direct OpenVINO Tier-3 + ExecuTorch OpenVINO Tier-2 export)
- Runtime repo: [`openvinotoolkit/physicalai`](https://github.com/openvinotoolkit/physicalai) (`InferenceModel`, `PolicySource`, `RobotRuntime`, `RemoteInferenceModel`)

---

## 1. Full End-to-End Pipeline & Ownership Boundary

Before deploying LeRobot plugin policies onto physical robots (`robot-deployment-plan.md` `WP1`–`WP5`) or wiring them into Studio's GUI/backend (`T2.1`–`T2.3`), we must prove and complete the upstream-to-Studio pipeline across **Stages 1–5**:

```text
[Stage 1: Data]       Local or Hugging Face Hub LeRobot dataset (v2/v3)
        │
        ▼
[Stage 2: Train]      pai train lerobot  |  LeRobotEngine.train() / .run()
        │             Isolated envs/train/ (PyPI lerobot==0.7.0, 29 policies)
        │             Oracle: upstream `lerobot-train` (exact loss/weight + convergence parity)
        ▼
[Stage 3: Checkpoint] Native checkpoints/last/{pretrained_model, pretrained_model_ema}
        │             Full weights (model.safetensors) or PEFT adapters (adapter_model.safetensors)
        ▼
[Stage 4: Export]     pai export --engine lerobot  |  LeRobotEngine.export(...)
        │             Backends: `native` (.lerobot), `openvino` (Tier-3 .lerobot-bundle),
        │                       `executorch_openvino` (Tier-2 .lerobot-bundle)
        │             Oracle: eager PyTorch checkpoint (open-loop action parity + reset determinism)
        ▼
[Stage 5: Sim Eval]   pai benchmark  |  Studio Benchmark + Gyms (PushT, LIBERO, RoboCasa)
        │             via InferenceModel(pkg)
        │             Oracle: upstream `lerobot-eval` (matched-seed closed-loop success-rate parity)
        ▼
═══════════════════════ Owned by robot-deployment-plan.md ═══════════════════════
[Stage 6: Deploy]     RobotRuntime (`physicalai run`) / `physicalai inference serve` + RemoteInferenceModel
        │             Oracle: upstream `lerobot-rollout` (`WP1`–`WP5` + physical robot gate)
        ▼
[Stage 7: Studio App] application/backend + application/ui (Train → Registry → RuntimeSession → Zip)
                      (`T2.1`–`T2.3`)
```

### Target End-to-End CLI User Journey

Once `E1`–`E5` and `WP1`–`WP3` are complete, a user should execute the full pipeline from the CLI without custom Python glue:

```bash
# 1. Train natively via isolated LeRobot 0.7 worker
pai train lerobot --policy.type=diffusion --policy.device=cuda --dataset.repo_id=lerobot/pusht --steps=50000 --output_dir=runs/pusht_diff

# 2. Export to native, Tier-3 OpenVINO IR, or Tier-2 ExecuTorch OpenVINO
pai export --engine lerobot --ckpt_path runs/pusht_diff --backend openvino --output_dir exports/pusht_diff_ov

# 3. Benchmark closed-loop in Studio's Gyms (matching upstream lerobot-eval)
pai benchmark --benchmark physicalai.benchmark.gyms.PushTBenchmark --policy physicalai.inference.InferenceModel --ckpt_path exports/pusht_diff_ov --device CPU

# 4. Deploy onto physical or simulated robot (robot-deployment-plan.md)
physicalai run --config runtime_openvino_local.yaml
```

---

## 2. Code-Verified Gap Audit (`origin/feat/policy-plugins`)

All gaps below were verified directly against `origin/feat/policy-plugins` (`1261929a`) and PyPI `lerobot==0.7.0`.

### 2.1 Training Parity Audit (`LeRobotEngine` vs. Upstream `lerobot-train`)

**What already achieves 1:1 parity by construction:**
`plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/worker.py:train()` invokes upstream `lerobot.scripts.lerobot_train.main()` directly inside a locked PyPI `lerobot==0.7.0` environment (`envs/train/`). It does **not** reimplement the training loop, optimizer, scheduler, normalizer, or dataloader. In CLI mode (`pai train lerobot`), `update_policy` is untouched; in hosted mode (`train()` / `run()`), `_report_steps()` only reads `tracker.to_dict(use_avg=False)` and checks cooperative cancellation.

- **Existing checks:** `library/tests/regression/test_plugin.py` (5-step CPU ACT bit-identical weights between `Engine.run` and `pai train lerobot`) and `library/tests/integration/test_engine_lerobot_hf_training.py::test_native_lerobot_training_matches_engine_on_pinned_pusht` (opt-in ACT parity test on `lerobot/pusht`, `episodes=[0]`, `batch_size=1`, default `steps=1`).

**Verified training & checkpoint parity gaps (`T1`–`T7`):**

| ID     | Gap                                                                                          | Affected Files                                                                                      | Impact Today                                                                                                                                                                                                                                                                                                                                                                                     |
| ------ | -------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **T1** | **No multi-GPU / distributed training (`torchrun`, DDP, FSDP2)**                             | `plugins/policies/lerobot/.../engine/{__init__,cli}.py`; `library/src/physicalai/engine/_runner.py` | LeRobot 0.7 launches distributed runs via `torchrun --nproc-per-node=N $(which lerobot-train) --parallelism.dp_shard=N ...`. `LeRobotEngine` always spawns one Python process (`isolate.Worker` / `isolate.run_handler`) and resolves a single `device`.                                                                                                                                         |
| **T2** | **In-training sim evaluation (`--env.type=... --env_eval_freq=N`) fails**                    | `plugins/policies/lerobot/.../envs/train/uv.lock`                                                   | `gym-pusht`, `hf-libero`, `gym-aloha`, `metaworld`, and `robosuite` are absent from `envs/train/uv.lock`. Passing `--env.type=pusht --env_eval_freq=5000` raises `ModuleNotFoundError`.                                                                                                                                                                                                          |
| **T3** | **EMA checkpoints (`pretrained_model_ema/`) are ignored**                                    | `plugins/policies/lerobot/.../worker.py:166`; `engine/packaging.py:native_model_directory()`        | LeRobot 0.7 (`train_utils.save_checkpoint`) writes both `pretrained_model/` (live weights) and `pretrained_model_ema/` (EMA weights — critical for Diffusion / flow-matching convergence). `worker.py` always returns `pretrained_model` as `Run.checkpoint`, so `LeRobotEngine.export(run, ...)` silently exports non-EMA weights unless the caller manually points to `pretrained_model_ema/`. |
| **T4** | **PEFT / LoRA checkpoints train, but crash on Runtime load**                                 | `plugins/policies/lerobot/.../runtime/native.py:load()`                                             | `peft==0.22.0` is locked in `envs/train/uv.lock`, so `--peft.method_type=LORA` trains and saves `adapter_config.json` + `adapter_model.safetensors` (instead of `model.safetensors`). `LeRobotRuntimeAdapter.load()` calls `policy_class.from_pretrained(native_dir, config=config)` directly rather than LeRobot's `make_policy` / `PeftModel.from_pretrained`, so loading fails.               |
| **T5** | **`Engine.run()` blocks `--resume=true` and Hub/streaming datasets**                         | `plugins/policies/lerobot/.../engine/__init__.py:run()`                                             | `Engine.run()` unconditionally overwrites `dataset.repo_id="local"`, `dataset.root`, `output_dir`, and `policy.device`. Resuming or streaming Hub datasets only works via `cli()` or `train()`, and `train(config)` enforces an exact host `lerobot==0.7.0` match.                                                                                                                               |
| **T6** | **Train (`0.7.0`) → Export (`shoumikhin/lerobot 0.7.1`) gap & blocked remote-code policies** | `envs/{train,export}/uv.lock`; `validation.py`                                                      | 1) Cross-version train→export compatibility has not been validated across policy families.<br>2) `validation.py` blocks remote-code processor steps used by `groot` (`groot_n1_7_vlm_encode_v1`) and `wall_x` (`wall_x_tokenizer`), so those 2 of 29 policies can train in `envs/train/` but cannot be packaged or loaded in Runtime.                                                            |
| **T7** | **No convergence or multi-policy parity proof**                                              | `library/tests/integration/test_engine_lerobot_hf_training.py`                                      | Only 1–5 step ACT runs are tested. No multi-policy parity (Diffusion, SmolVLA, Pi0.5, X-VLA) and no real convergence run comparing closed-loop task success against raw `lerobot-train`.                                                                                                                                                                                                         |

### 2.2 Studio Gyms, `Benchmark`, and CLI Compatibility Audit

Studio evaluates `InferenceModel` inside `library/src/physicalai/benchmark/gyms/benchmark.py` via `_wrap_policy()` (`InferenceModelPolicyWrapper`), which calls `observation.to_numpy().to_dict(flatten=False)` and passes the result to `InferenceModel.select_action(...)`.

#### Gym-by-Gym Status Today

| Studio Gym / Benchmark                  | Observation Emitted                                                                                                              | Native `.lerobot`                           | Exported `.lerobot-bundle` (OV / ET)                  | Verified Blockers                                                                                                                                                                                                                                                                                                                                                                |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------- | ----------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`PushTGym` / `PushTBenchmark`**       | `images={"top": (1,3,96,96)}` float32 CHW, `state=(1,2)`, `task=["Push..."]`                                                     | **FAILS** (`KeyError: 'observation.image'`) | **FAILS** (`KeyError: 'observation.image'`)           | `PushTGym` wraps pixels as `images={"top": ...}` → adapters produce `observation.images.top`, whereas `lerobot/pusht` policies expect singular **`observation.image`** (verified live on `lerobot 0.7.0`). Also `num_envs > 1` crashes `InferenceModel`, and `PushTBenchmark._build_metadata()` hardcodes `BASE_SEED`/`NUM_EPISODES` instead of `self.seed`/`self.num_episodes`. |
| **`LiberoGym` / `LiberoBenchmark`**     | `images={"image": (1,3,256,256), "image2": (1,3,256,256)}` (180° rotated), `state=(1,8)`, `task=[lang]`                          | **Works** (for standard LIBERO camera keys) | **Works with caveats**                                | 1) Static traced shape lock on bundles (`LiberoGym` defaults `256×256`, upstream `LiberoEnvConfig` defaults `360×360`).<br>2) Multi-task VLA bundles: fixed-task bundles raise `ValueError` on task #2; dynamic `task_tokens` bundles require optional `tokenizers` (not in plugin base deps) for tasks absent from `known_tasks.json`.                                          |
| **`RoboCasaGym` / `RoboCasaBenchmark`** | `images={"robot0_agentview_left": ..., "robot0_agentview_right": ..., "robot0_eye_in_hand": ...}`, `state=(1,16)`, `task=[lang]` | **Blocked by venv conflict**                | **Tier-3 OpenVINO CAN work** (zero `torch`/`lerobot`) | `robocasa` + `lerobot` cannot coexist in one venv (`gyms/robocasa.py`), preventing in-process native `.lerobot`. Tier-3 OpenVINO `.lerobot-bundle` (or `RemoteInferenceModel`) runs cleanly inside `.venv-robocasa` (same static-shape / dynamic-task caveats).                                                                                                                  |
| **`GymnasiumGym` (ALOHA, MetaWorld)**   | Generic heuristic key splitting                                                                                                  | **Fragile / Missing**                       | **Fragile / Missing**                                 | No first-class `AlohaGym` or `MetaWorldGym` in Studio; generic `GymnasiumGym` does not cleanly separate nested `pixels: {cam: img}` dicts.                                                                                                                                                                                                                                       |

#### Cross-Cutting Gym, Benchmark & CLI Gaps (`B1`–`B6`)

| ID     | Gap                                                                                    | Affected Files                                                                                            | Impact Today                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------ | -------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **B1** | **Single-camera key mismatch (`PushTGym` `images.top` vs `observation.image`)**        | `library/src/physicalai/gyms/pusht.py`; `plugins/policies/lerobot/.../runtime/{native,bundle}.py`         | Breaks both native and bundle LeRobot PushT models in `PushTGym`/`PushTBenchmark`. Directly overlaps with `robot-deployment-plan.md` **G2** (bare `images: ndarray` from `PolicySource`).                                                                                                                                                                                                                           |
| **B2** | **No plugin support in `physicalai export` CLI**                                       | `library/src/physicalai/cli/export.py`                                                                    | Hardcodes Lightning `policy_class.load_from_checkpoint()` → `policy.export()`. Exporting LeRobot (or any plugin) requires custom Python code.                                                                                                                                                                                                                                                                       |
| **B3** | **`physicalai benchmark` CLI missing `--device`/`--backend` and leaks Tier-2 workers** | `library/src/physicalai/cli/{benchmark,_policy}.py`                                                       | `load_policy()` instantiates `InferenceModel(ckpt_path)` with no device/backend/adapter options; `benchmark.py:run()` never calls `policy.close()` in `finally:`, leaking `executorch_openvino` (and GR00T/StarVLA) `isolate.Worker` subprocesses.                                                                                                                                                                  |
| **B4** | **Sim-to-real observation & action-shape quirks in `Benchmark` / `rollout`**           | `library/src/physicalai/benchmark/gyms/benchmark.py`; `library/src/physicalai/eval/rollout/functional.py` | 1) `_wrap_policy` sends nested `images` plus 10+ `None` fields (diverges from `PolicySource`).<br>2) `InferenceModelPolicyWrapper.select_action()` returns 1-D `(action_dim,)`; `run_rollout_loop` runs `action.squeeze(0)` when `batch_size == 1`, collapsing `action_dim == 1` to a 0-D scalar.<br>3) `PushTBenchmark(num_envs > 1)` hits a cryptic shape error inside `InferenceModel` / `LeRobotBundleAdapter`. |
| **B5** | **Unverified `n_action_steps` default on `.lerobot-bundle` export**                    | `plugins/policies/lerobot/.../engine/__init__.py` (`LeRobotExportOptions`)                                | `n_action_steps` defaults to `None`. If `lerobot-export` outputs the full `chunk_size` / `horizon` rather than `config.n_action_steps`, exported bundles silently execute longer action horizons than native PyTorch in closed-loop eval and on robots.                                                                                                                                                             |
| **B6** | **Dynamic multi-task VLA bundles require unlisted `tokenizers` package**               | `plugins/policies/lerobot/pyproject.toml`; `runtime/openvino.py:_TaskEncoder`                             | Tier-3 OpenVINO bundles with `task_tokens` work for tasks pre-baked into `known_tasks.json`, but any unseen LIBERO/RoboCasa prompt fails unless `tokenizers` is installed.                                                                                                                                                                                                                                          |

### 2.3 Cross-Reference to `robot-deployment-plan.md` Gaps (`G1`–`G5`)

To avoid duplicated work across agents:

| `robot-deployment-plan.md` Gap / WP                                                  | Intersection with This Plan                                                                                                                                               | Unified Owner                                            |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| **G1** (Empty manifest features & `chunk_size`) / **WP1** + **WP2**                  | `WP1` (`openvinotoolkit/physicalai`) runs in Wave 1 in parallel with `E1`–`E3`; manifest population in LeRobot (`WP2`) is consolidated into **`E4`**.                     | `WP1` (Runtime agent) → **`E4`** (LeRobot Runtime agent) |
| **G2** (Single-camera bare `"images"` from `PolicySource`) / **WP2**                 | Same root cause as **B1** (`PushTGym` `images={"top": ...}` → `observation.image`). Solved together cleanly in **`E4`**.                                                  | **`E4`**                                                 |
| **G3** (Chunking & history ownership) / **WP2**                                      | Interacts with **B5** (`n_action_steps` default) and `Benchmark`'s `InferenceModel.select_action()` buffering. Solved together in **`E4`**.                               | **`E4`**                                                 |
| **G4** / **G5** (Zenoh remote serve, CLI `--backend`, `close()`) / **WP1** + **WP3** | Mirrors **B3** (`cli/benchmark.py` missing `close()`). `WP1`/`WP3` fix `physicalai inference serve`; **`E3`** fixes `physicalai benchmark` and `physicalai export`.       | `WP1`/`WP3` + **`E3`**                                   |
| **WP4** + **WP5** (`RobotRuntime` CI contract + `lerobot-rollout` parity + HW gate)  | **`E5`** + **`V1`** prove training parity, 3-backend export parity, and Studio Gym vs `lerobot-eval` closed-loop parity **before** `WP5` runs physical hardware rollouts. | **`E5`** + **`V1`** → `WP4` → `WP5`                      |

---

## 3. Orchestrator Governance & Multi-Agent Operating Protocol

### 3.1 Execution DAG & Parallel Waves

```text
STAGE A — Empirical Baseline Spike (GPU Workstation: CUDA RTX A6000 / XPU)
  [V0: Empirical E2E Baseline Validation Spike]
       │  Outputs: baseline JSON/MD report (losses, weights, export parity,
       │           n_action_steps check, PushT/LIBERO eval baseline)
       ▼
STAGE B — Implementation Waves (Strict Disjoint File Ownership)
  ┌────────────────────────────────────────────────────────────────────────┐
  │ WAVE 1 — ALL 4 AGENTS RUN IN PARALLEL (ZERO FILE OVERLAP!)            │
  │   • [E1] Plugin Training, EMA & PEFT Parity     (plugins/.../lerobot) │
  │   • [E2] Studio Gyms, Benchmark & Rollout Fixes (library/.../{gyms,   │
  │                                                  benchmark,eval})     │
  │   • [E3] Studio CLI Pipeline (export+benchmark) (library/.../cli)     │
  │   • [WP1] Runtime Contract Fixes                (openvinotoolkit/     │
  │          (per robot-deployment-plan.md)          physicalai repo)     │
  └──────────────────────────┬─────────────────────────────────────────────┘
                             │  (Merge E1 + WP1 before starting E4)
                             ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ WAVE 2 — SINGLE OWNER FOR LEROBOT MANIFEST & ADAPTERS                 │
  │   • [E4] Unified LeRobot Manifest, Single-Cam (PushT + PolicySource), │
  │          Chunking/History & Export Defaults (absorbs WP2!)            │
  └──────────────────────────┬─────────────────────────────────────────────┘
                             │  (Merge E2 + E3 + E4 before Wave 3)
                             ▼
  ┌────────────────────────────────────────────────────────────────────────┐
  │ WAVE 3 — PARALLEL VERIFICATION & DEPLOYMENT PREP                      │
  │   • [E5] Automated E2E Pipeline, Closed-Loop Sim Parity & Regression  │
  │   • [WP3 + WP4] Runtime Pin, Zenoh Remote Serving & RobotRuntime CI   │
  │   • [E6] (Optional / Scope-Gated) Multi-GPU torchrun & In-Train Eval  │
  └──────────────────────────┬─────────────────────────────────────────────┘
                             ▼
STAGE C — Sign-Off Gates
  [V1: E2E Pipeline Sign-Off Gate]   (Train + Export + Studio Gyms vs lerobot-eval + CLI)
       │
       ▼
  [WP5: lerobot-rollout vs RobotRuntime Parity + Physical Robot HW Gate]
       │
       ▼
  [T2.1–T2.3: Studio Backend & UI Integration (robot-deployment-plan.md)]
```

### 3.2 File Ownership & Conflict-Avoidance Matrix

Each sub-agent works in its own `git worktree` branched from `origin/feat/policy-plugins` (or `openvinotoolkit/physicalai` `main` for `WP1`). Agents **must not modify files outside their owned paths** without orchestrator approval.

| Task                  | Repo / Base Branch                      | Owned Paths (Read/Write)                                                                                                                                                                                                                                                               | Explicitly Out of Scope (Do Not Touch)                                       |
| --------------------- | --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| **`V0`**              | `studio` (`origin/feat/policy-plugins`) | Validation scripts / scratch reports only (no production code edits)                                                                                                                                                                                                                   | All `src/` files                                                             |
| **`E1`**              | `studio` (`origin/feat/policy-plugins`) | `plugins/policies/lerobot/src/.../{worker.py,engine/__init__.py` (`run()` only), `engine/packaging.py` (checkpoint discovery), `runtime/native.py` (`load()` PEFT), `validation.py`}, `plugins/policies/lerobot/tests/{test_worker,test_engine,test_packaging,test_runtime_native}.py` | `runtime/bundle.py`, `runtime/openvino.py`, `library/`                       |
| **`E2`**              | `studio` (`origin/feat/policy-plugins`) | `library/src/physicalai/gyms/pusht.py`, `library/src/physicalai/benchmark/gyms/{benchmark.py,pusht/pusht.py}`, `library/src/physicalai/eval/rollout/functional.py`, `library/tests/unit/{gyms/test_pusht.py,benchmark/test_benchmark.py,eval/}`                                        | `library/src/physicalai/cli/`, `plugins/policies/lerobot/`                   |
| **`E3`**              | `studio` (`origin/feat/policy-plugins`) | `library/src/physicalai/cli/{export.py,benchmark.py,_policy.py,_help.py}`, `library/tests/unit/cli/test_cli.py`                                                                                                                                                                        | `library/src/physicalai/{gyms,benchmark,eval}/`, `plugins/policies/lerobot/` |
| **`WP1`**             | `openvinotoolkit/physicalai` (`main`)   | `src/physicalai/inference/{manifest,model}.py`, `src/physicalai/runtime/action_sources/policy.py`, `src/physicalai/cli/inference.py`, `tests/unit/{inference,runtime}/`                                                                                                                | `physical-ai-studio` repo                                                    |
| **`E4`** _(Wave 2)_   | `studio` (after `E1` + `WP1`)           | `plugins/policies/lerobot/pyproject.toml`, `plugins/policies/lerobot/src/.../{engine/__init__.py,engine/packaging.py,runtime/{native,bundle,openvino}.py}`, `plugins/policies/lerobot/tests/`                                                                                          | `library/src/physicalai/`, `application/`                                    |
| **`E5`** _(Wave 3)_   | `studio` (after `E2` + `E3` + `E4`)     | `library/tests/regression/test_plugin.py`, `library/tests/regression/golden/plugin-lerobot-*.json`, `library/tests/integration/test_lerobot_e2e_pipeline.py`                                                                                                                           | Production `src/` (report bugs back to orchestrator!)                        |
| **`E6`** _(Optional)_ | `studio` (after `E1` + `E4`)            | `library/src/physicalai/engine/_runner.py`, `plugins/policies/lerobot/.../{engine/,envs/train/}`, optional `library/src/physicalai/gyms/aloha.py`                                                                                                                                      | `application/`                                                               |

### 3.3 Non-Negotiable Engineering Guardrails (All Sub-Agents)

1. **Zero regressions on existing first-party policies** (`ACT`, `SmolVLA`, `Pi0.5`, `XR0`, `RLDX1`, `MolmoAct2`, `Diffusion`) and on `library/tests/regression/` (`pytest tests/regression -m "regression and not integration"` must pass untouched).
2. **Tier-3 torch-free boundary:** `plugins/policies/lerobot` base package (`physicalai_lerobot_policy_plugin.runtime.{__init__,bundle,openvino}`) and manifest writing (`engine/packaging.py`) must import **zero `torch`**, **zero `lerobot`**, and **zero `physicalai-train`**.
3. **Security & SDL hygiene** (per `library/docs/development/security.md`): No `shell=True`, no symlinks or path traversal in packaged checkpoints/bundles/PEFT adapters, preserve `validation.py` allowlists, pin every external Hub model/dataset to an immutable commit SHA in tests.
4. **Repo hygiene & commits:** Run `prek run --all-files library/` (and plugin tests), use Conventional Commits, and sign commits (`git commit -s -S`).

### 3.4 Required Sub-Agent Handoff Report Format

Every sub-agent must return a concise report to the orchestrator in this exact schema before the orchestrator merges or triggers the next wave:

```markdown
### Handoff Report: <TASK_ID>

- **Branch / Commit:** `<branch>` @ `<sha>`
- **Files Modified / Created:** `<list>`
- **Key Decisions / Deviations:** `<any deviation from spec or discovered constraint>`
- **Verification Commands & Results:** `<exact commands + pass/fail counts + quantitative parity numbers>`
- **Regression Checks:** `<first-party regression + prek status>`
- **Unblocks / Follow-up Notes for Downstream Agents:** `<e.g., exact behavior observed for E4/E5>`
```

---

## 4. Detailed Delegable Task Specifications

---

### Task `V0` — Empirical E2E Baseline Validation Spike

- **Wave:** Stage A (run first; guides `E1`–`E4`)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins` (dedicated temporary worktree; **read-only against `src/`**)
- **Depends On:** None
- **Unblocks:** Final confirmation of `E1` and `E4` parameters (specifically `n_action_steps`, `lerobot 0.7.0 → 0.7.1` export compatibility, EMA/PEFT behavior, and PushT/LIBERO baseline SR)
- **Hardware Required:** CUDA GPU workstation (e.g., RTX A6000) or Intel XPU; Hugging Face Hub access (cache datasets under `HF_LEROBOT_HOME`)

#### Objective

Empirically execute the **current** LeRobot plugin end-to-end on real datasets, real exports, and real gyms to collect ground-truth baseline numbers and confirm every failure mode before Wave 1/2 edits begin.

#### Experiments to Run

1. **V0.1 — Exact Training Parity (`lerobot-train` vs `LeRobotEngine` vs `pai train lerobot`):**
   - Run existing parity test with 20 deterministic CUDA steps on `lerobot/pusht` (ACT):

     ```bash
     PHYSICALAI_RUN_LEROBOT_INTEGRATION=1 \
     PHYSICALAI_LEROBOT_DEVICE=cuda \
     PHYSICALAI_LEROBOT_TEST_STEPS=20 \
     uv run --project library --extra cu132 --extra tests --extra lerobot \
       pytest library/tests/integration/test_engine_lerobot_hf_training.py::test_native_lerobot_training_matches_engine_on_pinned_pusht -s
     ```

   - Repeat the same 20-step exact loss + weight comparison for **Diffusion** on `lerobot/pusht` (`b1c3ecbae7f244acc039a3dbc255a00dad1372b9`) and **SmolVLA** on a pinned LIBERO micro-slice (5–10 steps, `episodes=[0]`).
   - Run two targeted feature probes through `LeRobotEngine.cli()` / `train()` (5 steps each):
     - **EMA probe:** Diffusion with `--ema` enabled → verify whether `checkpoints/last/pretrained_model_ema/` is created and confirm what `Run.checkpoint` returns.
     - **PEFT probe:** SmolVLA (or ACT) with `--peft.method_type=LORA` → verify checkpoint layout (`adapter_config.json`, `adapter_model.safetensors`) and record exact error when calling `LeRobotEngine.export(..., backend="native")` + `Engine.load(...)`.
2. **V0.2 — Convergence Parity Check (`lerobot/pusht`):**
   - Train one real policy (e.g., **Diffusion** or **ACT** on `lerobot/pusht` with identical seed, hyperparameters, and budget sufficient for non-trivial PushT success — e.g. 5k–20k steps on A6000, or fine-tuning a pinned checkpoint) through **both** raw `lerobot-train` (inside the prepared `TRAIN_ENV`) and `pai train lerobot`.
   - Record loss curve milestones (step 1, 100, 1k, final), wall-clock throughput (`samples_per_s`), and final weight diff.
3. **V0.3 — Train (`0.7.0`) → Export (`0.7.1`) Parity Across All 3 Backends:**
   - Take the freshly trained ACT, Diffusion, and SmolVLA checkpoints from V0.1/V0.2 and export each via `LeRobotEngine.export(ckpt, out, backend=...)` for:
     - `backend="native"` (`.lerobot`)
     - `backend="openvino"` (`.lerobot-bundle`, Tier 3 CPU)
     - `backend="executorch_openvino"` (`.lerobot-bundle`, Tier 2 CPU)
   - **Critical question to answer for `E4`:** For an ACT policy trained with `chunk_size=100, n_action_steps=50` (and Diffusion with `horizon=16, n_action_steps=8`), inspect `export.json` and `bundle_model.predict_action_chunk(obs).shape` when exported with default `n_action_steps=None`. Record whether `lerobot-export` emits `chunk_size` (100 / 16) or `n_action_steps` (50 / 8)!
   - Measure open-loop max abs diff vs eager PyTorch on 10 real dataset frames across an episode `reset()`, and verify `torch_loaded == False` for both bundle backends.
4. **V0.4 — Studio Gyms vs Upstream `lerobot-eval` Baseline:**
   - Using pinned pretrained `lerobot/diffusion_pusht` (`84a7c23178445c6bbf7e1a884ff497017910f653`) and/or the V0.2 checkpoint:
     - Run upstream `lerobot-eval` on `pusht` (10 episodes, seed 100000) as the golden oracle SR.
     - Run Studio `PushTBenchmark(num_episodes=10, num_envs=1, seed=100000)` on the `.lerobot` and `.lerobot-bundle` exports → confirm exact traceback (`KeyError: 'observation.image'`).
     - Run `PushTBenchmark(num_episodes=10, num_envs=4)` → confirm exact traceback for vectorized envs.
   - Using a pinned LIBERO checkpoint (e.g., SmolVLA or ACT trained on `HuggingFaceVLA/libero`) if available:
     - Run `lerobot-eval --env.type=libero` vs Studio `LiberoBenchmark` (3 tasks × 5 episodes, matched seeds) on `native` and `openvino` bundles; record SR delta, resolution behavior, and multi-task prompt tokenization behavior.

#### Acceptance Criteria & Handoff Artifact

- Produce a structured markdown + JSON report (`v0-baseline-report.md` / `.json`) attached to the orchestrator thread containing:
  1. Exact loss/weight parity table (ACT, Diffusion, SmolVLA).
  2. Exact EMA & PEFT probe findings (saved files + failure tracebacks).
  3. Exact `chunk_length` vs `n_action_steps` finding for `E4`.
  4. 3-backend export matrix (Pass/Fail, open-loop max diff, latency, `torch_loaded`).
  5. `lerobot-eval` oracle SR vs Studio `PushTBenchmark` / `LiberoBenchmark` baseline results & exact failure tracebacks.

---

### Task `E1` — LeRobot Plugin Training, EMA & PEFT Parity Fixes

- **Wave:** Wave 1 (parallel with `E2`, `E3`, `WP1`)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins`
- **Depends On:** `V0` (for confirming exact EMA/PEFT checkpoint layouts in `lerobot 0.7.0`)
- **Unblocks:** `E4`, `E5`
- **Hardware Required:** CPU (unit tests) + optional GPU for smoke verification

#### Objective

Close training-to-checkpoint parity gaps **T3** (EMA checkpoints), **T4** (PEFT/LoRA loading), and **T5** (`Engine.run()` resume & Hub dataset flexibility) in `plugins/policies/lerobot`.

#### Exact Files to Touch

- **Modify:**
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/worker.py`
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/engine/__init__.py` (`run()` and `export()` EMA selection only; do **not** modify bundle manifest logic owned by `E4`)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/engine/packaging.py` (`native_model_directory()` and `package_lerobot_checkpoint()` only; do **not** change `_write_native_manifest` / `_write_bundle_manifest` schemas owned by `E4`)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/runtime/native.py` (`load()` and `_native_model_directory()` for PEFT support only; do **not** modify `_to_lerobot_batch()` or chunking owned by `E4`)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/validation.py` (PEFT `adapter_config.json` safety checks)
  - `plugins/policies/lerobot/tests/{test_worker.py,test_engine.py,test_packaging.py,test_runtime_native.py}`
- **Do NOT touch:** `runtime/bundle.py`, `runtime/openvino.py`, `library/`

#### Technical Specification

1. **EMA Checkpoint Support (T3):**
   - In `worker.py:train()`: after `lerobot_train.main()`, check for `checkpoints/last/pretrained_model_ema` alongside `checkpoints/last/pretrained_model`.
     - If `cfg.ema` is enabled and `pretrained_model_ema` exists (and is a valid dir with `config.json`), verify whether `Run.checkpoint` should prefer `pretrained_model_ema` when `cfg.ema` is active OR expose a clean explicit selector `prefer_ema: bool = True` in `native_model_directory(source, *, prefer_ema: bool = False)` and `LeRobotEngine.export(..., use_ema: bool | None = None)`.
     - **Recommended clean, backward-compatible behavior:** Keep `Run.checkpoint` pointing to `pretrained_model_ema` if `ema` is enabled and `pretrained_model_ema/config.json` exists (matching LeRobot's own eval/publish rule that EMA weights are the evaluated artifact), **or** keep `Run.checkpoint` on `pretrained_model` and let `native_model_directory(source, use_ema=...)` resolve `pretrained_model_ema` automatically when `use_ema=True` (and when `use_ema=None`, check `train_config.json` to see if EMA was enabled). Document the exact precedence clearly and keep explicit `.../pretrained_model` or `.../pretrained_model_ema` paths respected verbatim!
2. **PEFT / LoRA Safe Packaging & Runtime Loading (T4):**
   - In `validation.py`: add `validate_peft_adapter_config(model_dir: Path)`:
     - When `adapter_config.json` is present: reject symlinks, verify valid JSON object, verify `adapter_model.safetensors` exists inside `model_dir` (no symlinks / path traversal), and validate `base_model_name_or_path` (must be a safe HF repo_id or existing local path with no traversal; reject arbitrary remote code execution).
   - In `engine/packaging.py:package_lerobot_checkpoint()`: call `validate_peft_adapter_config(native_dir)` when `adapter_config.json` is present, and copy all adapter files verbatim under `<policy>.lerobot/pretrained_model/`.
   - In `runtime/native.py:load()`:
     - If `(native_dir / "adapter_config.json").is_file()`: validate via `validate_peft_adapter_config(native_dir)`, then load the base model + PEFT adapter using LeRobot's official PEFT loading path (`PeftConfig.from_pretrained` + `policy_class.from_pretrained(base)` + `PeftModel.from_pretrained(policy, native_dir)` or `lerobot.policies.factory.make_policy`), move to `self.device`, set `.eval()`.
     - Note clearly in `LeRobotEngine.export(..., backend="openvino" | "executorch_openvino")` what happens with PEFT checkpoints (either verify `lerobot-export` supports PEFT directly or raise a clear actionable error telling the user to merge adapter weights first if unsupported).
3. **`LeRobotEngine.run()` Resume & Dataset Flexibility (T5):**
   - Support resuming in `run()` when `settings.get("resume")` is truthy (do not clobber conflicting flags; pass `--config_path` cleanly if provided).
   - When `dataset` is `None` (or when `settings` explicitly passes `dataset.repo_id` with a Hub repo_id and `dataset` is not overriding a local path), preserve backward compatibility with the existing signature `run(settings, *, dataset: Path, output_dir: Path, device: str, ...)` while ensuring local overrides never silently corrupt `--resume=true` runs.

#### Verification Commands & Acceptance Criteria

```bash
uv run --project library --extra cpu --extra tests --extra lerobot \
  pytest plugins/policies/lerobot/tests library/tests/unit/engine -v
prek run --all-files library/ plugins/policies/lerobot/
```

- Unit tests cover:
  - EMA checkpoint resolution (both automatic via `Run` / run directory and explicit `pretrained_model` vs `pretrained_model_ema`).
  - PEFT checkpoint validation (valid adapter passes; symlink / missing `adapter_model.safetensors` / invalid JSON rejected) and native `LeRobotRuntimeAdapter.load()` + `predict()` + `reset()` on a tiny PEFT-wrapped checkpoint.
  - `Engine.run()` with `--resume=true` produces valid non-conflicting CLI flags.
- Zero `torch`/`lerobot` imported at module top-level in `packaging.py` or `validation.py`.

---

### Task `E2` — Studio Gyms, `Benchmark`, and Rollout Compatibility for Policy Plugins

- **Wave:** Wave 1 (parallel with `E1`, `E3`, `WP1`)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins`
- **Depends On:** None (can start immediately in parallel with `E1`/`E3`/`WP1`)
- **Unblocks:** `E5`, `V1`
- **Hardware Required:** CPU

#### Objective

Fix all Studio-side Gym, `Benchmark`, and rollout loop issues (**B1** gym side, **B4**) so `PushTGym`, `LiberoGym`, `RoboCasaGym`, and `Benchmark.evaluate(InferenceModel(...))` work cleanly and consistently with policy plugins while keeping 100% backward compatibility with first-party policies.

#### Exact Files to Touch

- **Modify:**
  - `library/src/physicalai/gyms/pusht.py`
  - `library/src/physicalai/benchmark/gyms/pusht/pusht.py`
  - `library/src/physicalai/benchmark/gyms/benchmark.py`
  - `library/src/physicalai/eval/rollout/functional.py`
  - `library/tests/unit/gyms/test_pusht.py`
  - `library/tests/unit/benchmark/test_benchmark.py`
  - `library/tests/unit/eval/` (add/extend rollout unit tests)
- **Do NOT touch:** `library/src/physicalai/cli/`, `plugins/policies/lerobot/`

#### Technical Specification

1. **`PushTGym` & `PushTBenchmark` (`library/src/physicalai/gyms/pusht.py`, `benchmark/gyms/pusht/pusht.py`):**
   - Add optional `camera_keys: list[str] | None = None` parameter to `PushTGym.__init__()` (defaulting to `["top"]` so every existing first-party test and policy stays 100% unchanged) and pass `camera_keys=self.camera_keys` in `PushTGym.to_observation()`.
   - Also forward optional `camera_keys: list[str] | None = None` through `PushTBenchmark.__init__()` and set `self.frame_key = self.camera_keys[0]` (matching the active camera key for video recording).
   - **Fix metadata bug in `PushTBenchmark._build_metadata()`:** Replace hardcoded `"seed": BASE_SEED, "num_episodes": NUM_EPISODES` with `"seed": self.seed, "num_episodes": self.num_episodes` so results JSON/CSV reflect the actual evaluated run!
2. **`Benchmark._wrap_policy()` (`library/src/physicalai/benchmark/gyms/benchmark.py`):**
   - Strip `None`-valued metadata entries from `np_inputs = {k: v for k, v in observation.to_numpy().to_dict(flatten=False).items() if v is not None}` before calling `self._inf_model.select_action(np_inputs)`.
     - Verify this preserves existing `TestWrapPolicy` and every first-party `InferenceModel` preprocessor (which ignores absent optional keys and matches `PolicySource` behavior).
   - Fail fast with a clear, actionable `ValueError` if `observation.batch_size > 1` is passed to `InferenceModelPolicyWrapper.select_action()` (e.g., `"InferenceModel evaluation currently supports single-environment gyms (num_envs=1); got batch_size=8. Set num_envs=1 on the benchmark."`), replacing the opaque downstream adapter/tensor shape error on `PushTBenchmark(num_envs=8)`.
   - Keep `InferenceModelPolicyWrapper.select_action()` returning `torch.from_numpy(action)` (backward-compatible with `TestWrapPolicy`).
3. **`run_rollout_loop()` Action Shape Guard (`library/src/physicalai/eval/rollout/functional.py`):**
   - Change line 329 from:

     ```python
     step_action = action.squeeze(0) if batch_size == 1 else action
     ```

     to:

     ```python
     step_action = action.squeeze(0) if batch_size == 1 and action.ndim >= 2 and action.shape[0] == 1 else action
     ```

     so 1-D actions from `InferenceModel` with `action_dim == 1` (`shape == (1,)`) are **not** collapsed to 0-D scalars, while batched `(1, action_dim)` actions from PyTorch `Policy` still squeeze identically to `(action_dim,)`.
4. **Ensure `Benchmark.evaluate()` works seamlessly with `LiberoGym`, `PushTGym`, and `RoboCasaGym`:**
   - Verify `task` (`list[str]`), `images` (`dict[str, ndarray]`), and `state` (`ndarray`) pass cleanly through `_wrap_policy` into mock `InferenceModel` for all three gym observation structures.

#### Verification Commands & Acceptance Criteria

```bash
uv run --project library --extra cpu --extra tests \
  pytest library/tests/unit/gyms/test_pusht.py \
         library/tests/unit/benchmark/test_benchmark.py \
         library/tests/unit/eval/ \
         library/tests/regression -m "regression and not integration" -v
prek run --all-files library/
```

- All existing unit & first-party regression tests pass with zero modifications to existing assertions.
- New unit tests verify:
  - `PushTGym(camera_keys=...)` and `PushTBenchmark` metadata reflect actual `seed`/`num_episodes`.
  - `_wrap_policy` strips `None` fields, rejects `batch_size > 1` with a clear `ValueError`, and propagates `reset()`.
  - `run_rollout_loop` handles 1-D `(1,)` actions (`action_dim == 1`) from `InferenceModel` without collapsing to 0-D.

---

### Task `E3` — End-to-End CLI Pipeline for Policy Plugins (`pai export` & `pai benchmark`)

- **Wave:** Wave 1 (parallel with `E1`, `E2`, `WP1`)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins`
- **Depends On:** None
- **Unblocks:** `E5`, `V1`
- **Hardware Required:** CPU

#### Objective

Complete the Studio CLI pipeline (**B2**, **B3**) so users can run `pai train <engine>` → `pai export --engine <engine>` → `pai benchmark` seamlessly for LeRobot (and future policy plugins like GR00T/StarVLA) with zero leaked Tier-2 worker processes and full backward compatibility for Lightning policies.

#### Exact Files to Touch

- **Modify:**
  - `library/src/physicalai/cli/export.py`
  - `library/src/physicalai/cli/benchmark.py`
  - `library/src/physicalai/cli/_policy.py`
  - `library/src/physicalai/cli/_help.py`
  - `library/tests/unit/cli/test_cli.py`
- **Do NOT touch:** `library/src/physicalai/{gyms,benchmark,eval,engine}/`, `plugins/policies/lerobot/`

#### Technical Specification

1. **Add Engine/Plugin Export Mode to `library/src/physicalai/cli/export.py` (B2):**
   - Keep existing Lightning mode **100% backward-compatible**:

     ```bash
     physicalai export --policy physicalai.policies.ACT --ckpt_path model.ckpt --backend openvino --output_dir exports/act
     ```

   - Add mutually exclusive `--engine <framework>` option (discovering engines via `physicalai.engine.Engine.get(cfg.engine)` without importing heavy frameworks at parser-build time!):

     ```bash
     physicalai export --engine lerobot --ckpt_path runs/act --backend openvino --output_dir exports/act_ov \
       [--export_options.task "..."] [--export_options.quantize fp16] [--export_options.n_action_steps 50] ...
     ```

     - Specifically:
       - Make `--policy` optional in the parser and validate in `run()` that **exactly one** of `--policy` or `--engine` is provided (clear `ValueError` otherwise).
       - Accept optional `--export_options` (dict/YAML mapping or key=value pairs, e.g., `--export_options '{"quantize": "fp16", "n_action_steps": 50}'` or `jsonargparse` dict flags `--export_options.quantize=fp16`) and optional `--interpreter <Path>`, forwarded to `engine_class.export(cfg.ckpt_path, cfg.output_dir, backend=cfg.backend, interpreter=cfg.interpreter, **export_options)` (only pass `interpreter` when set, so engines without an `interpreter` kwarg remain compatible).
       - Validate `--backend` dynamically via the engine (do not hardcode `onnx/openvino/executorch/torch` in `export.py`; allow `native`, `openvino`, `executorch_openvino`, etc.).
       - Keep `print_help()` lightweight (zero `torch`/plugin imports) and document both Lightning and `--engine` examples in `_help.py`.
2. **Enhance `library/src/physicalai/cli/benchmark.py` & `_policy.py` (B3):**
   - In `benchmark.py:build_parser()`: add optional:
     - `--device` (`str | None`, default `None`) — forwarded to `InferenceModel(..., device=device)` (or `policy.to(device)` for PyTorch policies).
     - `--backend` (`str | None`, default `None`) — forwarded to `InferenceModel(..., backend=backend)`.
     - `--model_kwargs` (`dict[str, Any] | None`, default `None`) — optional adapter kwargs forwarded to `InferenceModel(...)` (e.g. `verify`, `cache_dir`, `task`, `offline`).
   - In `_policy.py:load_policy()`: accept optional `device: str | None = None`, `backend: str | None = None`, `model_kwargs: dict[str, Any] | None = None` with backward-compatible defaults (`load_policy(policy_path, ckpt_path)` continues working identically for existing callers!).
     - When `is_inference_model`: pass non-`None` `backend`, `device`, and `**(model_kwargs or {})` to `InferenceModel(ckpt_path, ...)`.
   - **Fix Tier-2 worker leak in `benchmark.py:run()`:** Inside `finally:`, close the policy if `hasattr(policy, "close") and callable(policy.close)` (in addition to closing all `benchmark.gyms`), wrapping each cleanup so one failure cannot prevent others from closing.

#### Verification Commands & Acceptance Criteria

```bash
uv run --project library --extra cpu --extra tests \
  pytest library/tests/unit/cli/test_cli.py library/tests/unit/engine/test_cli.py -v
prek run --all-files library/
```

- All existing CLI unit tests pass unchanged (`TestRegister`, `TestHelp`, `TestConfigParsing`, `TestDispatch`).
- New unit tests verify:
  - `physicalai export --engine lerobot ...` dispatches to `Engine.get("lerobot").export(...)` with `backend` and `export_options`.
  - Passing both `--policy` and `--engine` (or neither) raises a clear `ValueError`.
  - `physicalai benchmark` forwards `--device`, `--backend`, and `--model_kwargs` to `InferenceModel(...)` and calls `policy.close()` even when `benchmark.evaluate()` raises an exception.
  - `physicalai export --help` and `physicalai benchmark --help` execute with zero `torch`/`lerobot` imports.

---

### Task `E4` — Unified LeRobot Manifest, Single-Camera, Chunking & Export Defaults _(Consolidates `robot-deployment-plan.md` `WP2`)_

- **Wave:** Wave 2 (starts after **`E1`** and **`WP1`** are merged!)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins` (rebased onto `E1` + pinned to `WP1` commit of `openvinotoolkit/physicalai`)
- **Depends On:** `V0`, `E1`, `WP1` (from `robot-deployment-plan.md`)
- **Unblocks:** `E5`, `WP3`, `WP4`, `WP5`, `V1`
- **Hardware Required:** CPU (unit tests) + optional GPU/OpenVINO check

#### Objective

Deliver **all** LeRobot manifest, single-camera, chunking/history, and export-default contract fixes in **one cohesive PR** — resolving `robot-deployment-plan.md` **G1/G2/G3 (`WP2`)** **and** this plan's **B1** (`PushTGym` 1-cam compatibility), **B5** (`n_action_steps` default), and **B6** (dynamic task `tokenizers` ergonomics) simultaneously with zero merge conflicts.

#### Exact Files to Touch

- **Modify:**
  - `plugins/policies/lerobot/pyproject.toml` (pin `physicalai` to `WP1` rev; evaluate lightweight `tokenizers` dependency/extra for **B6**)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/engine/__init__.py` (`LeRobotExportOptions` / `n_action_steps` resolution)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/engine/packaging.py` (populate `manifest.json` `input_features`, `output_features`, `ModelSpec.chunk_size`)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/runtime/native.py` (1-cam resolution + safe stateless `predict_action_chunk()` vs stateful `select_action()`)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/runtime/bundle.py` (1-cam resolution + history/carry guard)
  - `plugins/policies/lerobot/src/physicalai_lerobot_policy_plugin/runtime/openvino.py` (clear error message pointing to `tokenizers` install when unseen task prompt arrives)
  - `plugins/policies/lerobot/tests/{test_packaging.py,test_runtime_native.py,test_runtime_bundle.py}`
  - `library/uv.lock` (only if `pyproject.toml` pin changes — coordinate with `WP3` if Runtime pin bumps)
- **Do NOT touch:** `library/src/physicalai/`, `application/`

#### Technical Specification

1. **Populate `manifest.json` (`input_features`, `output_features`, `ModelSpec.chunk_size`) — Zero `torch`/`lerobot` Import (G1):**

   - **Native (`.lerobot`) in `packaging.py:_write_native_manifest()`:**
     - Parse `pretrained_model/config.json` directly with `json.loads`:
       - Map `input_features`: `observation.state` → `InferenceFeature(ftype=STATE, name="state", shape=...)`; visual keys (`observation.image` → `"images"` or `observation.images.<cam>` → `"images.<cam>"` preserving training camera order for `InferenceModel._order_cameras()`).
       - Map `output_features`: `action` → `InferenceFeature(ftype=ACTION, name="action", shape=...)`.
       - Compute `effective_chunk_size`: `n_action_steps` for stateless chunkers (`n_obs_steps <= 1`, `temporal_ensemble_coeff is None`, `n_action_steps > 1`), else `1`. Set `ModelSpec(chunk_size=effective_chunk_size, ...)`.
   - **Bundle (`.lerobot-bundle`) in `packaging.py:_write_bundle_manifest()`:**
     - Derive `input_features`, `output_features`, and `chunk_size` from `export.json` + `test.safetensors` header (using `safetensors` header read — zero `torch`/`lerobot`!).
     - Strip leading tick axis when `history`/`carry`/`first_runs` is non-empty.
     - Add `LANGUAGE` `"task"` feature when `task_tokens` (or non-empty `task`) is declared.
     - Set `chunk_size = 1` when `history` is non-empty, else `min(bundle_chunk_len, n_action_steps)` (or `bundle_chunk_len` when `n_action_steps is None`).
   - Emit `ComponentSpec` (`class_path` + `init_args`) directly compatible with Studio's `application/backend/src/runtime_session/model.py:model_inputs()`.
   - Preserve unmodified `pretrained_model/` and `<policy>.lerobot-bundle/` folders verbatim for dual `lerobot-rollout` compatibility.

2. **Unified Single-Camera Resolution for BOTH `PolicySource` AND `PushTGym` (G2 + B1):**

   - **In `runtime/native.py`:**
     - During `load()`, inspect `config.image_features` (ordered list of expected visual keys, e.g., `["observation.image"]` or `["observation.images.top"]`).
     - In `_to_lerobot_batch()`:
       - If `inputs` contains bare `"images"` as an `np.ndarray` / `torch.Tensor` (from `RobotRuntime` `PolicySource`) and `len(expected_visual_keys) == 1`: map directly to `expected_visual_keys[0]`.
       - If `inputs` contains `"images"` as a 1-entry `Mapping` (e.g., `{"top": arr}` from `PushTGym`) or a single `images.<cam>` key whose mapped key (`observation.images.top`) is **not** in `expected_visual_keys`, **and** `len(expected_visual_keys) == 1` (e.g., `["observation.image"]`): map that sole camera to `expected_visual_keys[0]` and log a one-time `logger.info(...)` note.
       - When `len(expected_visual_keys) >= 2`: enforce **strict** camera key matching (never silently alias multi-camera views!).
   - **In `runtime/bundle.py`:**
     - Apply the exact same rule in `_to_bundle_frame()` using visual keys inferred from `frame_shapes` (`k == "observation.image" or k.startswith("observation.images.")`):
       - Support bare `"images"` ndarray (`extract_images(..., default_camera=...)` or direct mapping to sole visual key) AND single-camera alias mapping (e.g. `images={"top": arr}` → `observation.image`), while keeping strict matching for ≥2 cameras.

3. **Safe Chunking vs. History/Stateful Ownership (G3):**

   - **`runtime/native.py`:**
     - At `load()`, determine `self._supports_chunk_predict`: `True` only when `n_obs_steps <= 1`, `temporal_ensemble_coeff is None`, `n_action_steps > 1`, `callable(getattr(policy, "predict_action_chunk", None))`, and postprocessor handles 3-D `(1, T, action_dim)` chunks safely (verified at load or guarded cleanly).
     - When `True`: call `policy.predict_action_chunk(processed)`, slice `[:, :n_action_steps, :]`, postprocess, return `(1, n_action_steps, action_dim)`. `InferenceModel.select_action()` buffers the chunk via `self._action_buffer` and remains 100% backward-compatible.
     - When `False` (Diffusion, VQ-BeT, temporal-ensemble ACT, 1-step policies): keep `policy.select_action(processed)` returning `(1, 1, action_dim)` with manifest `chunk_size=1`.
   - **`runtime/bundle.py`:**
     - Stateless (`has_history=False`): return `(1, chunk_len, action_dim)` (trimmed by `ActionChunkTrimmer` when configured).
     - History-bearing (`has_history=True`): keep internal history + `get_action()` returning `(1, 1, action_dim)` with manifest `chunk_size=1` so both local and `RemoteInferenceModel` topologies work without Zenoh `ObservationWindow`. Log a warning if carry/first_runs/history bundle is invoked under overlapping async execution.

4. **Export `n_action_steps` Default & Dynamic Task Tokenization (B5 + B6):**
   - Based on `V0.3` findings: if `lerobot-export` outputs full `chunk_size` rather than `config.n_action_steps`, automatically read `n_action_steps` from the source checkpoint's `config.json` in `LeRobotEngine._export_bundle()` whenever `options.n_action_steps is None` and `0 < cfg_n_action_steps < bundle_chunk_length` (while respecting explicit user `options.n_action_steps`).
   - For **B6**: evaluate adding `tokenizers>=0.20` either to base deps (check wheel size/footprint on edge SBCs) or a documented `[vla]` extra, and ensure `_TaskEncoder` raises an actionable install hint when an unseen LIBERO/RoboCasa task string arrives without `tokenizers`.

#### Verification Commands & Acceptance Criteria

```bash
uv run --project library --extra cpu --extra tests --extra lerobot \
  pytest plugins/policies/lerobot/tests library/tests/unit/engine \
         library/tests/regression -m "regression and not integration" -v
prek run --all-files library/ plugins/policies/lerobot/
```

- `InferenceModel(pkg)` exposes populated `input_features`, `output_features`, and accurate `chunk_size` for both `.lerobot` and `.lerobot-bundle` packages, and passes Studio's `model_inputs()` schema parser.
- Both `LeRobotRuntimeAdapter` and `LeRobotBundleAdapter` pass unit tests for:
  - 1-cam bare `{"images": ndarray}` (`PolicySource`),
  - 1-cam `{"images": {"top": ndarray}}` mapped to `observation.image` (`PushTGym`),
  - 2-cam (`LiberoGym`, normal and reversed camera order via `_order_cameras()`),
  - 3-cam (`RoboCasaGym`),
  - Multi-cam mismatch raises `KeyError` (no silent aliasing),
  - Stateless chunking returns `(1, n_action_steps, action_dim)` while history/temporal-ensemble returns `(1, 1, action_dim)`.
- Tier-3 torch-free import test asserts `"torch" not in sys.modules` and `"lerobot" not in sys.modules`.

---

### Task `E5` — Automated E2E Pipeline, Closed-Loop Sim Parity & Regression Suite

- **Wave:** Wave 3 (after `E2`, `E3`, `E4` merge; parallel with `WP3` + `WP4`)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins`
- **Depends On:** `E1`, `E2`, `E3`, `E4`
- **Unblocks:** `V1`
- **Hardware Required:** CPU (regression test) + CUDA/XPU GPU (closed-loop integration tests)

#### Objective

Lock in automated verification across **all 5 pre-deployment stages** so future changes to `lerobot`, `openvino`, `physicalai` Runtime, Studio `gyms/`, or `cli/` cannot silently break training parity, export parity, or closed-loop gym performance.

#### Exact Files to Touch

- **Modify:**
  - `library/tests/regression/test_plugin.py` (add `openvino` bundle backend check alongside `native`, verifying Tier-3 load + action parity + golden manifest/files)
  - `library/tests/regression/golden/plugin-lerobot-act.json` (update golden via `--update-golden` only after parity passes, reflecting populated `manifest.json` from `E4`)
- **Create:**
  - `library/tests/integration/test_lerobot_e2e_pipeline.py` (env-gated GPU/download E2E suite)
- **Do NOT touch:** Production `src/` files (file bug reports back to orchestrator if any parity assertion fails!)

#### Technical Specification

1. **Offline CPU Regression Extension (`library/tests/regression/test_plugin.py`):**
   - Keep existing `Engine.run` vs `pai train lerobot` bit-exact weight check and `native` Runtime parity check.
   - Add an `openvino` export + Tier-3 `Engine.load` parity check for `lerobot-act` (asserting actions match native reference within bundle `tolerance` across `reset()`, and `manifest.json` has populated `input_features`, `output_features`, `chunk_size`).
2. **Full E2E Pipeline & Closed-Loop Sim Parity Suite (`library/tests/integration/test_lerobot_e2e_pipeline.py`):**
   - Gated by `PHYSICALAI_RUN_LEROBOT_E2E=1` (fails loudly if GPU requested but unavailable; never silently falls back to CPU).
   - **Test 1 — Multi-Policy Training Parity (ACT + Diffusion on `lerobot/pusht`, deterministic CUDA, 20 steps):**
     - Compare raw `lerobot-train` vs `LeRobotEngine().train()` (exact `train_config.json`, per-step losses, final weights).
   - **Test 2 — Train → Export (3 Backends) → Open-Loop Parity & Teardown:**
     - Export trained checkpoint to `native`, `openvino`, and `executorch_openvino`.
     - Verify open-loop action parity across 2 episodes + `reset()` determinism + `model.close()` leaves **0 orphan worker processes**.
   - **Test 3 — Closed-Loop PushT Parity (`PushTBenchmark` vs `lerobot-eval`):**
     - Evaluate pinned `lerobot/diffusion_pusht` (`84a7c23178445c6bbf7e1a884ff497017910f653`) across 10–20 matched seeds (`start_seed=100000`) through:
       1. Upstream `lerobot-eval --env.type=pusht` (oracle),
       2. Studio `PushTBenchmark` + `InferenceModel` (`native`),
       3. Studio `PushTBenchmark` + `InferenceModel` (`openvino` Tier-3 bundle),
       4. Studio `PushTBenchmark` + `InferenceModel` (`executorch_openvino` Tier-2 bundle).
     - Assert `|SR_studio_native - SR_lerobot_eval| <= 5.0%` (and identical per-episode rewards/lengths on deterministic CPU/CUDA runs) and `|SR_openvino - SR_native| <= 5.0%`.
   - **Test 4 — Closed-Loop LIBERO Parity (`LiberoBenchmark` vs `lerobot-eval`, when `hf-libero` is installed):**
     - Evaluate a pinned multi-task LIBERO checkpoint (e.g., SmolVLA or ACT) on ≥2 tasks × 5 episodes (matched seeds) across `native` and `openvino` bundles, verifying multi-task prompt switching and `|SR_openvino - SR_native| <= 10.0%`.
   - **Test 5 — Full CLI Pipeline Smoke (`pai train lerobot` → `pai export --engine lerobot` → `pai benchmark`):**
     - Run all three CLI commands via `subprocess.run(..., shell=False)` on the offline regression dataset / PushT, verifying exit code `0`, valid `results.json` / `results.csv`, and zero orphan workers.

#### Verification Commands & Acceptance Criteria

```bash
# Offline regression suite (CPU)
uv run --project library --extra cpu --extra tests --extra lerobot \
  pytest library/tests/regression/test_plugin.py -v

# Full GPU E2E + Closed-Loop Gym Parity suite (workstation / nightly CI)
PHYSICALAI_RUN_LEROBOT_E2E=1 \
PHYSICALAI_LEROBOT_DEVICE=cuda \
uv run --project library --extra cu132 --extra tests --extra lerobot \
  pytest library/tests/integration/test_lerobot_e2e_pipeline.py -v -s
```

- All 5 E2E tests pass within stated parity tolerances, and failure videos are recorded when any episode fails.

---

### Task `E6` — (Optional / Scope-Gated) Multi-GPU `torchrun`, In-Training Sim Eval & `AlohaGym`

- **Wave:** Wave 3+ (non-blocking for `V1` and `WP5` robot deployment; **requires explicit orchestrator go-ahead**)
- **Target Repo / Base:** `physical-ai-studio` @ `origin/feat/policy-plugins`
- **Depends On:** `E1`, `E4`

#### Scope Options (Orchestrator Selects Subset)

1. **E6a — Multi-GPU Distributed Training (`T1`):**
   - Detect `--parallelism.dp_replicate` / `--parallelism.dp_shard` (or explicit `--nproc-per-node`) in `LeRobotEngine.cli()` / `train()` / `run()`.
   - Launch via `torchrun --nproc-per-node=N` inside the prepared `TRAIN_ENV` (rather than single-process `isolate.run_handler`), streaming rank-0 progress cleanly and forwarding `SIGINT`/`SIGTERM` to the whole process group.
2. **E6b — In-Training Sim Eval (`T2`):**
   - Add an opt-in environment profile (or documented `--interpreter` recipe) including `gym-pusht` / `hf-libero` / `gym-aloha` without bloating the default `envs/train/uv.lock`, OR formalize post-training Studio `Benchmark` as the sole supported eval path.
3. **E6c — `AlohaGym` & `AlohaBenchmark` in Studio:**
   - Add `library/src/physicalai/gyms/aloha.py` and `library/src/physicalai/benchmark/gyms/aloha/` wrapping `gym-aloha` so LeRobot's ALOHA checkpoints (`lerobot/act_aloha_sim_transfer_cube_human`, `insertion`) can be benchmarked natively in Studio alongside PushT, LIBERO, and RoboCasa.

---

### Task `V1` — Full End-to-End Sign-Off Gate (Pre-Robot-Deployment Release Gate)

- **Wave:** Stage C (final gate before `robot-deployment-plan.md` `WP5` hardware rollout & Tier 2 Studio app integration)
- **Owner:** Orchestrator (verifying combined artifacts from `E1`–`E5` + `WP1`–`WP4`)
- **Depends On:** `E1`, `E2`, `E3`, `E4`, `E5`, `WP1`, `WP3`, `WP4`

#### Quantitative Exit Criteria

| Gate              | Requirement                                                         | Pass Criterion                                                                                                                                                                                   |
| ----------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **G-Train-Exact** | Single-GPU training parity (`LeRobotEngine` vs raw `lerobot-train`) | ACT + Diffusion on `lerobot/pusht` (20 steps, deterministic CUDA): exact `train_config.json`, losses & weights within `rtol=1e-6, atol=1e-7`.                                                    |
| **G-Train-Conv**  | Real convergence parity                                             | Full/fine-tuned PushT run via `pai train lerobot` reaches equivalent loss curve & closed-loop SR to upstream `lerobot-train` (`\|SR_engine - SR_upstream\| <= 5%`).                              |
| **G-Ckpt**        | EMA & PEFT checkpoints                                              | EMA checkpoint exports & evaluates cleanly; PEFT/LoRA checkpoint validates & loads cleanly in `LeRobotRuntimeAdapter`.                                                                           |
| **G-Export-3x**   | 3-backend export from `envs/train` (`0.7.0`)                        | Freshly trained checkpoints export cleanly to `native`, `openvino` (Tier-3, `torch_loaded=False`), and `executorch_openvino` (Tier-2, `torch_loaded=False`, 0 orphan workers on `close()`).      |
| **G-Gym-Parity**  | Studio Gyms vs `lerobot-eval` closed-loop parity                    | `PushTBenchmark` (ACT/Diffusion) & `LiberoBenchmark` (multi-task VLA) match `lerobot-eval` on matched seeds (`\|SR_studio_native - SR_lerobot\| <= 5%`; `\|SR_openvino - SR_native\| <= 5–10%`). |
| **G-CLI**         | Full CLI pipeline end-to-end                                        | `pai train lerobot` → `pai export --engine lerobot` → `pai benchmark` succeeds with exit code `0` and 0 leaked processes.                                                                        |
| **G-NoReg**       | Zero regressions on first-party policies & Runtime                  | Full `library/tests/regression/` (first-party + plugin) and `openvinotoolkit/physicalai` test suites pass green.                                                                                 |

---

## 5. Master Orchestration Tracker (Combined with `robot-deployment-plan.md`)

> Live execution is now tracked on GitHub (`pai-board`) under [#1500](https://github.com/open-edge-platform/physical-ai-studio/issues/1500), [#1647](https://github.com/open-edge-platform/physical-ai-studio/issues/1647), and [#1535](https://github.com/open-edge-platform/physical-ai-studio/issues/1535).

| Task              | Stage / Wave      | Repo                                       | Depends On                     | Status                    | PR / Issue                                    | Evidence Artifact                                  |
| ----------------- | ----------------- | ------------------------------------------ | ------------------------------ | ------------------------- | --------------------------------------------- | -------------------------------------------------- |
| **`V0`**          | Stage A           | `studio`                                   | —                              | **Done**                  | Local baseline spike (`1261929a`)             | `v0-baseline-report.md`                            |
| **`E1`**          | Wave 1 (parallel) | `studio` (`plugins/policies/lerobot`)      | `V0`                           | **Merged**                | `#1580` (`df392813`), `#1579` (`134a247e`)    | EMA/PEFT/resume + GroupNorm workaround             |
| **`E2`**          | Wave 1 (parallel) | `studio` (`library/{gyms,benchmark,eval}`) | —                              | **Merged**                | `#1581` (`13d443ef`)                          | PushT `camera_keys` + `Benchmark._wrap_policy`     |
| **`E3`**          | Wave 1 (parallel) | `studio` (`library/cli`)                   | —                              | **Merged**                | `#1582` (`426b11fa`)                          | `pai export --engine` + `pai benchmark` + `close`  |
| **`WP1`**         | Wave 1 (parallel) | `openvinotoolkit/physicalai`               | —                              | **Merged**                | `physicalai#547` (`462d24ef`), `#511`         | Derived `chunk_size`, `serve`, `flush_queue`, perf |
| **Worker split**  | Wave A.5          | `studio` (`plugins/policies/lerobot`)      | `E1`                           | **Merged**                | `#1605` (`ac2bcc14`, issue `#1589`)           | `worker/{train,export,bundle}.py`                  |
| **`E4` + `WP2–4`**| Wave B            | `studio` (`plugins/policies/lerobot`)      | `V0`, `E1`, `WP1`              | **Merged**                | `#1608` (`45face53`), `#1619`, `#1621`        | Manifest features, 1-cam routing, Zenoh contracts  |
| **`E5`**          | Wave C            | `studio` (`library/tests`)                 | `E2`, `E3`, `E4`               | **Merged**                | `#1620` (`8a855b3c`)                          | OpenVINO golden + 9/9 GPU PushT/LIBERO parity      |
| **`V1`**          | Stage C           | `studio`                                   | `E1`–`E5`, `WP1`–`WP4`         | **Passed**                | Local gate (`cadb21d7`) + `#1627`, PR `#1635` | Sign-off matrix + pytest-native `tests/e2e/`       |
| **`WP5a`**        | Stage C           | `studio`                                   | `V1`                           | **Merged**                | `#1626` (`c60d7356`)                          | `RobotRuntime` sync replay + headless MuJoCo smoke |
| **`WP5b`–`WP5d`** | Stage C           | `studio`                                   | `WP5a`, `physicalai#542`       | **Tracked on GitHub**     | `#1649`                                       | Safety limits, Intel XPU/Arc/NPU, SO-101/OpenArm   |
| **Branch land**   | Stage C           | `studio`                                   | `#1635`, `origin/main`         | **Tracked on GitHub**     | `#1648`                                       | Merge `feat/policy-plugins` → `main` + 12-case run |
| **`E6`** _(opt.)_ | Wave 3+ (gated)   | `studio`                                   | `E1`, `E4`                     | **Backlog (scope-gated)** | Deferred under `#1647`                        | `torchrun`, in-train eval, `AlohaGym`              |
| **`T2.1`–`T2.3`** | Tier 2            | `studio` (`application/`)                  | `#1648` (`main` merge)         | **Tracked on GitHub**     | `#1500` / `#1349`                             | Studio Backend/UI + `RuntimeSession` integration   |
