# Handover: LeRobot Policy Plugin & Policy Validation / Benchmarking

Concise technical handover for picking up the **LeRobot policy plugin** and **engine-agnostic policy validation/benchmarking** work (aligned with `policy_validation_design.md` and epic `#1535`). Designed so both engineers and coding agents can start immediately without redoing completed work or hitting known pitfalls.

---

## 1. Current State (`2026-12-17`)

- **Studio target branch:** `origin/feat/policy-plugins` @ `c60d7356` (`13` commits ahead, `35` behind `origin/main` @ `f071eb23`).
- **Runtime target branch:** `openvinotoolkit/physicalai` `main` @ `462d24ef` (pinned across all 4 Studio `pyproject.toml` + `uv.lock` files via `#1608`).
- **Only open PR on `feat/policy-plugins`:** [PR #1635](https://github.com/open-edge-platform/physical-ai-studio/pull/1635) (`feat/e2e-validation-pipeline` @ `5e9f78f2`) — **all Library CI checks green (`CLEAN`)**; ready to resolve the 7 outdated Copilot threads from its earlier commit and merge.
- **Zero regressions verified:** all plugin unit/contract tests, offline regression goldens, GPU E2E parity tests, and `prek` hooks pass.

---

## 2. Part 1 — LeRobot Policy Plugin

### 2.1 Architecture & File Map (`plugins/policies/lerobot/`)

```text
plugins/policies/lerobot/
├── pyproject.toml                        # Entry points: physicalai.engines, physicalai.inference.adapters; [vla] extra
├── configs/                              # RobotRuntime YAML templates (Topologies A/B/C)
│   ├── runtime_openvino_local.yaml       # Topology A: Tier-3 torch-free OpenVINO
│   ├── runtime_executorch_local.yaml     # Topology B: Tier-2 ExecuTorch/OpenVINO worker
│   └── runtime_remote_client.yaml        # Topology C: Zenoh RemoteInferenceModel
├── src/physicalai_lerobot_policy_plugin/
│   ├── engine/
│   │   ├── __init__.py                   # LeRobotEngine (discovery, capabilities, run/train, export, load)
│   │   ├── cli.py                        # `pai train lerobot` / `settings_to_flags`
│   │   └── packaging.py                  # Manifest generation (input/output features, chunk_size, EMA/PEFT lookup)
│   ├── envs/
│   │   ├── __init__.py                   # TRAIN_ENV, EXPORT_ENV, explicit TRAIN_WORKER / EXPORT_WORKER / BUNDLE_WORKER
│   │   ├── train/{pyproject.toml,uv.lock}# Locked LeRobot 0.7.0 training worker env
│   │   └── export/{pyproject.toml,uv.lock}# Locked LeRobot export worker env (OpenVINO + ExecuTorch)
│   ├── worker/
│   │   ├── train.py                      # Isolated training subprocess worker (returns pretrained_model_ema when EMA active)
│   │   ├── export.py                     # Isolated export worker (native, openvino, executorch_openvino)
│   │   └── bundle.py                     # Isolated Tier-2 runtime bundle worker (executorch_openvino)
│   ├── enablements/openvino/             # Upstreamable OpenVINO export backend & runtime
│   │   ├── backend.py                    # FX normalization + CumSum(bool)->int64 fix (#1618) + GroupNorm decomp (#1578)
│   │   ├── _groupnorm.py                 # Shared GroupNorm FX decomposition (staged for ET-OV too)
│   │   └── runtime.py                    # OpenVINO runtime helpers
│   ├── runtime/
│   │   ├── native.py                     # Tier-2/host PyTorch adapter (PEFT LoRA, chunk_inference_spec, deferred 3D probe)
│   │   ├── openvino.py                   # Tier-3 torch-free OpenVINO adapter (test.safetensors verify on load)
│   │   └── bundle.py                     # Tier-2 isolated bundle adapter + shared resolve_visual_observations()
│   └── validation.py                     # Path/symlink/HF blob-store validation & processor allowlist
└── tests/                                # Unit & RobotRuntime/Zenoh contract tests (CI-tested)
```

### 2.2 Three Supported Backends

| Backend | Inference Tier | Torch in Host? | Verification | Notes |
| --- | --- | --- | --- | --- |
| `native` | Host PyTorch (`runtime/native.py`) | Yes | Reference baseline | Supports EMA, PEFT LoRA, `chunk_inference_spec()`, `empty_camera_<n>` exclusion |
| `openvino` | **Tier-3** (`runtime/openvino.py`) | **No** (verified in `-I` subprocess) | `test.safetensors` checked on load (`verify=True`) | Pure OpenVINO IR inside `.lerobot-bundle` |
| `executorch_openvino` | **Tier-2** (`runtime/bundle.py` → `worker/bundle.py`) | **No** in host (runs in `EXPORT_ENV` worker) | `test.safetensors` checked on load (`verify=True`) | Stages `_groupnorm.py` for ET-OV export |

### 2.3 Completed Plugin PRs (Merged on `feat/policy-plugins` / Runtime `main`)

- **`physicalai#547`** (`462d24ef`): `InferenceModel.chunk_size` derived from `output_features` + `ActionChunkTrimmer`, `physicalai inference serve`, `set_task(flush_queue=True)`.
- **`physicalai#511`**: `InferenceLatencyBenchmark` now reports `p95_iter_time`, `p99_iter_time`, `peak_rss_mb`, `rss_delta_mb` (already done — no need to re-implement from `policy_validation_design.md` Sec. 7).
- **`#1580` (`E1`), `#1581` (`E2`), `#1582` (`E3`):** EMA checkpoint selection, PEFT LoRA loading, `Engine.run` resume/Hub, PushT `camera_keys` & `Benchmark._wrap_policy`, `pai export --engine` & `pai benchmark --device/--backend` + `close()`.
- **`#1605` (Wave A.5):** Split `worker.py` → `worker/{train,export,bundle}.py` keeping `enablements/openvino/` upstreamable.
- **`#1608` (Wave B):** Torch-free `manifest.json` `input_features`/`output_features` population, unified 1-cam/multi-cam visual routing, Runtime rev bump, 3 `RobotRuntime` YAML templates, Zenoh/msgpack CI contract suite (`test_runtime_contract.py`), `[vla]` extra (`tokenizers>=0.20`).
- **`#1579`, `#1619`, `#1621`:** Diffusion GroupNorm CPU Snippets SIGSEGV workaround (`#1578`/`CVS-201816`), Pi0.5 `CumSum(bool)` mod-256 overflow fix (`#1618`), PEFT local HF Hub cache blob-symlink support.
- **`#1620` (Wave C), `#1627`, `#1626` (`WP5a`):** OpenVINO golden + GPU LIBERO/PushT parity suite, engine discovery/manifest readiness hooks, `RobotRuntime` vs. LeRobot `SyncInferenceEngine` recorded-stream parity (`max_diff=1.73e-6` CUDA, `4.77e-7` CPU) + headless MuJoCo SO-101 smoke.

### 2.4 Critical Gotchas & Active Workarounds (Do Not Break)

1. **OpenVINO GroupNorm CPU SIGSEGV (`#1578` / Jira `CVS-201816`):** `enablements/openvino/_groupnorm.py` decomposes `GroupNormalization` for both `openvino` and `executorch_openvino`. Marked with `# TODO(samet-akcay): #1578 (CVS-201816)`.
2. **OpenVINO `CumSum(bool)` mod-256 overflow (`#1618`):** `enablements/openvino/backend.py:_promote_cumsum_inputs()` promotes `bool`/narrow ints to `int64` before lowering (fixes Pi0.5 OpenVINO parity from `2.01` → `1.60e-2 <= 0.2`). Marked `# TODO(samet-akcay): #1618`.
3. **`UV_EXCLUDE_NEWER` vs. worker lockfiles:** Studio CI sets `UV_EXCLUDE_NEWER="7 days"`, which causes `uv lock --check` to reject worker locks in `envs/{train,export}/uv.lock`. Strip `UV_EXCLUDE_NEWER` when validating or preparing worker environments.
4. **OpenVINO GA4 telemetry child drain:** First `ov.Core()` call can spawn a transient `openvino_telemetry` child (~3s). Orphan-worker assertions must poll with a 5s drain timeout.
5. **PyTorch Inductor `compile_worker` pool:** Pi0.5's first `torch.compile` on CUDA spawns 17 interpreter-lifetime `torch/_inductor/compile_worker` child processes. Host-level teardown checks must ignore `torch/_inductor/compile_worker` and `multiprocessing.resource_tracker` (handled in `library/tests/e2e/checks.py:_is_host_helper`), while Tier-3 probes stay strictly zero-child.
6. **`SmolVLAExportRecipe` single-task export:** Upstream `lerobot@4e618de1` bakes a single task prompt into SmolVLA bundles (`task_tokens=None`); only `pi05` and `groot` support dynamic runtime prompt switching.
7. **Pinned Diffusion PushT revision:** Always use `lerobot/diffusion_pusht@046fc281b07dcb97b191aaf3d48b457347f3dabe` (`60–80%` SR on `lerobot==0.7.0`), not older `84a7c231` (`0%` SR).
8. **LIBERO H.264 odd-height crash:** Fixed on `main` via `#1575` (`36ea1c4f`), not yet on `feat/policy-plugins`. Keep LIBERO `record_mode="none"` until `main` merges into `feat/policy-plugins`, then flip to `record_mode="failures"`.

---

## 3. Part 2 — Policy Validation & Benchmarking

### 3.1 Current Test Topology (`library/tests/`)

| Directory | Purpose | Cadence / Runner | Key Entrypoints |
| --- | --- | --- | --- |
| `tests/unit/` | Fast unit tests mirroring `src/physicalai/*` 1:1 | Every PR (CPU) | `pytest tests/unit ../plugins/policies/lerobot/tests` |
| `tests/regression/` | Offline, seeded, fixed-dataset golden parity (first-party + plugin workers) | Every PR (CPU + GPU integration) | `pytest tests/regression -m "regression and not integration"` / `and integration` |
| **`tests/e2e/`** *(PR #1635)* | **Pytest-native declarative E2E matrix** (engine-neutral, single-pass, JSON v1 report) | Offline contracts on every PR; live matrix on demand / nightly | `pytest tests/e2e` (offline) / `pytest tests/e2e --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml` |
| `tests/integration/` | Targeted GPU integration & parity tests | PR GPU / opt-in | `test_lerobot_e2e_pipeline.py` (`PHYSICALAI_RUN_LEROBOT_E2E=1`), `test_lerobot_runtime_parity.py` (`WP5a`) |

### 3.2 Inside `library/tests/e2e/` (PR #1635 @ `5e9f78f2`)

Pure pytest suite (10 files, zero `src/` changes, zero `tests/unit/` meta-tests):
- **`conftest.py`** — `pytest_ignore_collect` (collects only `test_contracts.py` unless `--e2e-suite` is passed), `pytest_generate_tests` parametrization, session-scoped engine preflight & source resolution caches, `pytest_sessionfinish` paired-comparison + JSON v1 writer, and 1-line terminal summary.
- **`test_suite.py`** — single-pass `test_e2e_case()`: preflight → resolve source once → discovery + torch-free probe → env integrity (`uv lock --check` / git SHA pins) → export once → manifest contract check (strict rank-2 `ACTION` + `ActionChunkTrimmer`) → `Engine.load` → export verification provenance → `InferenceFeature`-driven sample inputs → model I/O + queue rollover + reset → `InferenceLatencyBenchmark` → optional PushT/LIBERO rollout → model/gym/worker teardown → optional Tier-3 isolated subprocess probe → quality gate.
- **`config.py` / `sources.py` / `checks.py` / `metrics.py`** — frozen Pydantic schema (`SafeId`, 40-char `CommitSha`, finite JSON), fail-closed local/Hub/train staging, `@_check`-decorated stateless contract checks, Wilson 95% CIs, matched-seed paired backend comparisons, redacted finite JSON v1 report (`execution_status` separated from `quality_gate_status`).
- **`configs/lerobot_tier_a.yaml`** — 12 pinned LeRobot cases: ACT & Diffusion on PushT + SmolVLA & Pi0.5 on LIBERO across `native`, `openvino`, and `executorch_openvino`.
- **`test_contracts.py`** — fast offline tests (<6s, CPU, zero downloads) run automatically in CI `unit-tests`.

### 3.3 Mapping to `policy_validation_design.md`

| Design doc section | Status today | Next step to reach target design |
| --- | --- | --- |
| **Sec. 2 / 7 / 8:** Engine-neutral pipeline, `InferenceLatencyBenchmark`, Wilson CIs, paired seeds, versioned JSON report | **Implemented** in `library/tests/e2e/` (`#1635`) + Runtime `#511` | Extend to `physicalai`, `gr00t`, `rldx` configs |
| **Sec. 2b:** Export-time verification provenance | **Partial** (`checks.py:check_export_verification` reads bundle `export.json` + manifest blocks) | Standardize one `Engine.export` verification provenance contract in `manifest.json` (Q11) + add `record_golden` helper for non-self-verifying plugins |
| **Sec. 2c:** Public `physicalai.testing.EngineContractTests` + `physicalai validate <engine>` | **Not yet public API** (`checks.py` is internal to `tests/e2e/`) | Resolve `#1537` package boundary (Q14), promote `checks.py` → `EngineContractTests` with `tiny_source(policy)` across `physicalai`/`lerobot`/`gr00t`/`rldx`, then wrap in CLI |
| **Sec. 2a:** Rollout capability ladder (`R0 → R1 → R2 Async → R3 RTC`) + lockstep clock | **R0** in `Benchmark`; **R1 sync replay** in `WP5a` (`#1626`) | Add `R0–R3` capability metadata (Q12), decide `Benchmark` vs. `PolicySource` harness (Q7), implement R1 jerk gate → R2 lockstep clock → R3 RTC |
| **Sec. 4 / 5 / 6 / 9:** Per-plugin YAML manifests, badges (`Conforms`→`Benchmarked`), nightly L2 & release L3 workflows | **LeRobot YAML only**; no nightly workflow or badges | Add multi-plugin configs/manifests, nightly GPU workflow, and generated docs matrix |

### 3.4 Verified Baselines (RTX A6000)

- **PR #1635 live parity (`tests/e2e/configs/lerobot_tier_a.yaml`, 8/8 passed across all 4 policies × 3 backends):**
  - `act_pusht_{native,openvino,executorch_openvino}` (1 ep): reward `58.015` / `58.008` / `58.008` (Δ `-0.0066`), OpenVINO Tier-3 + verification passed (`p50=2.2ms` CPU vs `4.3ms` CUDA).
  - `diffusion_pusht_{native,openvino,executorch_openvino}` (5 matched seeds): **`60%` / `80%` / `60%`** SR (all quality gates passed, Tier-3 + verification passed; matches Wave C 10-seed baseline `60%/80%/60%`).
  - `smolvla_libero_native` (tasks `[0, 1]`): **`100%`** (2/2).
  - `pi05_libero_native` (tasks `[0, 1]`): **`100%`** (2/2, quality gate ≥80% passed, `p50=84.1ms`).
- **Still un-run on final `tests/e2e/`:** the 4 long CPU VLA cases (`smolvla_libero_{openvino,executorch_openvino}`, `pi05_libero_{openvino,executorch_openvino}`) and full episode counts (`50`/`20`/`10`/`5×2`).

---

## 4. Recommended Execution Order

### Step 1 — Close Branch & Baseline (1–2 days, clean handover boundary)
1. Resolve the 7 outdated Copilot threads on **PR #1635** and merge into `feat/policy-plugins` (CI is already green).
2. Sync `feat/policy-plugins` with `origin/main` (brings in `#1575` H.264 fix; flip LIBERO `record_mode` → `failures`) and merge `feat/policy-plugins` → `main`.
3. Run the full 12-case `lerobot_tier_a.yaml` once on a CUDA workstation to archive the baseline JSON v1 report.

### Step 2 — Settle 5 Architecture Questions Before Adding Public `src/` APIs
Close these from `policy_validation_design.md` Sec. 11 first to avoid API churn:
- **Q14 (`#1537`):** Package home for `Engine` and `EngineContractTests`.
- **Q11:** Standard `Engine.export` verification provenance field in `manifest.json`.
- **Q12:** `R0–R3` capability declarations on `Capabilities` + `manifest.json`.
- **Q13:** `tiny_source(policy)` as a test fixture on `EngineContractTests` (recommended over a production `Engine` hook).
- **Q7:** Refactor `Benchmark` to drive Runtime's `PolicySource` directly vs. separate rollout harness.

### Step 3 — Promote Contracts & Build the Ladder on Clean `main`
1. **L0 Conformance Kit:** Standardize `Engine`/`Manifest` provenance + `R0–R3` fields, promote `library/tests/e2e/checks.py` into `physicalai.testing.EngineContractTests`, wire into PR CPU CI for `physicalai`, `lerobot`, `gr00t`, and `rldx`, then add `physicalai validate <engine>`.
2. **`R0 → R1 → R2 → R3` Rollout Harness:** Build R1 (`PolicySource` + `ChunkedActionQueue` + jerk gate, extending `#1626`), then R2 lockstep async clock, then R3 RTC (Pi0.5 / SmolVLA).
3. **Multi-Plugin L1/L2 CI & Badges:** Onboard `physicalai`, `gr00t`, `rldx`, `starvla` manifests; deduplicate closed-loop PushT/LIBERO overlap in `tests/integration/test_lerobot_e2e_pipeline.py` (keep its unique `lerobot-train` parity, LoRA PEFT, 24-frame shared-noise Diffusion, and CLI smoke tests); add nightly L2 GPU workflow + badge generation.

### Decoupled Tracks (Do Not Block Validation Work)
- **Studio App (`T2.1`–`T2.3`):** Unblocked once `feat/policy-plugins` merges to `main` (uses manifest `input_features` from `#1608`).
- **Hardware & Safety Gate (`WP5b`–`WP5d`):** Non-goal of `policy_validation_design.md`. Track `openvinotoolkit/physicalai#542` (`ActionLimitsCallback`), Intel XPU/Arc/NPU perf, and physical SO-101/OpenArm rollouts separately; feed device numbers into L3 later.

---

## 5. Quick Reference Commands (for Engineers & Coding Agents)

Run from `library/`:

```bash
# 1. Fast offline unit + plugin + regression + E2E contract checks
uv run --no-sync pytest tests/unit/engine ../plugins/policies/lerobot/tests tests/e2e
uv run --no-sync pytest tests/regression -m "regression and not integration"

# 2. Preview all 12 declarative E2E cases without downloading weights
uv run --no-sync pytest tests/e2e --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml --collect-only -q

# 3. Iterate on a subset of live E2E cases on GPU (native pytest -k, --lf, -x, --e2e-episodes)
MUJOCO_GL=egl uv run --no-sync pytest tests/e2e -v \
  --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml \
  -k "act_pusht or diffusion_pusht_openvino" \
  --e2e-episodes 1 \
  --e2e-report /tmp/e2e-report.json

# 4. Full 12-case LeRobot Tier-A matrix
MUJOCO_GL=egl uv run --no-sync pytest tests/e2e \
  --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml \
  --e2e-work-dir /tmp/lerobot-tier-a-work \
  --e2e-report /tmp/lerobot-tier-a-report.json

# 5. Plugin regression & Zenoh/RobotRuntime contract tests (requires isolate cache or network)
unset UV_EXCLUDE_NEWER
uv run --no-sync pytest tests/regression -m "regression and integration"
uv run --no-sync --with eclipse-zenoh==1.9.0 --with msgpack==1.2.3 \
  pytest -c pyproject.toml ../plugins/policies/lerobot/tests/test_runtime_contract.py

# 6. Repo quality & security hooks (run from repo root)
prek run --all-files library/
```

**Key references in repo:**
- Coding & security rules: `docs/development/coding-standards.md`, `library/docs/development/security.md`
- Detailed history & PR log: `lerobot-e2e-execution-plan.md`
- Regression suite design: `library/tests/regression/README.md`
- E2E suite design: `library/tests/e2e/README.md` (on PR `#1635`)
