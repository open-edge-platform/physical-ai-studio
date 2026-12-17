# Declarative E2E Validation Suite

Pytest-native, engine-agnostic end-to-end validation matrix covering policy export, Runtime
loading, contract checks, inference latency, closed-loop simulation rollouts, and paired-seed
cross-backend comparisons.

## Running

From `library/`:

```bash
# Offline contract & schema checks only (zero downloads, CPU, <1s)
uv run --no-sync pytest tests/e2e

# Complete pinned 12-case LeRobot Tier-A matrix + versioned JSON report
MUJOCO_GL=egl uv run --no-sync pytest tests/e2e \
  --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml \
  --e2e-work-dir /tmp/lerobot-tier-a-work \
  --e2e-report /tmp/lerobot-tier-a-report.json

# Iterate on one case (standard pytest -k, --lf, -x, --junitxml all work)
MUJOCO_GL=egl uv run --no-sync pytest tests/e2e \
  --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml \
  -k act_pusht_openvino

# Fast 1-episode smoke across selected cases
MUJOCO_GL=egl uv run --no-sync pytest tests/e2e \
  --e2e-suite tests/e2e/configs/lerobot_tier_a.yaml \
  -k "act_pusht_native or act_pusht_openvino or smolvla_libero_native" \
  --e2e-episodes 1 \
  --e2e-report /tmp/e2e-smoke-report.json
```

Without `--e2e-suite`, `test_suite.py` collects zero live cases so bare `pytest` never triggers
downloads or GPU rollouts.

## Design

- **Single pass per case:** each parametrized case resolves shared sources once per pytest
  session, exports once, checks `manifest.json`, loads once via `Engine.load`, runs contract
  checks, measures latency once, runs the optional PushT/LIBERO rollout, verifies model/gym/worker
  teardown, and optionally runs a fresh-process Tier-3 isolation probe.
- **Engine-neutral:** L0 inputs are synthesized directly from Runtime's `manifest.input_features`
  (no plugin-specific contract registry). Add future GR00T or first-party suites via YAML configs.
- **Separate execution vs. quality gates:** `SuiteReport` JSON v1 distinguishes hard pipeline
  failures (`execution_status`) from configured success-rate floors (`quality_gate_status`) and
  emits Wilson 95% CIs plus matched-seed paired backend comparisons.
