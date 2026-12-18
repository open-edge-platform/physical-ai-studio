# Policy Integration Design

This directory records Physical AI Studio's agreed design for integrating first-party and upstream robot-learning policies. It supersedes the earlier `Policy`-subclass-only plugin proposal.

## Design

- [User experience and architecture](policy-integration-experience.md)
- [Research and evidence](policy-integration-research.md)
- [LeRobot E2E validation & enablement plan](lerobot-e2e-validation-plan.md) — orchestrator multi-agent plan covering training parity with upstream `lerobot-train`, EMA/PEFT checkpoints, 3-backend export, Studio Gyms & `Benchmark` parity, and CLI pipeline (`V0`, `E1`–`E6`, `V1`)
- [Robot deployment execution plan](robot-deployment-plan.md) — two-tier plan (`physicalai` `RobotRuntime` first, Studio application second) with closed-loop parity against upstream deployment routes
- [LeRobot plugin & validation handover](lerobot-plugin-and-validation-handover.md) — current architecture, merged PRs, active workarounds, and handover guide aligned with GitHub Epics `#1500` and `#1535`

## Decisions

- [0001 — Library-first orchestration without replacing Lightning](0001-library-first-policy-orchestration.md)
- [0002 — Upstream-first integrations and external contributors](0002-upstream-first-policy-integration.md)
- [0003 — Upstream APIs and dataset contracts as the source of truth](0003-upstream-apis-as-source-of-truth.md)
- [0004 — Official checkpoints and Runtime inference adapters](0004-official-checkpoints-and-runtime-inference.md)

The repository-wide glossary remains in [`CONTEXT.md`](../../../../CONTEXT.md). Live execution is tracked on GitHub under Epic [#1500](https://github.com/open-edge-platform/physical-ai-studio/issues/1500) (*Policies as plugins*) and Epic [#1535](https://github.com/open-edge-platform/physical-ai-studio/issues/1535) (*End-to-End Policy & Plugin Verification and Regression Benchmarking*) on the Physical AI board (`pai-board`).
