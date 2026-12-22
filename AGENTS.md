# Physical AI Studio Agent Guide

Physical AI Studio is the training-side repo for the Physical AI workflow: collect data, train policies, benchmark, and export artifacts that the Runtime package loads for robot deployment.

## Repository Layout

- `library/`: `physicalai-train`, the Python library for data, policies, training, benchmarking, export, and Studio-owned `physicalai` CLI subcommands.
- `application/backend/`: FastAPI backend for the GUI and orchestration workflows.
- `application/ui/`: React frontend that consumes generated OpenAPI types.
- `skills/using/` and `skills/contributing/`: canonical customer and source-contribution agent skills. Committed adapters under `.claude/skills/` and `.agents/skills/` expose both locally; only `using/` is intended for the OEP catalog. See `skills/README.md`.

## Setup

- Library: run `uv sync` from `library/`.
- Backend: run `uv sync --extra xpu`, `uv sync --extra cuda`, or `uv sync --extra cpu` from `application/backend/`.
- UI: run `npm install` from `application/ui/`.
- Docker GUI: use `application/docker/setup-devices.sh --xpu|--cuda|--cpu` and `docker compose up -d` from `application/docker/`.

## Build, Test, Lint

- Run repo hooks on staged changes with `prek run`, explicit paths with `prek run --files <paths>`, or committed branch changes with `prek run --from-ref origin/main --to-ref HEAD` from the repo root. Reserve `--all-files` for CI or explicit repo-wide sweeps so autofixers do not dirty untouched files.
- Limit hooks to a single workspace project using `prek`'s positional project selector (`library/`, `application/backend/`, or `application/ui/` — for example `prek run library/` or `prek run --from-ref origin/main --to-ref HEAD library/`; UI hooks require `npm install` in `application/ui/` first).
- Regenerate UI API types with `npm run build:api:download && npm run build:api` from `application/ui/` while the backend is serving OpenAPI.

## Cross-Repo Rules

- Runtime owns the `physicalai` executable and `pai` alias. Studio contributes subcommands through `physicalai.cli.subcommands`.
- Runtime owns `physicalai.config` (single `Config` object). Studio consumes `Config`, `FromConfig`, and `instantiate_obj` from the runtime package and must not ship its own `physicalai/config/` package or duplicate config docs (see Runtime `docs/how-to/config/` and `skills/using/pai-configure-runtime/`).
- Studio-owned CLI subcommands include `fit`, `validate`, `test`, `predict`, `benchmark`, and `export`.
- Studio owns the export side of the export/load contract. Runtime consumes exported artifacts with `InferenceModel(...)`.
- Keep customer-facing instructions stable and avoid exposing internal scaffolding unless the user is contributing to the repo.

## Shared Policy Components

- Reuse `physicalai.policies.components` before writing policy-specific building blocks. See `library/src/physicalai/policies/components/README.md`.
- New action heads subclass `ActionHead` (one-shot) or `IterativeActionHead` (flow matching / diffusion) from `physicalai.policies.components.action_heads`. Heads take a `dict[str, Tensor]` context and return unreduced per-element losses.
- Keep `denoise` and `step` graph-capturable: tensor ops only, no `.item()`, no Python-side randomness, fixed shapes.
- Do not refactor existing policy heads onto these classes without keeping module attribute names unchanged and checking the policy's LoRA target regexes and Hugging Face key remapping; `state_dict` keys must not change.

## Change Discipline

- Minimize blast radius, not raw line count: touch only files and lines required by the task, while still adding focused tests and removing dead code made obsolete by your change.
- State the goal, explicit non-goals, and target files before editing non-trivial changes; keep behavior-preserving refactors in separate commits or PRs from functional changes.
- Do not perform drive-by refactors, reformatting, renaming, or docstring/type-hint sweeps in untouched code.
- Do not add speculative abstractions, feature flags, fallback paths, or compatibility shims unless requested.
- Leave unrelated bugs or cleanup opportunities untouched and note them in `## Follow-ups` (or a separate issue).

## Contribution Notes

- Use Conventional Commits for PR titles and commits.
- Before drafting or updating a PR description (`gh pr create` / `gh pr edit`), read `.github/pull_request_template.md` (and use the `create-pr` skill when available): explain concepts with diagrams or (for code changes) pseudocode/snippets instead of diff narration, omit unused sections, and report only non-CI evidence (regressions, benchmarks, hardware runs, untested gaps).
- Sign commits when committing changes.
- Follow `docs/development/coding-standards.md` for repo-wide coding standards.
- For `library/` code, follow `library/docs/development/security.md`.
