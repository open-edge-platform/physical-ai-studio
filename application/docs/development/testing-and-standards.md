---
sidebar_position: 4
---

# Testing and standards

Repository-wide standards and the test suites that guard Studio behavior. The canonical documents live in `docs/development/` at the repository root:

- [Coding standards](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/coding-standards.md)
- [Simulation application E2E testing](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/simulation-e2e-testing.md)
- [Model formats and exports](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/model-exports.md)
- [Library security rules](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/development/security.md)

This page summarizes the rules that apply most often to Studio changes and lists the commands for the heavier suites.

## Coding standards

### Python

- Use `uv` for Python dependency and test commands; do not use `pip` directly.
- Add type hints to functions.
- Prefer `pathlib.Path` over string path manipulation.
- Use `ruff` for linting and formatting, and address all warnings.
- Use Google-style docstrings for public Python APIs.
- Use `logging` in library and application code; avoid `print()` except in CLI output paths.
- Prefer dataclasses or Pydantic models for structured data.

### TypeScript and React

- Use functional components and named exports.
- Keep TypeScript strict-mode compatible.
- Use React Query for server-state data fetching.
- Add route-level error boundaries for routes that perform data loading or orchestration.

### Writing style

This applies to comments, docstrings, commit messages, and PR descriptions.

- State the point first.
- Use active voice.
- Avoid hedging (`may`, `might`, `could potentially`) unless uncertainty is real and relevant.
- Cut filler such as "It is important to note that", "Furthermore", and "Moreover".
- Comments explain why, not what.
- Use Conventional Commits for commit messages and PR titles (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).

### Tests and AI/ML changes

- Run Python tests with `uv run pytest` from the relevant project directory.
- Keep Python tests under `tests/unit/`, `tests/integration/` and, for the library's seeded regression suite, `tests/regression/`.
- Mock external services and hardware unless a test is explicitly marked as integration or download-dependent.
- Use Rstest for frontend unit tests (`npm run test:unit`) and Playwright for component tests (`npm run test:component`).
- Version-control training configs.
- Log metrics and artifacts for training and evaluation runs.
- Lazy-load heavy dependencies.
- Account for inference latency and memory use when changing model or export paths.

## End-to-end simulation testing

`application/backend/tests/integration/test_simulation_e2e.py` exercises the supported application path:

**Import recording → train with UI defaults → export that exact model → download its deployment bundle → run the unchanged Runtime recipe in MuJoCo → validate actions, timing, task score, and video.**

The test uses the real FastAPI lifecycle, isolated SQLite database, scheduler, and background workers. Only unrelated physical USB discovery is disabled. Training, export, camera capture, and action execution are not mocked. This covers application APIs and deployment recipes, not browser interactions or remote SSH trainers.

The workflow runs daily at 19:00 UTC or by manual dispatch on a self-hosted GPU and enables ACT only. A completed training job or moving arm is not a task-quality pass: the fresh model must score strictly above the no-action control.

### Local run

From `application/backend/`, install the normal hardware and test extras. Select an unused GPU; CI concurrency does not protect independently launched local processes. Allow disk and RAM for import copies, snapshots, exports, and buffered HTTP bodies.

```bash
uv sync --frozen --extra tests --extra sim-e2e --extra cuda
work=$(mktemp -d)
export STORAGE_DIR="$work/studio" SETTINGS_FILE="$work/studio/settings.json"
export SIM_E2E_OUTPUT_DIR="$work/evidence"
export SIM_E2E_DATASET_DIR=/absolute/path/to/the/pinned/recording
export SIM_E2E_CONTROLS_FILE="$SIM_E2E_OUTPUT_DIR/controls.json"
export SIM_E2E_HTTP_URL=http://127.0.0.1:8080
export SIM_E2E_OWNER=your-separately-started-conveyor_sort-owner
export SIM_E2E_RECORD_VIDEO=true
uv run --no-sync pytest tests/integration/test_simulation_e2e.py -k test_simulator_controls -v
uv run --no-sync pytest tests/integration/test_simulation_e2e.py -k test_train_export_and_run_in_simulation -v
```

Start the pinned simulator owner separately. Video recording requires FFmpeg. For a CPU run, install `--extra cpu` instead of `cuda` and set `SIM_E2E_ACCELERATOR=cpu`; the same full recording, five epochs, and rollout gates apply. There is no train-only or synthetic-smoke mode.

The pinned dataset is `physicalai-studio/conveyor-sort-sim-demos-100-episodes` at a fixed revision, supplied through `SIM_E2E_DATASET_DIR`. CI isolates `STORAGE_DIR` and `SETTINGS_FILE`; never point tests at a running Studio installation. See the [full E2E document](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/simulation-e2e-testing.md) for controls, rollout contracts, and artifact retention.

## Model formats and exports

A training model keeps one model ID, checkpoint, dataset provenance, and training history. Exporting or compressing it does not create another training-model database row. An exported package is identified by **model ID, backend, and variant ID**, with paths under `<model>/exports/<backend>/...` and optimized formats under `<model>/exports/<backend>/variants/<variant>/...`.

- Use **model format** in UI labels and workflow descriptions, including original and INT8 packages. API fields, query parameters, manifest metadata, and storage paths keep the technical name `variant`.
- `ExportPackage` in `application/backend/src/schemas/model_export.py` centralizes package paths, manifest validation, and dependency enumeration.
- `ModelExportJob` uses the `model_export` job type; `export` re-exports a checkpoint, and `int8_sym` applies OpenVINO symmetric weight compression without modifying the original package.
- Removal rejects pending or running jobs and committed-but-unpublished output. Checkpoints, training history, and unrelated packages are preserved.

The public routes retain separate backend and `variant` identifiers:

- `POST /api/models/{model_id}/exports/{backend}`: export a missing backend from its checkpoint.
- `DELETE /api/models/{model_id}/exports/{backend}`: remove the backend and all its model formats.
- `POST /api/models/{model_id}/optimize`: create the OpenVINO INT8 package.
- `DELETE /api/models/{model_id}/exports/{backend}/variants/{variant}`: remove one package.

### Validation

From `application/backend/`:

```bash
uv run pytest tests/integration/test_model_export.py tests/integration/test_model_optimization.py \
  tests/models/test_model_variants.py tests/models/test_int8_compression.py
uv run pytest tests/runtime_session tests/services/test_job_handlers.py tests/unit/core/test_scheduler.py
```

The compression smoke test needs the `nncf` extra and checks that a real compressed OpenVINO artifact still compiles on CPU. Workflow tests mock conversion and use isolated SQLite databases.

Regenerate the gitignored UI API files for each branch before type-checking or testing:

```bash
# From application/backend/
uv run physicalai-studio gen-api --target-path ../ui/src/api/openapi-spec.json
# From application/ui/
npm run build:api
npm run type-check
npm run test:unit
npm run test:component -- tests/int8-model-formats.spec.ts
```

See the [model export notes](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/model-exports.md) for the full identity, publication, and removal rules.

## Next

- [Contributing](contributing.md) for development setup and hooks.
- [Robot plugins](robot-plugins.md) and [Camera plugins](camera-plugins.md) for plugin development.
- [Troubleshooting](../how-to/troubleshooting.md) if a test or export fails.
