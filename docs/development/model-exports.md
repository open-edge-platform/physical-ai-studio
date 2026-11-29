# Model formats and exports

Model exports are delivered in three sequential changes:

1. Re-export a stored checkpoint to a missing, supported backend.
2. Remove a backend export without deleting its checkpoint or training history.
3. Create OpenVINO INT8 model formats, select them for inference/download, and remove individual model formats.

4. Create RTC-capable OpenVINO formats, including RTC + INT8, from a stored checkpoint.

Guided RTC execution is implemented on a separate branch from export creation.
Additional SnapFlow formats remain a follow-up.

## Identity and storage

A training model retains one model ID, checkpoint, dataset provenance, and training history.
Exporting or compressing it does not create another training-model database row.

Use **model format** in UI labels and workflow descriptions, including original and INT8 packages.
API fields, query parameters, manifest metadata, and storage paths retain the technical name `variant`
for compatibility. An exported package is identified by **model ID, backend, and variant ID**:

```text
<model>/model.ckpt
<model>/exports/<backend>/manifest.json             # original package
<model>/exports/<backend>/...                       # original artifacts and dependencies
<model>/exports/<backend>/variants/int8/manifest.json
<model>/exports/<backend>/variants/int8/...
```

Existing packages without Studio metadata remain original exports. Re-export jobs initially
recorded publication metadata under `studio.export`; readers supporting multiple model formats also accept that
metadata. New packages use versioned `studio.variant` metadata, including the variant ID,
compression method, creation time, and producing job ID. Runtime's artifact manifest remains
the source of truth for artifact paths and IO specifications.

`ExportPackage` in `application/backend/src/schemas/model_export.py` centralizes package paths,
manifest validation, and dependency enumeration. Original-package downloads and compression
exclude the `variants/` subtree. Full-model downloads include every published model format.
Backends with only optimized model formats remain discoverable after their original package is removed.

## Export jobs and removal

`ModelExportJob` uses the `model_export` job type. Its operation distinguishes checkpoint
export (`export`) from OpenVINO symmetric weight compression (`int8_sym`). The latter compresses
weights, not activations, and never modifies the original package.

Both operations share the existing job scheduler's local execution slot, process isolation,
logs, cancellation, and recovery. Each job builds in `<models_dir>/export_jobs/<job_id>/`,
outside the model's downloadable directory. Publication commits the job's completion decision
before renaming the complete package into place. If the process exits between those actions,
the scheduler finishes publication using the recorded job ID. A persisted cancellation request
competes with completion on the same job row, so losing a process signal cannot publish canceled work.

Submission and backend/model-format removal serialize their filesystem decisions using the model's
database row. Removal rejects pending/running jobs and committed-but-unpublished output.
Inference holds an export lease from loading through teardown; backend deletion excludes every
model format's lease, while individual model-format deletion only excludes that package. Checkpoints, training history,
and unrelated packages are preserved.

The public routes retain separate backend and `variant` identifiers:

- `POST /api/models/{model_id}/exports/{backend}`: export a missing backend from its checkpoint.
- `DELETE /api/models/{model_id}/exports/{backend}`: remove the backend and all its model formats.
- `POST /api/models/{model_id}/optimize`: create the OpenVINO INT8 package.
- `DELETE /api/models/{model_id}/exports/{backend}/variants/{variant}`: remove one package.
- Backend downloads and runtime-session model loading accept a `variant` ID, defaulting to `original`.

Model details advertise supported `available_actions`; the UI does not infer export capability
from a missing directory alone. Checkpoint exports require the policy and backend dependencies
to be installed. Existing nonempty or empty backend directories are not overwritten by checkpoint
export; remove the backend first to retry it. A backend with retained model formats is likewise not
offered for original re-export until that backend is removed.

## RTC and SnapFlow follow-ups

### RTC-capable exports

`POST /api/models/{model_id}/exports/openvino/variants` takes `source_variant` and
`operation` (`rtc` or `int8_sym`). RTC re-exports a SmolVLA or Pi0.5 checkpoint with
`RTCPolicyMixin.rtc_enabled = True`; it does not add RTC to an existing graph in place.
The policy must use its full action chunk (`n_action_steps == chunk_size`). Existing
packages and checkpoints remain unchanged. Metadata records the source format, RTC
capability, compression, and checkpoint kind so subsequent operations select the same weights.

Original → RTC → RTC + INT8 and Original → INT8 → RTC + INT8 use the same canonical
`rtc-int8` target. Compression of an existing RTC export does not require a checkpoint.

Running RTC-capable exports with sync/async execution requires Runtime PR
[openvinotoolkit/physicalai#497](https://github.com/openvinotoolkit/physicalai/pull/497).
Its current head (`dd4c62b3627205089d68058ee72e24691915ca8d`) predates isolation APIs
Studio uses. Keep the existing dependency pin until that PR is rebased/merged; do not
replace it with the older head. Validate against a temporary integration of #497 on
the current pin. The export-only change is kept separate from guided execution,
latency tracking, RTC control fields, and the new execution mode.

### Guided RTC execution

The runtime-session worker forwards the four RTC inputs over its existing inference
RPC. Its readiness response reports the loaded graph's RTC input names; this is not
a model preparation protocol. `ProcessModel` provides Runtime's callable interface
and measures RPC latency with one tracker shared with `RTCExecution`.

RTC-capable exports can use sync, async, or guided RTC execution. Ordinary exports
cannot select guided RTC. The selected package declares the action chunk size;
`execution_horizon` must be positive and at most half that size. Guidance is finite
and nonnegative. Runtime owns the executor and action queue; Studio does not duplicate
the RTC algorithm.

Guided runtime downloads include `run_rtc.py`, which reads `runtime.yaml` and shares
one latency tracker between `InferenceModel` and `RTCExecution`. YAML alone constructs
separate objects, so the plain CLI recipe uses a zero-delay estimate. Hardware
settings and tuning remain in the Runtime-owned config format. The dependency on #497
still needs an upstream rebase/merge before these branches are ready to ship.

### Additional follow-ups

Keep the export backend as the serialization/execution format (`openvino`, `onnx`, `torch`, or
`executorch`). RTC and SnapFlow must not become fake backend formats or replace the training
model's identity. Decide whether each feature needs a distinct exported graph, a distinct source
checkpoint, or only runtime configuration before adding an operation.

For features that produce another package:

- Extend the validated variant-ID and operation allowlists; do not accept arbitrary filesystem paths.
- Keep package identity separate from transformation metadata. `int8` is a package ID;
  `int8_sym` describes its weight-compression recipe. Additional recipe dimensions can describe RTC,
  SnapFlow, and supported combinations without treating every model format as an INT8 model.
- Replace the current two-operation target selection with an explicit recipe-to-target mapping when
  adding a third operation. Define source package/checkpoint selection and collision rules explicitly.
- Add capabilities only for policy/backend combinations the library actually supports. Reuse the
  export worker's staging, publication, cancellation, recovery, and inference-lease lifecycle.
- Preserve existing `original` and `int8` package paths and default loading behavior. Extend UI labels,
  selection, downloads, import validation, and removal tests alongside new manifest metadata.

SnapFlow already appears in training-model properties. Do not label an ordinary checkpoint export
as newly distilled or add post-training distillation unless the source checkpoint and library
workflow support it. Runtime-only RTC settings should remain runtime configuration rather than
creating duplicate artifact packages.

## Validation

From `application/backend/`:

```bash
uv run pytest tests/integration/test_model_export.py tests/integration/test_model_optimization.py \
  tests/models/test_model_variants.py tests/models/test_int8_compression.py
uv run pytest tests/runtime_session tests/services/test_job_handlers.py tests/unit/core/test_scheduler.py
```

The compression smoke test needs the `nncf` extra and checks that a real compressed OpenVINO
artifact still compiles on CPU. Workflow tests mock conversion and use isolated SQLite databases.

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
