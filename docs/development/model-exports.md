# Model formats and exports

In **Model formats**, select a checkpoint to export its weights, compress an OpenVINO export,
run inference, or download a package. Removing a format leaves the checkpoint intact.

## Identity and storage

All checkpoints from a run share one model ID, dataset provenance, and training history.
`training-manifest.json` lists the checkpoints and identifies the default with `default_checkpoint_id`.
New runs name checkpoints by optimizer step. `final` is a role, not a directory name.

Use **model format** in UI labels and workflow descriptions, including original and INT8 packages.
API fields, query parameters, manifest metadata, and storage paths retain the technical name `variant`
for compatibility. A package is identified by **model ID, checkpoint ID, backend, and variant ID**:

```text
<model>/training-manifest.json
<model>/version_0/metrics.csv
<model>/checkpoints/step-10000/model.ckpt
<model>/checkpoints/step-10000/exports/torch/manifest.json
<model>/checkpoints/step-15000/model.ckpt             # 50% of a 30,000-step run
<model>/checkpoints/step-15000/exports/openvino/manifest.json
<model>/checkpoints/step-15000/exports/openvino/variants/int8/manifest.json
<model>/checkpoints/step-30000/model.ckpt             # default for this run
```

`extra_checkpoints` accepts up to 20 percentages (1 through 99), 50 one-based epochs and
50 one-based optimizer steps. Studio calculates percentage targets after batch-size tuning.
Triggers that land on the same optimizer step produce one weight-only milestone.
If SnapFlow starts at step 20,000 and ends at 25,000, `step-20000` holds the original weights.
The default `step-25000-snapflow` has `method: snapflow` and `parent_checkpoint_id: step-20000`.
A milestone at the transition shares the original checkpoint. Deleting the original leaves the
distilled weights usable for inference, but the training loader refuses to resume from them.

Use `training.manifest` to resolve checkpoint paths. Only a missing manifest selects the legacy
layout: `model.ckpt` and `exports/` at the model root, with `snapflow-model.ckpt` preferred
for export when present. A malformed or unreadable manifest is an error. Local and Hub imports
check exports across registered checkpoints. The only export can belong to a milestone, but all
export manifests must name the same policy.

Existing packages without Studio metadata remain original exports. Re-export jobs initially
recorded publication metadata under `studio.export`; readers supporting multiple model formats also accept that
metadata. New packages use versioned `studio.variant` metadata, including the variant ID,
compression method, creation time, and producing job ID. Runtime's artifact manifest remains
the source of truth for artifact paths and IO specifications.

`ExportPackage` in `application/backend/src/schemas/model_export.py` centralizes package paths,
manifest validation, and dependency enumeration. Original-package downloads and compression
exclude the `variants/` subtree. Full-model downloads include every published model format.
Backends with only optimized model formats remain discoverable after their original package is removed.

## Distill a saved checkpoint

For SmolVLA and Pi05, select an original checkpoint in **Model formats** and choose **Distill with SnapFlow**.
Set the number of epochs and start the job. Studio uses the original dataset snapshot and runs locally,
even if the original run used a remote trainer. The policy must be installed locally. Imported models
without a training snapshot and already distilled checkpoints are ineligible.

The UI checks `can_distill` on each checkpoint. To submit a job directly, send `{"epochs": 3}` to
`POST /api/models/{model_id}/checkpoints/{checkpoint_id}/distill`. The response is a training job.
Its epoch budget covers only distillation. Track or cancel it like any other local training job.

For example, distilling `step-15000` creates a sibling directory. Each run gets its own job suffix,
so repeating the operation leaves earlier results intact.

```text
checkpoints/
├── step-15000/model.ckpt
├── step-15000-snapflow-a1b2c3d4/
│   ├── model.ckpt
│   └── version_0/metrics.csv
└── step-30000/model.ckpt                # still the default
```

Select the new checkpoint and choose **View distillation metrics** to see that run's curves.
`GET /api/models/{model_id}/metrics?checkpoint_id=<child-id>` streams its CSV. Omit `checkpoint_id`
for the original training run. Export the child separately to run inference.

## Export jobs and removal

`ModelExportJob` uses the `model_export` job type. Its operation distinguishes checkpoint
export (`export`) from OpenVINO symmetric weight compression (`int8_sym`). The latter compresses
weights, not activations, and never modifies the original package.

Both operations share the existing job scheduler's local execution slot, process isolation,
logs, cancellation, and recovery. Each job builds in `<models_dir>/export_jobs/<job_id>/`,
outside the model's downloadable directory. Publication commits the job's completion decision
before renaming the complete package into place. When re-exporting an original alongside retained
model formats, publication leaves those formats in place, copies the new original artifacts, and
writes its manifest last. Staging remains complete until publication succeeds, and failure cleanup
never deletes retained formats. If the process exits between completion and publication,
the scheduler finishes publication using the recorded job ID. A persisted cancellation request
competes with completion on the same job row, so losing a process signal cannot publish canceled work.

Submission and backend/model-format removal serialize their filesystem decisions using the model's
database row. Removal rejects pending/running jobs and committed-but-unpublished output.
Inference holds a lease from loading through teardown. Deleting a checkpoint requires all its
exports to be idle. Removing a backend checks only that checkpoint's formats for the backend,
and removing one format checks only that package.

`GET /api/models/{model_id}` returns `default_checkpoint_id` and `checkpoints`, each with its own
`exports` and `available_actions`. Top-level exports and actions describe the default checkpoint.
Legacy models return an empty checkpoint list and a null default ID.

Pass `?checkpoint_id=<id>` on these routes to target a checkpoint, or omit it for the default:

- `POST /api/models/{model_id}/exports/{backend}`: export a missing backend from its checkpoint.
- `DELETE /api/models/{model_id}/exports/{backend}`: remove the backend and all its model formats.
- `POST /api/models/{model_id}/optimize`: create the OpenVINO INT8 package.
- `DELETE /api/models/{model_id}/exports/{backend}/variants/{variant}`: remove one package.
- `GET /api/models/{model_id}/exports/{backend}/download`: download a package. `variant` defaults to `original`.

The runtime session's `load_model` command accepts `checkpoint_id` and `variant` with the same defaults.
`DELETE /api/models/{model_id}/checkpoints/{checkpoint_id}` permanently removes the weights and all
exports for a non-default checkpoint. Studio rejects attempts to delete the default checkpoint.

Use `available_actions` rather than inferring export capability from missing files. Checkpoint
exports require the policy and backend dependencies. Re-exporting an original preserves retained variants.

## RTC and SnapFlow follow-ups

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
  tests/models/test_model_variants.py tests/models/test_int8_compression.py tests/integration/test_checkpoint_distillation.py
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
