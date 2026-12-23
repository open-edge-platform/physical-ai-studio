---
sidebar_position: 5
---

# Model policies

Reference for how Physical AI Studio discovers and exposes `physicalai-train` policies in the training UI. For implementing a first-party policy family under `library/src/physicalai/policies/`, see the [PhysicalAI library policy guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/explanation/policy/base.md) and the [`add-policy` contributor skill](https://github.com/open-edge-platform/physical-ai-studio/blob/main/skills/contributing/add-policy/SKILL.md).

## Ownership boundary

- **Training library (`library/`):** owns policy architectures (`config.py`, `model.py`, `policy.py`), discovery (`list_physicalai_policies()`), Lightning training, and `ExportablePolicyMixin` export backends.
- **Studio (`application/backend/`):** owns the UI allowlist (`_STUDIO_POLICIES`), capability metadata (minimum VRAM, Hugging Face requirements, camera slots, AWS Batch instance tiers, LoRA/SnapFlow flags), and backend dependency extras.

Policies present in `physicalai-train` but absent from Studio's allowlist remain usable through Python and the `physicalai` CLI, but cannot be selected or submitted in Studio.

## Studio policy catalog (`policy_catalog.py`)

Studio resolves selectable policies in `application/backend/src/training/policy_catalog.py` by intersecting `list_physicalai_policies()` with `_STUDIO_POLICIES` and verifying installed extras (`missing_policy_dependencies`).

| Symbol | File | Purpose |
| ------ | ---- | ------- |
| `_STUDIO_POLICIES` | `application/backend/src/training/policy_catalog.py` | Allowlist of `AvailablePolicy(id, name, description, min_vram)` entries selectable in Studio's training wizard |
| `HUGGINGFACE_REQUIREMENTS` | `application/backend/src/training/policy_catalog.py` | Maps policy ID to `(repo_id, required)` tuples checked by `/api/policies/{policy}/training-backend/{backend}/huggingface-access` |
| `POLICY_CAMERA_SLOTS` | `application/backend/src/training/policy_catalog.py` | Optional `PolicyCameraSlot(id, name, description, is_required)` definitions for policies with fixed camera-view semantics (such as SmolVLA's `camera1`/`camera2`/`camera3`) |
| `POLICY_TRAINING_CONFIGURATIONS` | `application/backend/src/training/policy_catalog.py` | Optional per-policy `PolicyTrainingConfiguration` default overrides |
| `AWS_POLICY_INSTANCE_TYPES` | `application/backend/src/training/policy_catalog.py` | Maps policy ID to the AWS Batch instance type (`g4dn.2xlarge`, `g6e.2xlarge`, `g7e.8xlarge`) |
| `AWS_POLICY_EXPORT_BACKENDS` | `application/backend/src/training/policy_catalog.py` | Declares export backends supported by the provisioned AWS Batch image per policy |
| `PEFT_POLICIES` | `application/backend/src/training/job.py` | Policy IDs that expose LoRA / DoRA training options (`pi05`, `molmoact2`) |
| `SNAPFLOW_POLICIES` | `application/backend/src/training/job.py` | Flow-matching policy IDs that expose SnapFlow self-distillation (`pi05`, `smolvla`) |

## Exposing a library policy in Studio

To make an existing `physicalai-train` policy selectable in Studio:

1. Verify the policy is discoverable by `physicalai.policies.list_physicalai_policies()` and its constructor supports Studio's training job arguments.
2. Add its optional extra (if any) to `physicalai-train[...]` in `application/backend/pyproject.toml` and update `uv.lock`.
3. Add an `AvailablePolicy` entry to `_STUDIO_POLICIES` in `application/backend/src/training/policy_catalog.py` with measured `min_vram`.
4. Add optional entries to `HUGGINGFACE_REQUIREMENTS`, `POLICY_CAMERA_SLOTS`, `AWS_POLICY_INSTANCE_TYPES` / `AWS_POLICY_EXPORT_BACKENDS`, `PEFT_POLICIES`, or `SNAPFLOW_POLICIES` as applicable.
5. Update the user-facing policy table in [Training](../how-to/training.md#train-a-new-model-policy).

## Related

- [Training how-to](../how-to/training.md) for the user-facing policy comparison table.
- [Policy base classes](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/explanation/policy/base.md) and [Engine and frameworks](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/explanation/policy/engine-and-frameworks.md).
- [`add-policy` contributor skill](https://github.com/open-edge-platform/physical-ai-studio/blob/main/skills/contributing/add-policy/SKILL.md) for first-party policies in `library/`.
- [Add a model plugin](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/how-to/engine/add-a-model-plugin.md) for third-party model plugins.
