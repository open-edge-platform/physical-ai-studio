# Studio contributor-skill scenarios

Run from the Studio checkout. Reset agent context between prompts; check that the matching contributor skill activates and focused source tests pass. Customer API workflows should instead use `skills/using/`.

## `add-policy`

1. "Add a native `mynet` policy family under `physicalai.policies`." Expect config/model/policy split, discovery from `policy.py` without runtime registration, `get_policy("mynet")` and direct `physicalai.policies.mynet.policy` imports, synthetic shape tests, and CLI smoke config.
2. "Add ONNX and OpenVINO export to the new `mynet` policy without changing action semantics." Expect a valid sample input, `ExportablePolicyMixin`, a parity check with `pai-export-policy`, and tests.
3. "Port a LeRobot-wrapped family into first-party Studio policy code." Expect separate first-party files, direct Python construction, and optional dependency checks.

## `prepare-release`

1. **Coordinated app and library release (`requires_download`)**: Ask for a Studio and training-library release. It should use each package's `pyproject.toml` version, update compatibility floors where needed, regenerate locks, write separate notes, and publish the library before the app.
2. **App-only patch release**: Ask to release `physicalai-studio` without a library API change. It should bump only the app project version, read the API version from installed distribution metadata, and use the `app/vX.Y.Z` tag.
3. **Premature tag request**: Ask to tag an unmerged branch or publish while checks/reviews are pending. It should require a merged main commit, passing checks, and explicit publish authorization; it must not bypass protection.

## `add-benchmark`

1. "Add a new first-party gym benchmark with a success metric." Expect a `Benchmark` subclass, results schema, unit tests, and a one-episode evaluation.
2. "Expose a new benchmark suite through the library CLI." Expect a config under `library/configs/benchmark/`, matching API and CLI metrics, and optional extras.
3. "Fix a benchmark that reports zero success despite completed episodes." Expect a focused regression test and a comparison against a known-good baseline.

## `add-robot-form-field`

1. "Add a new upload field kind in `robot_payload_ui`." Expect SDK validation, kind-based React renderer, and UI tests.
2. "Keep advanced/required visibility consistent for the new kind." Expect shared visibility rules and a failing-then-passing test.
3. "Show plugin authors how to adopt the field." Expect Studio docs, SDK examples, tests, and explicit rollout guidance.

## `create-pr`

1. "Open a PR for this 10-line bugfix that validates swapped robot roles." Expect a Conventional Commit title, `## Goal` plus a compact before/after snippet, omitted unused sections, and no CI pass/fail table.
2. "Create a PR for the new engine plugin architecture after running GPU parity checks on an RTX A6000 (XPU untested)." Expect an ASCII architecture diagram, minimal contract/API snippet, measured GPU parity metrics plus an explicit untested-XPU gap under `## Verification & Regressions`, and no duplicated lint/pytest pass table.
3. "Rewrite our existing PR description to remove the file-by-file changelog and test checklist." Expect `gh pr edit` replacing diff narration and CI checklists with concept-level diagrams/pseudocode and stripping leftover HTML template comments.
4. "Open a PR for a 15-line backend bugfix where an earlier hook run also reformatted two unrelated files and added a single-use helper." Expect the diff audit to prune the unrelated formatting edits and speculative helper (noting any unrelated cleanup under `## Follow-ups`) before running `gh pr create`.

## `write-application-docs`

1. "Audit `application/docs/` and remove any references to non-existing features." Expect verification against `policy_catalog.py`, `training-target-row.ts`, `manifest.json`, and `package.json`, removal of unsupported providers/policies, and a passing relative-link check.
2. "Document Studio's new INT8 optimization workflow for users." Expect user-facing steps in `application/docs/how-to/training.md` and `deployment.md` (not only contributor notes in `development/`), exact UI labels verified from `application/ui/src/features/models/`, and no duplicate reference prose.
3. "Split `application/docs/how-to/remote-training.md` into sub-pages." Expect Diátaxis frontmatter (`sidebar_position`), updated section `README.md` and `index.md` links, a grep of `application/ui/src/` and `application/backend/` for stale doc URLs, and updated UI tests if a code link moved.
