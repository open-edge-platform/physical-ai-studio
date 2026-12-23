---
name: write-library-docs
description: Writes, updates, and reviews user and contributor documentation under library/docs/ for physicalai-train (Physical AI Learning). Use when adding or editing library tutorials, how-to guides, policy reference pages, explanation docs, or library development guides, or auditing library docs against the codebase. DO NOT USE FOR Studio application UI docs under application/docs/ or Runtime docs in the openvinotoolkit/physicalai repository.
license: Apache-2.0
---

# Writing Physical AI Learning (`library/`) Docs

Write and maintain documentation under `library/docs/` for `physicalai-train` using the Diátaxis structure, verified directly against `library/` source code so docs never drift from actual policies, extras, export backends, or CLI configs.

## Documentation Layout

`library/docs/` is organized by Diátaxis quadrant with explicit `sidebar_position` frontmatter so it renders both on GitHub and inside the Robotics AI Suite Docusaurus documentation site (`open-edge-platform/robotics-ai-suite`). Keep Docusaurus-compatible frontmatter (`sidebar_position`, `sidebar_label`), math blocks, admonitions (`:::note`, `:::tip`, `:::warning`), relative internal links within `library/docs/`, and canonical GitHub URLs for files outside `library/docs/`.

| Directory                       | Quadrant / Audience      | Purpose                                                                                                                                                                              |
| ------------------------------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `library/docs/index.md`         | Home (`1`)               | Quick start, workflow overview, supported policies table, and native framework engines                                                                                               |
| `library/docs/getting-started/` | Tutorials (`2`)          | Ordered onboarding path (`installation`, `quickstart`, `first-benchmark`, `first-deployment`, `physical-ai-studio`)                                                                  |
| `library/docs/how-to/`          | How-to guides (`3`)      | Flat, hyphenated task guides (`cli.md`, `benchmark.md`, `export-inference.md`, `snapflow-distillation.md`, `image-augmentations.md`, `distributed-xpu.md`, `recording-a-dataset.md`) |
| `library/docs/policies/`        | Policy catalog (`4`)     | One page per first-party policy (`sidebar_position: 1..N`), with `lerobot.md` pinned at `99`                                                                                         |
| `library/docs/explanation/`     | Explanation (`5`)        | Architecture and design docs (`benchmark/`, `cli/`, `data/`, `eval/`, `export/`, `gyms/`, `inference/`, `policy/`, `trainer/`)                                                       |
| `library/docs/development/`     | Contributor guides (`7`) | Library security rules (`security.md`), model plugins (`add-a-model-plugin.md`), Studio monorepo integration (`physical-ai-studio.md`), Pyrefly baseline                             |

## Workflow

1. **Choose the right section and follow naming conventions.**

   - Keep `library/docs/how-to/` flat with kebab-case filenames (no nested subdirectories or `_category_.json` files).
   - For a new first-party policy page under `library/docs/policies/<slug>.md`, assign the next sequential `sidebar_position` before `lerobot.md` (`99`), and follow the standard layout: shields badges (GitHub source, Extra, License, Hugging Face / Paper), `## At a Glance` table, `## Architecture` (`../assets/policies/<slug>-architecture.svg`), `## Installation`, `## Quick Start`, and `## Configuration`.
   - Update `library/docs/index.md` and `library/docs/policies/README.md` when adding or changing a policy.
   - Do not duplicate Runtime `physicalai.config` documentation; link to `https://github.com/openvinotoolkit/physicalai/tree/main/docs/how-to/config` instead.
   - Do not commit `"coming soon"` or `"TBA"` stub pages or dead table rows.
   - Done when: every new or moved page sits in one clear Diátaxis section and is linked from its section `README.md`.

2. **Verify every technical claim against the codebase.**
   Check these canonical sources before writing or reviewing:

   - **Policy classes, configs, and export backends:** `library/src/physicalai/policies/<name>/policy.py`, `config.py`, `export.py` (`get_supported_export_backends()` and `ExportablePolicyMixin`).
   - **Optional extras:** `library/pyproject.toml` (`[project.optional-dependencies]`).
   - **Shipped CLI training configs:** `library/configs/physicalai/` and `library/configs/lerobot/`.
   - **Studio UI availability:** `application/backend/src/training/policy_catalog.py` (`_STUDIO_POLICIES`) when noting whether a policy is selectable in Studio vs. library-only.
   - **Security and coding rules:** `library/docs/development/security.md` and `docs/development/coding-standards.md`.
   - Done when: every class path, extra name, export backend list, default hyperparameter, and config path matches the codebase.

3. **Maintain internal and outbound links.**
   - Use relative links inside `library/docs/` (e.g., `../how-to/export-inference.md`).
   - Use canonical GitHub URLs (`https://github.com/open-edge-platform/physical-ai-studio/blob/main/...` or `https://github.com/openvinotoolkit/physicalai/blob/main/...`) for files outside `library/docs/` (including `application/docs/`, `CONTRIBUTING.md`, and Runtime docs).
   - Whenever you rename, flatten, or remove a doc page, grep `skills/`, `library/src/`, `library/tests/`, `library/configs/`, and `library/README.md` for references to the old path and update them.
   - Done when: zero broken relative links and zero stale references to moved docs remain across the repo.

## Verify

Run from the repository root:

```bash
# 1. Verify all relative markdown links and assets in library/docs/ and library/README.md
python3 -c '
import re, pathlib
root = pathlib.Path("library/docs")
files = list(root.rglob("*.md")) + [pathlib.Path("library/README.md")]
link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
broken = [
    (str(f), m.group(1))
    for f in files
    for m in link_re.finditer(f.read_text())
    if not m.group(1).strip().startswith(("http://", "https://", "mailto:", "#"))
    and m.group(1).strip().split("#")[0]
    and not (f.parent / m.group(1).strip().split("#")[0]).resolve().exists()
]
assert not broken, f"Broken links: {broken}"
print("All relative links valid.")
'

# 2. Check for broken repo-local GitHub links
python3 -c '
import re, pathlib
root = pathlib.Path("library/docs")
files = list(root.rglob("*.md")) + [pathlib.Path("library/README.md")]
link_re = re.compile(r"https://github\.com/open-edge-platform/physical-ai-studio/(?:blob|tree)/main/([^)#\s]+)")
broken = [
    (str(f), m.group(1))
    for f in files
    for m in link_re.finditer(f.read_text())
    if not pathlib.Path(m.group(1)).exists()
]
assert not broken, f"Broken repo links: {broken}"
print("All repo GitHub links valid.")
'
```

## References

- `library/docs/index.md`
- `library/docs/policies/README.md`
- `library/pyproject.toml`
- `docs/development/coding-standards.md`
- `https://github.com/open-edge-platform/robotics-ai-suite` (Robotics AI Suite Docusaurus documentation site)
