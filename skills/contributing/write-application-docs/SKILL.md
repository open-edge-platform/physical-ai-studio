---
name: write-application-docs
description: Writes, updates, and reviews user and contributor documentation under application/docs/ in Physical AI Studio. Use when adding or editing Studio tutorials, how-to guides, reference pages, explanation docs, or contributor guides, or auditing application docs against the codebase. DO NOT USE FOR library API docs under library/docs/ or Runtime docs in the openvinotoolkit/physicalai repository.
license: Apache-2.0
---

# Writing Physical AI Studio Application Docs

Write and maintain user and contributor documentation under `application/docs/` using the Diátaxis structure, verified directly against the Studio codebase so docs never describe non-existent features, stale UI labels, or broken paths.

## Documentation Layout

`application/docs/` is organized by Diátaxis quadrant with explicit `sidebar_position` frontmatter so it renders both on GitHub and inside the Robotics AI Suite Docusaurus documentation site (`open-edge-platform/robotics-ai-suite`). Keep Docusaurus-compatible frontmatter (`sidebar_position`, `sidebar_label`), admonitions (`:::note`, `:::tip`, `:::warning`), relative internal links within `application/docs/`, and canonical GitHub URLs for files outside `application/docs/` so pages build cleanly on the docs site without broken links.

| Directory | Quadrant / Audience | Purpose |
| --------- | ------------------- | ------- |
| `application/docs/index.md` | Home | Top-level entry point and task routing tables for users and contributors |
| `application/docs/getting-started/` | Tutorials (users) | End-to-end learning path from install to standalone Runtime deployment |
| `application/docs/how-to/` | How-to guides (users) | Goal-oriented operational tasks (`environments`, `datasets`, `training`, `remote-training/*`, `deployment`, `plugins`, `simulation`, `backup`, `updating`, `troubleshooting`) |
| `application/docs/explanation/` | Explanation (users & contributors) | Concepts, data/privacy boundaries, and internal architecture (`runtime-session-architecture`, `robot-plugin-architecture`) |
| `application/docs/reference/` | Reference (users & operators) | Concise contracts, CLI entry points (`commands.md`), and `training-backends/*` boundaries |
| `application/docs/development/` | Contributor guides | Dev setup, plugin development, coding standards, and test suites |

## Workflow

1. **Choose the right quadrant and avoid duplication.**
   - Put step-by-step procedures in `how-to/` (or `getting-started/` for first-time end-to-end walkthroughs).
   - Put contracts, limits, environment variables, and comparison tables in `reference/`; link to `how-to/` instead of repeating setup steps.
   - Keep user workflows (`how-to/plugins.md`, `how-to/training.md`) separate from contributor internals (`development/robot-plugins.md`, `development/testing-and-standards.md`).
   - Add YAML frontmatter (`sidebar_position`, plus `sidebar_label` on section `README.md` pages) and update parent index/navigation tables (`application/docs/index.md`, section `README.md`, and `application/README.md` when relevant).
   - Done when: every new or moved page has a single clear Diátaxis home and is reachable from its section `README.md`.

2. **Verify every claim against the codebase before writing.**
   Never document planned, removed, or speculative features (for example, cloud providers without a native integration, library-only policies not enabled in Studio, or outdated test runners). Check these canonical sources:
   - **Selectable Studio policies, VRAM, Hub repos, camera slots, AWS Batch tiers:** `application/backend/src/training/policy_catalog.py` (`_STUDIO_POLICIES`, `HUGGINGFACE_REQUIREMENTS`, `POLICY_CAMERA_SLOTS`, `AWS_POLICY_INSTANCE_TYPES`) and `application/backend/src/training/job.py` (`PEFT_POLICIES`, `SNAPFLOW_POLICIES`).
   - **Training targets and exact UI picker labels:** `application/ui/src/features/training-targets/training-targets-table/training-target-row.ts` (`INSTANCE_TYPES`) and `application/backend/src/services/training_backends/`.
   - **Curated robot, camera, and simulation plugins:** `application/backend/src/plugins/manifest.json`.
   - **Storage layout and settings:** `application/backend/src/settings.py`.
   - **Docker commands, profiles, ports, and volumes:** `application/docker/docker-compose.yaml` and `application/docker/README.md`.
   - **CLI entry points and subcommands:** `application/backend/pyproject.toml` (`[project.scripts]`) and `application/backend/src/cli/`.
   - **UI dev commands and test runners:** `application/ui/package.json` (`rstest`, `playwright`, `rsbuild`).
   - **Model export and optimization routes:** `application/backend/src/api/models.py`.
   - Done when: every UI label, policy name, backend name, CLI command, API route, and path matches the current codebase.

3. **Write concise, concrete, safe docs.**
   - Follow `docs/development/coding-standards.md` writing style: state the point first, use active voice, avoid hedging/filler.
   - Prefer concrete paths, commands, and compact comparison tables over abstract checklists (for example, real `STORAGE_DIR` paths and exact `docker compose` / `uv run` commands).
   - Keep safety and security callouts accurate: hardware emergency stop for physical motion, loopback-only restrictions (SSH/Modal), token scoping, and cloud cost/resource cleanup boundaries.
   - Do not leave internal TODO comments (such as `[//]: # "Screenshot suggestion: ..."`) in published docs.
   - Done when: a reader can execute every documented step verbatim without guessing paths or UI labels.

4. **Maintain internal and outbound links.**
   - Use relative links between pages inside `application/docs/` (e.g., `../how-to/training.md`).
   - Use canonical GitHub URLs (`https://github.com/open-edge-platform/physical-ai-studio/blob/main/...` or `https://github.com/openvinotoolkit/physicalai/blob/main/...`) for files outside `application/docs/`.
   - Whenever you rename, split, or remove a doc page, grep `application/ui/src/`, `application/backend/`, `README.md`, and `skills/` for references to the old path and update them (plus any unit tests asserting on those URLs).
   - Done when: zero broken relative links and zero stale references to moved docs remain in code or docs.

## Verify

Run from the repository root:

```bash
# 1. Verify all relative markdown links and assets in application/docs/ and application/README.md
python3 -c '
import re, pathlib
root = pathlib.Path("application/docs")
files = list(root.rglob("*.md")) + [pathlib.Path("application/README.md")]
link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
broken = []
for f in files:
    for m in link_re.finditer(f.read_text()):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path_part = target.split("#")[0]
        if path_part and not (f.parent / path_part).resolve().exists():
            broken.append((str(f), target))
assert not broken, f"Broken links: {broken}"
print("All relative links valid.")
'

# 2. Check for broken repo-local GitHub links
python3 -c '
import re, pathlib
root = pathlib.Path("application/docs")
files = list(root.rglob("*.md")) + [pathlib.Path("application/README.md")]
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

If UI files were updated to fix doc URLs, run the affected UI unit tests and ESLint from `application/ui/`:

```bash
npx rstest <affected-test-file>
npx eslint <affected-files> --max-warnings 0
```

## References

- `application/docs/index.md`
- `docs/development/coding-standards.md`
- `application/backend/src/training/policy_catalog.py`
- `application/ui/src/features/training-targets/training-targets-table/training-target-row.ts`
- `application/backend/src/plugins/manifest.json`
- `application/backend/src/settings.py`
- `https://github.com/open-edge-platform/robotics-ai-suite` (Robotics AI Suite Docusaurus documentation site)
