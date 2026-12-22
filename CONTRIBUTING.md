# Contributing to Physical AI Studio

## Getting Started

This is a monorepo with three main components:

| Component                    | Location               | Documentation                                    | Description                                    |
| ---------------------------- | ---------------------- | ------------------------------------------------ | ---------------------------------------------- |
| **Library** (VLA framework)  | `library/`             | [library/README.md](./library/README.md)         | Core vision-language-action policy framework   |
| **Backend** (FastAPI server) | `application/backend/` | [application/README.md](./application/README.md) | API server built on top of the library         |
| **Frontend** (React UI)      | `application/ui/`      | [application/README.md](./application/README.md) | Web interface for interacting with the backend |

The library is standalone, while the application (backend + frontend) provides a GUI on top of it.

Each project has its own virtual environment, dependencies, and setup instructions.

### Testing Local Runtime and Plugin Changes

When developing a robot or camera plugin, use `uv run --with-editable` to test your local checkout in Studio without changing either project's `pyproject.toml` or reverting dependency settings before a PR.

From the repository root, start the backend with temporary overrides for the Runtime and the plugin you are developing. For example, to test the first-party SO101 plugin:

```bash
cd application/backend
PHYSICALAI_CHECKOUT=/absolute/path/to/physicalai

uv run --frozen --extra xpu \
  --with-editable "$PHYSICALAI_CHECKOUT" \
  --with-editable "$PHYSICALAI_CHECKOUT/plugins/robots/physicalai-so101-plugin" \
  physicalai-studio serve
```

- Replace `xpu` with `cpu` or `cuda` for your hardware, and replace the plugin path as needed.
- Editable packages use your local Python source changes; restart the backend to load changes unless your development server reloads them automatically.
- Overrides apply only to that invocation and are not saved to dependency manifests or lockfiles. `--frozen` prevents updating `uv.lock`; the existing lockfile must already be suitable for the base Studio environment.
- Studio's backend and its editable `physicalai-train` dependency share one environment, so you do not need to override Runtime sources in `library/pyproject.toml` too.
- Include the same override flags when running backend tests. When running commands separately from `library/`, pass the Runtime override there as well.

Run Studio without the `--with-editable` flags to use its declared dependencies again. Temporary overrides are useful for development, but you must still verify that the published Runtime and plugin versions satisfy the project's dependency requirements before merging.

See uv's [per-invocation dependency documentation](https://docs.astral.sh/uv/concepts/projects/run/#requesting-additional-dependencies) for details.

## Code Quality

We use [prek](https://prek.j178.dev/) (Rust-based pre-commit) for code quality hooks.

### Install prek

```bash
# Using cargo
cargo install prek

# Or using the install script
curl -fsSL https://prek.j178.dev/install.sh | sh
```

### Install Git Hooks

```bash
prek install
```

### Run Hooks Manually

```bash
# Staged files (default)
prek run

# Committed changes on your branch
prek run --from-ref origin/main --to-ref HEAD

# Explicit paths (including unstaged edits)
prek run --files path/to/file.py

# Single workspace project (staged or branch diff)
prek run library/
prek run --from-ref origin/main --to-ref HEAD application/backend/

# Full repo sweep (use for CI or explicit repo-wide maintenance only)
prek run --all-files
```

## Commit Messages

Use [conventional commits](https://www.conventionalcommits.org/):

- `feat:` - new features
- `fix:` - bug fixes
- `docs:` - documentation changes
- `refactor:` - code refactoring
- `test:` - adding tests
- `chore:` - maintenance tasks

Write clear, concise messages. Reference issue numbers when applicable.

## External Contributions

We welcome meaningful external contributions — new capabilities, substantial fixes, and well-scoped improvements backed by a clear problem statement.

- **Start with an issue.** Before opening an external PR, open an issue (or pick one labeled `help wanted` / `accepted`, or convert an aligned discussion into a tracked issue) so scope and design are agreed with maintainers first. Unsolicited drive-by PRs (speculative micro-fixes, unsolicited refactors, or style tweaks) may be closed without detailed review and redirected to an issue.
- **Prefer plugins for new hardware and frameworks.** Build new robot integrations as external plugins first (see Runtime's `pai-create-robot-plugin` skill) rather than modifying Studio core; reserve core PRs for shared abstractions and accepted issues.
- **First-time fork CI.** GitHub Actions workflows on external fork PRs require maintainer approval before running.

## Verification Tiers

Match verification to what the PR touches and report non-CI results (plus any untested paths) under `## Verification & Regressions`:

| Change boundary                                                                                                                         | Required verification                                                                                                                           |
| --------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| **Pure software & docs** (UI, FastAPI backend, config/schema, CLI routing, docs)                                                        | Standard CI (plus focused unit/integration tests for code changes)                                                                              |
| **Policies, training/eval loops, benchmarks** (`library/src/physicalai/{policies,train,benchmark}/`)                                    | Simulation/gym benchmarks (e.g. PushT, Libero) or numerical parity checks                                                                       |
| **Hardware-coupled & accelerator paths** (CUDA/XPU training, OpenVINO/ONNX/ExecuTorch export parity, live robot/camera recording flows) | Target hardware run (device, driver/SDK version, observed metrics/parity deltas), unless a maintainer explicitly agrees to validate on hardware |

If you do not have access to the target hardware (and do not have an explicit maintainer waiver), open a bug report or feature issue instead of an untested PR.

## Contribution Bar

Regardless of the tools or coding agents used, contributors are accountable for:

- **Architectural direction** — owning the design choices, boundaries, and tradeoffs.
- **Scoped, coherent diffs** — keeping PRs focused without unrelated edits, dead code, or boilerplate sprawl.
- **Real verification** — running the appropriate verification tier above and stating untested gaps honestly.
- **Direct review engagement** — answering design feedback directly rather than piping reviewer comments blindly into an automated loop.

Unsolicited, unverified, or sprawling PRs may be closed without detailed review.

## Pull Requests

- Follow Conventional Commits for the PR title (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`, `ci:`, `perf:`, `revert:`).
- Follow [`.github/pull_request_template.md`](./.github/pull_request_template.md): explain concepts with ASCII diagrams and/or (for code changes) language-tagged pseudocode or snippets — whichever adds distinct signal — delete unused sections, and report only non-CI evidence.
- Link the tracked issue (`Fixes #123` / `Refs #123`) under `## Goal` (required for external PRs).
- Sign commits with `git commit -s` (DCO).

## Agent Guidance

- [AGENTS.md](./AGENTS.md) — canonical repo guide for humans and coding agents.
- [skills/README.md](./skills/README.md) — repo-specific agent skills (including `create-pr`).

## Coding Standards

See [docs/development/coding-standards.md](./docs/development/coding-standards.md) for repo-wide coding standards.

For `library/` code, also follow [library/docs/development/security.md](./library/docs/development/security.md).

---

## License

Physical AI Studio is licensed under the terms in [LICENSE](./LICENSE). By contributing to the project, you agree to the license and copyright terms therein and release your contribution under these terms.

## Sign Your Work

Please use the sign-off line at the end of the patch. Your signature certifies that you wrote the patch or otherwise have the right to pass it on as an open-source patch. The rules are pretty simple: if you can certify the below (from [developercertificate.org](http://developercertificate.org/)):

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.
660 York Street, Suite 102,
San Francisco, CA 94110 USA

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

Then you just add a line to every git commit message:

```
Signed-off-by: Joe Smith <joe.smith@email.com>
```

Use your real name (sorry, no pseudonyms or anonymous contributions.)

If you set your `user.name` and `user.email` git configs, you can sign your commit automatically with `git commit -s`.
