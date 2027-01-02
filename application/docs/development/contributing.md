---
sidebar_position: 1
---

# Contributing

This guide sets up a development environment for Physical AI Studio, shows how to test local changes to Runtime and plugin packages, and summarizes the repository's pull-request conventions. The repository-wide [Contributing guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/CONTRIBUTING.md) remains the canonical policy source.

## Repository layout

Physical AI Studio is a monorepo with three main components:

| Component                      | Location               | Documentation                                                                                          | Description                                    |
| ------------------------------ | ---------------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------- |
| **Library** (VLA framework)    | `library/`             | [library/README.md](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/README.md) | Core vision-language-action policy framework   |
| **Backend** (FastAPI server)   | `application/backend/` | [application/README.md](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/README.md) | API server built on top of the library |
| **Frontend** (React UI)        | `application/ui/`      | [application/README.md](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/README.md) | Web interface for interacting with the backend |

The library is standalone, while the application (backend and frontend) provides a GUI on top of it. Each project has its own virtual environment, dependencies, and setup instructions.

## Development setup

The native setup runs the backend and UI directly from source. Docker is the recommended path for using Studio; see [Installation](../getting-started/installation.md).

### System libraries

On Debian or Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y \
  ffmpeg \
  libgl1 \
  libglib2.0-0 \
  libusb-1.0-0 \
  libusb-1.0-0-dev \
  libclang-dev \
  pkg-config \
  build-essential \
  g++ \
  git
```

If you use another Linux distribution, install equivalent packages.

### Backend (FastAPI)

Install the [uv package manager](https://docs.astral.sh/uv/getting-started/installation/), then run from `application/backend`:

```bash
cd application/backend
cp .env.example .env
# or `--extra cpu` or `--extra cuda`
uv run --extra xpu physicalai-studio serve
```

The backend serves the UI and API at `http://localhost:7860`. `./run.sh` forwards to `physicalai-studio serve` with no argument. The [backend README](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/backend/README.md) owns backend-specific setup and commands.

### Frontend (React UI)

Use [Node.js 26.3.0 or later](https://nodejs.org/en/download) and npm 12.2.3 or later. If you use nvm, run `nvm install` from `application/ui` to install and use the version pinned in `.nvmrc`. If your Node.js installation comes with an older npm, install the npm version used by CI before installing dependencies:

```bash
cd application/ui
npm i -g npm@12.2.3 # only needed if your npm is older
npm install
npm run start
```

The development UI runs at `http://localhost:3000`. The [UI README](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/ui/README.md) owns frontend-specific commands and tooling.

## Testing local Runtime and plugin changes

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

## Code quality hooks

The repository uses [prek](https://prek.j178.dev/) (Rust-based pre-commit) for code quality hooks.

### Install prek

```bash
# Using cargo
cargo install prek

# Or using the install script
curl -fsSL https://prek.j178.dev/install.sh | sh
```

### Install Git hooks

```bash
prek install
```

### Run hooks manually

```bash
# All files
prek run --all-files

# Library only
prek run --all-files library/

# Backend only
prek run --all-files application/backend/

# Staged files (default)
prek run
```

## Tests

- Run Python tests with `uv run pytest` from the relevant project directory.
- Use Rstest for frontend unit tests (`npm run test:unit`) and Playwright for component tests (`npm run test:component`).
- Mock external services and hardware unless a test is explicitly marked as integration or download-dependent.

See [Testing and standards](testing-and-standards.md) for the end-to-end simulation suite and its local run commands.

## Coding standards

Follow the repository-wide [coding standards](https://github.com/open-edge-platform/physical-ai-studio/blob/main/docs/development/coding-standards.md). For `library/` code, also follow the [library security rules](https://github.com/open-edge-platform/physical-ai-studio/blob/main/library/docs/development/security.md).

[Testing and standards](testing-and-standards.md) summarizes the rules that apply most often to Studio changes.

## Commit messages

Use [conventional commits](https://www.conventionalcommits.org/):

- `feat:` - new features
- `fix:` - bug fixes
- `docs:` - documentation changes
- `refactor:` - code refactoring
- `test:` - adding tests
- `chore:` - maintenance tasks

Write clear, concise messages. Reference issue numbers when applicable.

## Pull requests

- Follow conventional commit format for the PR title.
- Fill out the PR template completely.
- Provide usage examples for new features.
- Note any breaking changes.
- Include a sign-off line in each commit message, certifying the Developer Certificate of Origin. With `user.name` and `user.email` configured, `git commit -s` adds it automatically.

## License

Physical AI Studio is licensed under the terms in [LICENSE](https://github.com/open-edge-platform/physical-ai-studio/blob/main/LICENSE). By contributing to the project, you agree to the license and copyright terms therein and release your contribution under these terms.

## Next

- [Robot plugins](robot-plugins.md) to extend Studio's robot catalog.
- [Testing and standards](testing-and-standards.md) for standards and test suites.
- [Runtime session architecture](../explanation/runtime-session-architecture.md) for how sessions and controls work.
