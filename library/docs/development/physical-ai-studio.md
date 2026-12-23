---
sidebar_position: 3
sidebar_label: Physical AI Studio
---

# Physical AI Studio

Physical AI Studio is a monorepo where `library/` (`physicalai-train`) is the standalone VLA framework and the application provides a GUI on top of it.

## Monorepo layout

| Component                     | Location               | Description                                    |
| ----------------------------- | ---------------------- | ---------------------------------------------- |
| **Library** (VLA framework)   | `library/`             | Core vision-language-action policy framework   |
| **Backend** (FastAPI server)  | `application/backend/` | API server built on top of the library         |
| **Frontend** (React UI)       | `application/ui/`      | Web interface for interacting with the backend |

The library is standalone, while the application (backend and frontend) provides a GUI on top of it.

## How `library/` integrates with Studio

Studio's backend and its editable `physicalai-train` dependency share one Python environment. `physicalai-train` contributes its training and benchmark CLI subcommands via entry points under `physicalai.cli.subcommands`. Studio owns UI labels and forms separately through its policy catalog, so adding or changing a framework capability in `library/` does not automatically update Studio's presentation layer.

## Code quality checks

The repository uses [prek](https://prek.j178.dev/) for code quality hooks. To check staged or branch changes in the library:

```bash
prek run library/
# Or committed branch changes:
prek run --from-ref origin/main --to-ref HEAD library/
```

## Tests

Run Python tests from the relevant project directory with `uv run pytest`. For `library/`, run:

```bash
cd library
uv run pytest
```

## Testing local Runtime overrides

Studio's backend and its editable `physicalai-train` dependency share one environment, so you do not need to override Runtime sources in `library/pyproject.toml`. Use `uv run --with-editable` to test your local checkout in Studio without changing either project's `pyproject.toml` or reverting dependency settings before a PR.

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
- Overrides apply only to that invocation and are not saved to dependency manifests or lockfiles. `--frozen` prevents updating `uv.lock`.
- Include the same override flags when running backend tests. When running commands separately from `library/`, pass the Runtime override there as well.

Run Studio without the `--with-editable` flags to use its declared dependencies again. Before merging, verify that the published Runtime and plugin versions satisfy the project's dependency requirements.

See uv's [per-invocation dependency documentation](https://docs.astral.sh/uv/concepts/projects/run/#requesting-additional-dependencies) for details.

## Contributing

- [Studio contributor guide](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/development/contributing.md)
- [Studio model policies reference](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/reference/policies.md)
- [Studio robot plugins](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/development/robot-plugins.md) and [camera plugins](https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs/development/camera-plugins.md)
- [Repository `CONTRIBUTING.md`](https://github.com/open-edge-platform/physical-ai-studio/blob/main/CONTRIBUTING.md)
- [Library security rules](security.md)
