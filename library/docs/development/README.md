---
sidebar_position: 7
sidebar_label: Development
---

# Library Development

Contributor guidance for `library/` (`physicalai-train`).

- [Security Rules](security.md) — required rules for writing, editing, or reviewing code under `library/`.
- [Add a Model Plugin](add-a-model-plugin.md) — build native framework engine model plugins.
- [Physical AI Studio](physical-ai-studio.md) — how `library/` integrates into Studio and how to contribute.
- [Adding Plugins](adding-plugins.md) — placeholder for upcoming plugin guidance.

## Pyrefly Baseline

The library uses a Pyrefly baseline file (`pyrefly-baseline.json`) to track known
existing type-check errors while still failing on newly introduced issues.

Common commands from the `library/` directory:

```bash
# Run Pyrefly with the configured baseline
uv run pyrefly check -c pyproject.toml

# Regenerate/update the baseline after intentional typing changes
uv run pyrefly check -c pyproject.toml --baseline="pyrefly-baseline.json" --update-baseline
```

When updating the baseline, include a short note in your PR explaining why the
baseline changed and which error categories were added or removed.
