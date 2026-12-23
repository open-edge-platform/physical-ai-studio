# CLI Design Documentation

Documentation for the PhysicalAI command-line interface implementation.

## Overview

The CLI module provides a powerful, flexible interface for training
policies using jsonargparse parsers registered into the shared `physicalai` host.

Command-line interface built on jsonargparse and the shared `physicalai` host.

## Documentation Structure

1. **[Subcommand Integration](lightning_cli.md)** - Details on the studio
   subcommands, entry points, and configuration flow

## Components

- Runtime-owned `physicalai` console script
- Studio subcommand entry points in `physicalai.cli.subcommands`
- YAML/JSON config files with CLI overrides
- Export commands backed by the policy `export()` contract
- Type validation from type hints
- Dynamic class loading via `class_path`

## Key Features

- **Multiple Configuration Patterns**: YAML/JSON files, CLI arguments, type validation
- **Dynamic Class Instantiation**: `class_path` pattern for flexible component loading
- **Lightning Ecosystem**: Full integration with trainer, callbacks, loggers, and plugins
- **Type Safety**: Automatic validation from type hints
- **Easy to Use**: Simple commands with powerful override capabilities

## Quick Links

- [Configuration Examples](https://github.com/open-edge-platform/physical-ai-studio/tree/main/library/configs) - Example YAML configurations
- [Configuration (Runtime)](https://github.com/openvinotoolkit/physicalai/blob/main/docs/explanation/configuration.md) — `physicalai.config`

## Example Usage

```bash
# Train with config file
physicalai fit --config configs/train.yaml

# Override parameters
physicalai fit --config configs/train.yaml --trainer.max_epochs 200

# Generate config template
physicalai fit --print_config
```

## Architecture Diagram

```mermaid
graph LR
    A[User] --> B[CLI Args]
    A --> C[YAML Config]
    B --> D[jsonargparse]
    C --> D
    D --> E[Studio subcommand parser]
    E --> F[Trainer]
    E --> G[Policy]
    E --> H[DataModule]
```

The studio CLI acts as a thin orchestration layer. The runtime package owns the
top-level `physicalai` binary, and studio contributes `fit`, `validate`, `test`,
`predict`, `benchmark`, and `export` via entry points.
