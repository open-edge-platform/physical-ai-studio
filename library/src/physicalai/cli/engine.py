# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001

"""Register ``physicalai engine`` worker-environment management commands."""

from __future__ import annotations

from jsonargparse import ArgumentParser, Namespace
from physicalai.cli._spec import SubcommandSpec  # noqa: PLC2701

from physicalai.engine import Engine, list_prepared, prepare, prune
from physicalai.engine._environment import environment_identity  # noqa: PLC2701

HELP = "Prepare, inspect, and prune isolated framework worker environments."
_SIZE_BASE = 1024


def build_parser() -> ArgumentParser:
    """Build the worker environment management parser.

    Returns:
        Parser for ``physicalai engine``.
    """
    parser = ArgumentParser(prog="physicalai engine", description=HELP)
    parser.add_argument("action", choices=("prepare", "list", "prune"))
    parser.add_argument("framework", nargs="?", help="Engine identifier required by 'prepare'.")
    parser.add_argument("--enablement", help="Prepare an enablement's environment instead of the engine's own.")
    parser.add_argument(
        "--policy",
        help="Prepare the environment that trains this policy type (falls back to the engine's own).",
    )
    parser.add_argument(
        "--accelerator",
        choices=("auto", "cpu", "cuda", "cu128", "cu132", "xpu"),
        default="auto",
        help="Worker environment accelerator for 'prepare'.",
    )
    parser.add_argument("--offline", action="store_true", help="Prepare without network access.")
    return parser


def run(parser: ArgumentParser, cfg: Namespace) -> int:
    """Execute environment management and print the result for CLI users.

    Returns:
        Zero after a successful command.

    Raises:
        ValueError: If ``prepare`` has no engine name, ``--policy`` names a policy the engine does not
            provide, or the selected engine has no worker environment.
    """
    del parser
    if cfg.action == "prepare":
        if cfg.framework is None:
            msg = "physicalai engine prepare requires an engine name."
            raise ValueError(msg)
        engine_class = Engine.get(cfg.framework)
        enablement = getattr(cfg, "enablement", None)
        policy = getattr(cfg, "policy", None)
        if enablement is not None and policy is not None:
            msg = "Choose either --enablement or --policy, not both."
            raise ValueError(msg)
        if enablement is not None:
            env = engine_class.environment(enablement)
        else:
            if policy is not None and policy not in (known := engine_class.policies()):
                msg = f"{engine_class.framework} has no policy {policy!r}; choose one of: {', '.join(sorted(known))}."
                raise ValueError(msg)
            env = engine_class.environment_for_policy(policy)
        prepared = prepare(env, cfg.accelerator, offline=cfg.offline)
        print(f"Prepared {engine_class.framework} {env.name or 'default'} worker environment: {prepared.python}")  # noqa: T201
        return 0

    if cfg.action == "list":
        environments = list_prepared()
        if not environments:
            print("No prepared worker environments.")  # noqa: T201
        for environment in environments:
            owner, name, accelerator = environment_identity(environment)
            print(  # noqa: T201
                f"{owner}\t{name}\t{accelerator}\t"
                f"{environment.key[:12]}\t{_format_size(environment.size_bytes())}\t{environment.path}",
            )
        return 0

    removed = prune()
    for path in removed:
        print(f"Removed stale worker environment: {path}")  # noqa: T201
    if not removed:
        print("No stale worker environments.")  # noqa: T201
    return 0


def print_help(prog: str) -> None:
    """Print concise command help without preparing any engine environment."""
    print(  # noqa: T201
        f"usage: {prog} <prepare|list|prune> [framework] [--enablement NAME | --policy TYPE] [--accelerator NAME]"
        " [--offline]\n\n"
        f"{HELP}\n\n"
        "Examples:\n"
        "  physicalai engine prepare lerobot --accelerator xpu\n"
        "  physicalai engine prepare lerobot --policy smolvla --accelerator cuda",
    )


def register() -> SubcommandSpec:
    """Return the Runtime CLI subcommand registration.

    Returns:
        The ``engine`` subcommand spec.
    """
    return SubcommandSpec(name="engine", parser=build_parser(), dispatch=run, help=HELP)


def _format_size(size_bytes: int) -> str:
    """Format an environment size using a compact binary unit.

    Returns:
        The value with a binary unit suffix.
    """
    value = float(size_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < _SIZE_BASE or unit == "TiB":
            return f"{value:.1f} {unit}"
        value /= _SIZE_BASE
    return f"{value:.1f} TiB"
