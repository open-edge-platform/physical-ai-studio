# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001

"""Register the ``physicalai export`` subcommand."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonargparse import ActionConfigFile, ArgumentParser, Namespace
from physicalai.cli._spec import SubcommandSpec  # noqa: PLC2701

from physicalai.cli._help import print_export_help  # noqa: PLC2701
from physicalai.cli._logging import configure_console_logging  # noqa: PLC2701
from physicalai.cli._policy import load_policy  # noqa: PLC2701
from physicalai.engine import Engine

logger = logging.getLogger(__name__)

HELP = "Export a trained policy for deployment."


def build_parser() -> ArgumentParser:
    """Build the ``export`` parser.

    Returns:
        Parser for ``physicalai export``.
    """
    parser = ArgumentParser(prog="physicalai export", description=HELP)
    parser.add_argument("--config", action=ActionConfigFile, help="YAML/JSON config file.")
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        help="Lightning policy class path (e.g., physicalai.policies.ACT). Mutually exclusive with --engine.",
    )
    parser.add_argument(
        "--engine",
        type=str,
        default=None,
        help="Policy engine identifier (e.g., lerobot). Mutually exclusive with --policy.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to Lightning checkpoint (.ckpt), engine checkpoint/run directory, or Hub repo ID.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        required=True,
        help="Export backend (for example onnx, openvino, executorch, torch, native, or executorch_openvino).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where export artifacts are written.",
    )
    parser.add_argument(
        "--export_options",
        type=dict[str, Any] | None,
        default=None,
        help=(
            "Optional backend or engine export options mapping "
            "(supports YAML/JSON dict or dotted flags like --export_options.quantize=fp16)."
        ),
    )
    parser.add_argument(
        "--interpreter",
        type=Path | None,
        default=None,
        help="Use an existing framework Python interpreter (--engine mode only).",
    )
    return parser


def _normalize_export_options(raw_options: object) -> dict[str, Any]:
    if raw_options is None:
        return {}
    if isinstance(raw_options, Namespace):
        return raw_options.as_dict()
    if isinstance(raw_options, Mapping):
        return dict(raw_options)
    msg = f"--export_options must be a mapping, got {type(raw_options).__name__}."
    raise TypeError(msg)


def run(parser: ArgumentParser, cfg: Namespace) -> int:
    """Dispatch ``export`` via either a Lightning policy or a registered engine.

    Args:
        parser: Parser used for the export subcommand.
        cfg: Parsed configuration namespace.

    Returns:
        Process exit code.

    Raises:
        TypeError: If the loaded policy does not implement ``export()`` or options are malformed.
        ValueError: If neither or both of ``--policy`` and ``--engine`` are provided, or if
            ``--interpreter`` is passed with ``--policy``.
    """
    del parser
    configure_console_logging()

    policy_path = getattr(cfg, "policy", None) or None
    engine_name = getattr(cfg, "engine", None) or None
    if bool(policy_path) == bool(engine_name):
        msg = "Specify exactly one of --policy or --engine."
        raise ValueError(msg)

    export_options = _normalize_export_options(getattr(cfg, "export_options", None))
    interpreter = getattr(cfg, "interpreter", None)

    if engine_name is not None:
        engine_class = Engine.get(engine_name)
        if interpreter is not None:
            export_options["interpreter"] = interpreter
        logger.info("Engine: %s (%s)", engine_name, engine_class.__name__)
        logger.info("Backend: %s", cfg.backend)
        exported_path = engine_class.export(
            cfg.ckpt_path,
            cfg.output_dir,
            backend=cfg.backend,
            **export_options,
        )
        logger.info("Export saved to %s", exported_path)
        return 0

    if interpreter is not None:
        msg = "--interpreter is only supported with --engine."
        raise ValueError(msg)

    if policy_path is None:
        msg = "Specify exactly one of --policy or --engine."
        raise ValueError(msg)

    policy, device = load_policy(policy_path, cfg.ckpt_path)
    if not hasattr(policy, "export"):
        msg = f"Policy '{policy_path}' does not support export()."
        raise TypeError(msg)

    logger.info("Policy: %s", type(policy).__name__)
    logger.info("Device: %s", device)
    if export_options:
        policy.export(cfg.output_dir, backend=cfg.backend, **export_options)
    else:
        policy.export(cfg.output_dir, backend=cfg.backend)
    logger.info("Export saved to %s", cfg.output_dir)
    return 0


def print_help(prog: str) -> None:
    """Print lightweight help without building the full parser."""
    print_export_help(prog, description=HELP)


def register() -> SubcommandSpec:
    """Return the ``export`` subcommand spec.

    Returns:
        Registered spec for the shared CLI host.
    """
    return SubcommandSpec(name="export", parser=build_parser(), dispatch=run, help=HELP)
