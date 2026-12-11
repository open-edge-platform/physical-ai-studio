# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: INP001

"""Lightweight CLI help text for studio subcommands."""

from __future__ import annotations

_TRAIN_HELP = """usage: {prog} --config CONFIG [options]

{description}

options:
  -h, --help              Show this help message and exit.
  --config CONFIG         YAML/JSON config file.

Common config sections:
  model                   Policy subclass configuration.
  data                    DataModule subclass configuration.
  trainer                 Trainer configuration.
  {method:<23} Trainer.{method} method arguments.

Use --print_config with a complete command to inspect the full jsonargparse
schema for the selected model, data module, trainer, and method arguments.
"""

_BENCHMARK_HELP = """usage: {prog} --config CONFIG [options]

{description}

options:
  -h, --help              Show this help message and exit.
  --config CONFIG         YAML/JSON config file.
  --benchmark CLASS       Benchmark class path.
  --policy POLICY         Policy class path (e.g. physicalai.policies.ACT or
                          physicalai.inference.InferenceModel).
  --ckpt_path PATH        Checkpoint file or export directory.
  --device DEVICE         Inference device (e.g. cpu, cuda, xpu, CPU, or GPU).
  --backend BACKEND       InferenceModel backend (e.g. auto, openvino, lerobot).
  --model_kwargs DICT     Adapter kwargs for InferenceModel
                          (or --model_kwargs.KEY=VALUE).
  --output_dir DIR        Directory where benchmark results are written.

examples:
  Lightning policy checkpoint:
    {prog} --benchmark physicalai.benchmark.gyms.PushTBenchmark \\
      --policy physicalai.policies.ACT --ckpt_path model.ckpt

  Exported InferenceModel:
    {prog} --benchmark physicalai.benchmark.gyms.PushTBenchmark \\
      --policy physicalai.inference.InferenceModel \\
      --ckpt_path exports/pusht_diff_ov --device CPU --backend openvino

Use --print_config with a complete command to inspect the full jsonargparse
schema for the selected benchmark.
"""

_EXPORT_HELP = """usage: {prog} [--config CONFIG] (--policy POLICY | --engine ENGINE)
       --ckpt_path PATH --backend BACKEND --output_dir DIR [options]

{description}

options:
  -h, --help              Show this help message and exit.
  --config CONFIG         YAML/JSON config file.
  --policy POLICY         Lightning policy class path (e.g. physicalai.policies.ACT).
  --engine ENGINE         Engine framework identifier (e.g. lerobot).
  --ckpt_path PATH        Checkpoint (.ckpt), engine run dir, or Hub repo ID.
  --backend BACKEND       Export backend (e.g. onnx, openvino, executorch,
                          torch, native, or executorch_openvino).
  --output_dir DIR        Directory where export artifacts are written.
  --export_options DICT   Optional export options mapping
                          (or --export_options.KEY=VALUE).
  --interpreter PATH      Existing framework interpreter (--engine mode only).

examples:
  Lightning policy export:
    {prog} --policy physicalai.policies.ACT --ckpt_path model.ckpt \\
      --backend openvino --output_dir exports/act

  Engine/plugin export:
    {prog} --engine lerobot --ckpt_path runs/pusht_diff \\
      --backend openvino --output_dir exports/pusht_ov \\
      --export_options.quantize=fp16
"""


def print_trainer_help(prog: str, *, description: str, method: str) -> None:
    """Print lightweight help for a Trainer-backed command."""
    print(_TRAIN_HELP.format(prog=prog, description=description, method=method))  # noqa: T201


def print_benchmark_help(prog: str, *, description: str) -> None:
    """Print lightweight help for ``benchmark``."""
    print(_BENCHMARK_HELP.format(prog=prog, description=description))  # noqa: T201


def print_export_help(prog: str, *, description: str) -> None:
    """Print lightweight help for ``export``."""
    print(_EXPORT_HELP.format(prog=prog, description=description))  # noqa: T201
