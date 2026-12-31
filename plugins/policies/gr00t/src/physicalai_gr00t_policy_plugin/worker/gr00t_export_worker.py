# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export a GR00T checkpoint with the Robotics AI Suite OpenVINO patches.

Runs inside the patched ``openvino`` environment and calls the Suite's
single-IR exporter (``scripts/deployment/export_ov_n1d7_single_ov.py``). The
exporter's own OpenVINO-versus-PyTorch verification metrics are returned so
the Runtime package carries that evidence.
"""

from __future__ import annotations

from typing import Any

import gr00t_patches as patches


def export(
    ctx: Any,
    *,
    model_path: str,
    embodiment_tag: str,
    output_dir: str,
    dataset_path: str | None = None,
    precision: str = "fp16",
    nncf_python: str | None = None,
    llm_lang_tokens: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Export one GR00T checkpoint to OpenVINO single IR.

    With *nncf_python*, the interpreter of an environment with NNCF, the IR gets INT8 weights.

    Returns:
        Export metadata and OpenVINO-versus-PyTorch verification metrics.
    """
    with patches.suite_exporter(ctx, nncf_python=nncf_python) as suite:
        from gr00t.data.embodiment_tags import EmbodimentTag

        config = suite.exporter.ExportConfig(
            model_path=model_path,
            dataset_path=dataset_path,
            embodiment_tag=EmbodimentTag.resolve(embodiment_tag),
            output_dir=output_dir,
            precision=precision,
            device=device,
            llm_lang_tokens=llm_lang_tokens,
        )
        suite.exporter.main(config)
    return {
        "output_name": config.output_name,
        "precision": "int8" if nncf_python else config.precision,
        "llm_lang_tokens": config.llm_lang_tokens,
        "verification": suite.verification,
    }
