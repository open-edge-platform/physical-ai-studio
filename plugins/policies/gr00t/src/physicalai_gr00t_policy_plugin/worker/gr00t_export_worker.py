# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export a GR00T checkpoint with the Robotics AI Suite OpenVINO patches.

This worker runs inside the patched ``openvino`` environment via
``physicalai.isolate.Worker`` and calls the Suite's single-IR exporter
(``scripts/deployment/export_ov_n1d7_single_ov.py``) directly. It returns the
exporter's own OpenVINO-versus-PyTorch verification metrics over ``PAI1`` so
the Runtime package carries that evidence.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import gr00t_lerobot_v3 as lerobot_v3
from gr00t_worker_common import guard_remote_code


def export(
    ctx: Any,  # ruff: ignore[any-type]
    *,
    model_path: str,
    embodiment_tag: str,
    output_dir: str,
    dataset_path: str | None = None,
    precision: str = "fp16",
    llm_lang_tokens: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Export one GR00T checkpoint to OpenVINO single IR.

    Returns:
        Export metadata and OpenVINO-versus-PyTorch verification metrics.

    Raises:
        RuntimeError: If ``ctx.project`` is unset.
    """
    guard_remote_code()
    lerobot_v3.install()  # The exporter reads dataset samples to capture and verify the model.
    if ctx.project is None:
        msg = "PHYSICALAI_WORKER_PROJECT must name the Isaac-GR00T checkout of this environment."
        raise RuntimeError(msg)
    deployment = Path(ctx.project) / "scripts" / "deployment"
    if str(deployment) not in sys.path:
        sys.path.insert(0, str(deployment))
    import export_ov_n1d7_single_ov as exporter
    from gr00t.data.embodiment_tags import EmbodimentTag

    captured: dict[str, Any] = {}
    native_verify = exporter.verify_openvino_single_ov

    def verify(*args: Any, **kwargs: Any) -> Any:  # ruff: ignore[any-type]
        metrics = native_verify(*args, **kwargs)
        captured["verification"] = metrics
        return metrics

    with patch.object(exporter, "verify_openvino_single_ov", verify):
        config = exporter.ExportConfig(
            model_path=model_path,
            dataset_path=dataset_path,
            embodiment_tag=EmbodimentTag.resolve(embodiment_tag),
            output_dir=output_dir,
            precision=precision,
            device=device,
            llm_lang_tokens=llm_lang_tokens,
        )
        exporter.main(config)
    return {
        "output_name": config.output_name,
        "precision": config.precision,
        "llm_lang_tokens": config.llm_lang_tokens,
        "verification": _numbers(captured.get("verification")),
    }


def _numbers(metrics: Any) -> dict[str, float] | None:  # ruff: ignore[any-type]
    if not isinstance(metrics, dict):
        return None
    return {
        str(key): float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }
