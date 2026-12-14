# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run upstream GR00T fine-tuning inside the pinned native environment.

Runs Isaac-GR00T's own ``launch_finetune.py`` with its native flags, in both
hosted mode (progress and cancellation through ``ctx``) and direct CLI mode
(inherited streams; ``--help`` exits). ``gr00t_patches.finetune`` lists what
Physical AI adapts around the run, and records ``physicalai_run.json`` beside
the checkpoint so a later export knows the dataset and embodiment.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import gr00t_patches as patches

if TYPE_CHECKING:
    from collections.abc import Sequence

BACKBONE_ENV = "PHYSICALAI_GR00T_BACKBONE_SOURCE"


def train(ctx: Any, argv: Sequence[str]) -> dict[str, str]:
    """Fine-tune with native GR00T arguments.

    Returns:
        The output directory, which is also the final checkpoint.
    """
    patches.use_one_gpu()
    ctx.raise_if_cancelled()
    script = patches.project_dir(ctx) / "gr00t" / "experiment" / "launch_finetune.py"
    with patches.finetune(ctx, backbone=os.environ.get(BACKBONE_ENV) or None) as run:
        patches.run_script(script, argv)
    run.raise_if_cancelled(ctx)
    return {"output_dir": str(run.output_dir), "checkpoint": str(run.output_dir)}
