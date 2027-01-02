# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune as one rank of a multi-GPU run; ``gr00t_torchrun.launch`` starts one per GPU."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import gr00t_torchrun as torchrun
from gr00t_train_worker import finetune

if TYPE_CHECKING:
    from collections.abc import Mapping


class SharedStop:
    """``ctx.cancelled`` for the ranks: set on all of them as soon as one sees the stop file.

    A rank that stopped alone would leave the others waiting for it forever.
    """

    def __init__(self, path: Path) -> None:
        """Watch *path*."""
        self.path = path

    def is_set(self) -> bool:
        """Return whether to stop; every rank must ask after the same step."""
        import torch

        flag = torch.tensor(int(self.path.exists()), device="cuda" if torch.cuda.is_available() else "cpu")
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
        return bool(flag)


class RankContext:
    """The worker context of one rank, connected to the train worker through their shared directory."""

    def __init__(self) -> None:
        """Read the rank, the project, and the shared directory from the environment."""
        relay = Path(os.environ[torchrun.RELAY_ENV])
        self.project = os.environ["PHYSICALAI_WORKER_PROJECT"]
        self.cancelled = SharedStop(relay / torchrun.STOP_NAME)
        self._progress = relay / torchrun.PROGRESS_NAME if os.environ["RANK"] == "0" else None

    def progress(self, step: int, total: int | None = None, metrics: Mapping[str, Any] | None = None) -> None:
        """Report a completed step; only rank 0 does."""
        if self._progress is not None:
            with self._progress.open("a", encoding="utf-8") as stream:
                event = {"step": step, "total": total, "metrics": metrics}
                stream.write(json.dumps(event, default=str) + "\n")


def main() -> None:
    """Fine-tune with the native arguments in ``sys.argv``."""
    torchrun.die_with_parent()
    os.register_at_fork(after_in_child=torchrun.die_with_parent)  # The data loaders, which also hold the GPU.
    finetune(RankContext(), sys.argv[1:])


if __name__ == "__main__":
    from torch.distributed.elastic.multiprocessing.errors import record

    record(main)()  # Leaves an error.json beside the logs of a rank that fails.
