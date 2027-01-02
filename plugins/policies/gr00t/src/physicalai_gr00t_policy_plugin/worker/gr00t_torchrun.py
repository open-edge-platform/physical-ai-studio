# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fine-tune on several GPUs: `launch` supervises torchrun, which runs ``gr00t_train_rank.py`` once per GPU.

The train worker stays the one process the host talks to. It shares a directory with
the ranks: rank 0 appends its progress there, and a stop file ends training on every
rank. torchrun and the ranks run in sessions of their own, so Ctrl+C reaches only the
worker. Linux kills each of them when its parent dies (`die_with_parent`), so no rank
outlives the worker and keeps its GPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import runpy
import signal
import subprocess  # nosemgrep  # ruff: ignore[suspicious-subprocess-import]  # Fixed argv, no shell.
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

RELAY_ENV = "PHYSICALAI_GR00T_RELAY"
PROGRESS_NAME = "progress.jsonl"
STOP_NAME = "stop"
RANK_ENTRY = Path(__file__).with_name("gr00t_train_rank.py")

_PR_SET_PDEATHSIG = 1
_prctl = ctypes.CDLL(None).prctl
_POLL_SECONDS = 0.5
_LOG_TAIL_LINES = 40


def launch(ctx: Any, argv: Sequence[str], config: Any) -> dict[str, str]:
    """Fine-tune on ``config.num_gpus`` GPUs, relaying progress and cancellation.

    Args:
        ctx: The worker context.
        argv: Native ``launch_finetune.py`` arguments, which every rank gets.
        config: The upstream ``FinetuneConfig`` that *argv* parses to.

    Returns:
        The output directory, which is also the final checkpoint.

    Raises:
        RuntimeError: If training failed.
    """
    _check(config)
    output_dir = Path(config.output_dir, config.experiment_name or "").resolve()
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=time.strftime("torchrun-%Y%m%d-%H%M%S-"), dir=output_dir / "logs"))
    relay = _Relay(run_dir)
    agent = subprocess.Popen(  # nosec B603  # ruff: ignore[subprocess-without-shell-equals-true]  # Fixed argv.
        [
            sys.executable,
            __file__,
            "--standalone",
            f"--nproc-per-node={config.num_gpus}",
            f"--log-dir={run_dir}",
            "--redirects=3",
            "--tee=3",
            "--local-ranks-filter=0",  # Only rank 0's output is also shown on the console.
            str(RANK_ENTRY),
            *argv,
        ],
        env={**os.environ, RELAY_ENV: str(run_dir)},
        start_new_session=True,
    )
    try:
        relay.follow(agent, ctx)
    except KeyboardInterrupt:
        ctx.cancelled.set()
        print("Stopping after the current step. Press Ctrl+C again to stop now.", file=sys.stderr)
        with contextlib.suppress(KeyboardInterrupt):
            relay.follow(agent, ctx)
    finally:
        agent.kill()  # Takes the ranks along; does nothing once torchrun has exited.
        agent.wait()
    ctx.raise_if_cancelled(relay.step)
    if agent.returncode:
        raise RuntimeError(_failure(run_dir, agent.returncode))
    return {"output_dir": str(output_dir), "checkpoint": str(output_dir)}


def _check(config: Any) -> None:
    """Refuse a run that upstream would fail only after loading the model on every GPU.

    Raises:
        ValueError: If GPUs are missing, or the batch does not split evenly across them.
    """
    import torch

    visible = torch.cuda.device_count()
    if visible < config.num_gpus:
        msg = f"num_gpus={config.num_gpus}, but only {visible} GPU(s) are visible."
        raise ValueError(msg)
    if config.global_batch_size % config.num_gpus:
        msg = f"global_batch_size={config.global_batch_size} does not split evenly across {config.num_gpus} GPUs."
        raise ValueError(msg)


class _Relay:
    """The worker's end of the directory it shares with the ranks."""

    def __init__(self, directory: Path) -> None:
        self.step: int | None = None
        self._stop = directory / STOP_NAME
        self._progress = directory / PROGRESS_NAME
        self._progress.touch()
        self._offset = 0

    def follow(self, agent: subprocess.Popen[bytes], ctx: Any) -> None:
        """Pass progress to the host and its cancellation to the ranks until *agent* exits."""
        while agent.returncode is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                agent.wait(_POLL_SECONDS)
            for event in self._new_events():
                self.step = event["step"]
                ctx.progress(**event)
            if ctx.cancelled.is_set():
                self._stop.touch()

    def _new_events(self) -> list[dict[str, Any]]:
        with self._progress.open("rb") as stream:
            stream.seek(self._offset)
            chunk = stream.read()
        complete = chunk[: chunk.rfind(b"\n") + 1]  # Leave a half-written line for the next read.
        self._offset += len(complete)
        return [json.loads(line) for line in complete.splitlines()]


def _failure(run_dir: Path, status: int) -> str:
    """Describe a failed run with the end of the log of the rank that failed first.

    Returns:
        The error message.
    """
    message = f"GR00T training failed: torchrun exited with status {status}. Logs of every rank: {run_dir}"
    errors = sorted(run_dir.glob("*/attempt_*/*/error.json"), key=lambda path: path.stat().st_mtime_ns)
    if not errors:
        return message
    log = errors[0].with_name("stderr.log")
    tail = log.read_text(encoding="utf-8", errors="replace").splitlines()[-_LOG_TAIL_LINES:]
    return "\n".join([message, f"Last lines of {log}:", *tail])


def die_with_parent() -> None:
    """Have Linux kill this process as soon as its parent dies, however that happens."""
    _prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)
    if os.getppid() == 1:  # The parent died before the call.
        sys.exit(1)


if __name__ == "__main__":  # `launch` runs this file as torchrun.
    die_with_parent()
    runpy.run_module("torch.distributed.run", run_name="__main__")
