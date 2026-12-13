"""A model worker whose model is an oracle instead of an export, for the model tests.

Module-level so the spawned child can import it.

Flag files in ``export_dir`` steer the oracle: ``broken`` fails load, ``plain_graph`` / ``partial_graph`` /
``torch_graph`` vary the adapter's reported graph inputs, ``fail`` raises on inference, and ``record`` appends
each inference's inputs and chunk to ``received.jsonl``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from physicalai.inference.preprocessors.observation_history import StackObservationHistory

from workers.model_worker import (
    EXECUTION_HORIZON,
    INFERENCE_DELAY,
    MAX_GUIDANCE_WEIGHT,
    PREV_CHUNK_LEFT_OVER,
    RTC_INPUTS,
    ModelWorker,
)

if TYPE_CHECKING:
    from pathlib import Path

CHUNK = 10
NO_FRAME = "Camera 'cam 0' has no frame yet"


class Oracle:
    """Commands ``state + 1 .. state + CHUNK``, so a follower that follows it keeps climbing."""

    def __init__(
        self,
        images: list[str],
        *,
        rtc: bool = False,
        export_dir: Path | None = None,
        steps: int | None = None,
    ) -> None:
        self.images = images
        self.steps = steps
        self.rtc = rtc
        self.export_dir = export_dir
        self.calls = 0

    def _flag(self, name: str) -> bool:
        return self.export_dir is not None and (self.export_dir / name).exists()

    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        self.calls += 1
        if self.steps is not None:
            if not all(isinstance(observation[name], tuple) for name in ["state", *self.images]):
                raise ValueError("History was not deferred")
            observation = StackObservationHistory()(observation)
        for name in self.images:
            if observation[name].shape[0] != 1:
                raise ValueError(f"{name} is not one frame")
            if self.steps is not None and observation[name].shape[1] != self.steps:
                raise ValueError("Wrong history length")
        if self.rtc and not all(key in observation for key in RTC_INPUTS):
            raise KeyError(f"Expected inputs {RTC_INPUTS}, got {sorted(observation)}")
        if self._flag("fail"):
            raise ValueError(NO_FRAME)
        state = observation["state"][0]
        if self.steps is not None:
            if state.shape != (self.steps, 2):
                raise ValueError("Wrong state history shape")
            state = state[-1]
        chunk = np.stack([state + step for step in range(1, CHUNK + 1)]).astype(np.float32)
        if self._flag("record"):
            assert self.export_dir is not None
            rtc = None
            if all(key in observation for key in RTC_INPUTS):
                rtc = {
                    "prev_chunk_left_over": np.asarray(observation[PREV_CHUNK_LEFT_OVER])[0].tolist(),
                    "inference_delay": int(observation[INFERENCE_DELAY]),
                    "max_guidance_weight": float(observation[MAX_GUIDANCE_WEIGHT]),
                    "execution_horizon": int(observation[EXECUTION_HORIZON]),
                }
            row = {"n": self.calls, "state": state.tolist(), "rtc": rtc, "chunk": chunk.tolist()}
            with (self.export_dir / "received.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")
        return chunk

    def reset(self) -> None:
        pass


class FakeModelWorker(ModelWorker):
    def open_model(self) -> Oracle:  # type: ignore[override]
        if (self.export_dir / "broken").exists():
            raise RuntimeError("the export does not load")
        steps = self.observation_history.n_obs_steps if self.observation_history else None
        images = list(self.images)
        if (self.export_dir / "torch_graph").exists():
            return Oracle(images, export_dir=self.export_dir, steps=steps)
        if (self.export_dir / "plain_graph").exists():
            graph_rtc: tuple[str, ...] = ()
            rtc = False
        elif (self.export_dir / "partial_graph").exists():
            graph_rtc = RTC_INPUTS[:2]
            rtc = False
        else:
            rtc = self.rtc_chunk is not None
            graph_rtc = RTC_INPUTS if rtc else ()
        oracle = Oracle(images, rtc=rtc, export_dir=self.export_dir, steps=steps)
        oracle.adapter = SimpleNamespace(input_names=["state", *images, *graph_rtc])  # type: ignore[attr-defined]
        return oracle
