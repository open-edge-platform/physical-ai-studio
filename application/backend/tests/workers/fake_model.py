"""A model worker whose model is an oracle instead of an export, for the model tests.

Module-level so the spawned child can import it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from workers.model_worker import ModelWorker

CHUNK = 10


class Oracle:
    """Commands ``state + 1 .. state + CHUNK``, so a follower that follows it keeps climbing."""

    def __init__(self, images: list[str]) -> None:
        self.images = images

    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        for name in self.images:
            if observation[name].shape[0] != 1:
                raise ValueError(f"{name} is not one frame")
        state = observation["state"][0]
        return np.stack([state + step for step in range(1, CHUNK + 1)])

    def reset(self) -> None:
        pass


class FakeModelWorker(ModelWorker):
    def open_model(self) -> Oracle:  # type: ignore[override]
        if (self.export_dir / "broken").exists():
            raise RuntimeError("the export does not load")
        return Oracle(list(self.images))


class RTCOracle(Oracle):
    rtc_inputs = ("prev_chunk_left_over", "inference_delay", "max_guidance_weight", "execution_horizon")

    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        if "prev_chunk_left_over" in observation:
            if observation["prev_chunk_left_over"].shape != (1, CHUNK, 2):
                raise ValueError("RTC previous chunk has the wrong shape")
            if observation["inference_delay"].dtype != np.int64:
                raise ValueError("RTC delay has the wrong dtype")
        return super().predict_action_chunk(observation)


class FakeRTCModelWorker(FakeModelWorker):
    def open_model(self) -> RTCOracle:
        return RTCOracle(list(self.images))
