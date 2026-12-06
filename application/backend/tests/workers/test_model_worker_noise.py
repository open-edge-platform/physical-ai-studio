# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import numpy as np

from workers.model_worker import NOISE, Inference, InferRequest, _noise_shape


class _Recorder:
    def __init__(self) -> None:
        self.observation: dict = {}

    def predict_action_chunk(self, observation: dict) -> np.ndarray:
        self.observation = observation
        return np.zeros((1, 2), dtype=np.float32)

    def reset(self) -> None: ...


def _infer(noise_scale: float, noise_shape: tuple[int, ...] | None = (4, 3)) -> dict:
    model = _Recorder()
    Inference(model, SimpleNamespace(), {}, noise_shape).infer(InferRequest(state=[0.0], noise_scale=noise_scale))
    return model.observation


def test_noise_scale_zero_sends_zero_noise() -> None:
    noise = _infer(0.0)[NOISE]
    assert noise.shape == (1, 4, 3)
    assert not noise.any()


def test_default_scale_leaves_the_noise_to_the_export() -> None:
    assert NOISE not in _infer(1.0)
    assert NOISE not in _infer(0.0, noise_shape=None)


def test_noise_shape_comes_from_the_manifest(tmp_path) -> None:
    steps = [{"type": "normalize"}, {"type": "noise", "shape": [50, 32]}]
    (tmp_path / "manifest.json").write_text(json.dumps({"model": {"preprocessors": steps}}))
    assert _noise_shape(tmp_path) == (50, 32)
    assert _noise_shape(tmp_path / "missing") is None
