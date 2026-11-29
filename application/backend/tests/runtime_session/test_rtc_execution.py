# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import numpy as np
import pytest

from runtime_session.controls.model import ModelControl
from runtime_session.model import ProcessModel
from runtime_session.store import ACTION, STATE, Store
from schemas.runtime_session import ExecutionConfig, ModelControlConfig
from tests.runtime_session.fixtures import make_environment
from tests.runtime_session.test_model import SPEC, _FarModel, _model, _until
from tests.workers.fake_model import FakeRTCModelWorker, RTCOracle
from workers.model_worker import ActionChunk, Inference, InferRequest


def _rtc_model(tmp_path):
    model = _model(tmp_path)
    path = Path(model.path) / "exports/torch/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["model"]["input_features"].append(
        {
            "init_args": {
                "ftype": "COMMON",
                "shape": [10, 2],
                "name": "prev_chunk_left_over",
                "dtype": "float32",
            }
        }
    )
    manifest["model"]["output_features"] = [{"init_args": {"name": "action", "shape": [10, 2]}}]
    manifest["studio"] = {"variant": {"id": "original", "rtc_enabled": True}}
    path.write_text(json.dumps(manifest))
    return model


@pytest.mark.parametrize("mode", ["sync", "async", "rtc"])
async def test_rtc_capable_model_runs_in_each_mode(new_session, fake_cameras, tmp_path, mode):
    with patch("runtime_session.model.ModelWorker", FakeRTCModelWorker):
        session = await new_session()
        await session.load_environment(make_environment())
        await session.load_model(_rtc_model(tmp_path), "torch", "cpu")
        assert session.state().model.rtc_enabled
        assert session.state().model.chunk_size == 10
        assert session._model.value.rtc_inputs == RTCOracle.rtc_inputs
        start = session.store.read(STATE).value.copy()
        await session.set_control(
            ModelControlConfig(
                hz=50,
                grace_s=0,
                execution=ExecutionConfig(mode=mode, execution_horizon=2),
            )
        )
        await _until(lambda: session.store.read(STATE).value[0] > start[0] + 3)
        await session.set_control(None)
        assert session.state().control is None


def test_plain_export_cannot_use_rtc_execution():
    store = Store.create(SPEC, uuid4().hex)
    try:
        with pytest.raises(ValueError, match="RTC-capable"):
            ModelControl(store, _FarModel(), ModelControlConfig(execution=ExecutionConfig(mode="rtc")))
    finally:
        store.unlink()


def test_rtc_horizon_is_validated_before_start(tmp_path):
    store = Store.create(SPEC, uuid4().hex)
    try:
        proxy = ProcessModel(_rtc_model(tmp_path), uuid4().hex, store, backend="torch", device="cpu")
        with pytest.raises(ValueError, match="half"):
            ModelControl(store, proxy, ModelControlConfig(execution=ExecutionConfig(mode="rtc", execution_horizon=6)))
    finally:
        store.unlink()


def test_model_worker_preserves_rtc_inputs_and_dtypes():
    predictor = MagicMock()
    predictor.predict_action_chunk.return_value = np.zeros((4, 2))
    inference = Inference(predictor, MagicMock(), {})
    inference.infer(
        InferRequest(
            state=[0.0, 1.0],
            prev_chunk_left_over=np.zeros((1, 4, 2)).tolist(),
            inference_delay=1,
            execution_horizon=2,
            max_guidance_weight=5,
        )
    )
    inputs = predictor.predict_action_chunk.call_args.args[0]
    assert inputs["prev_chunk_left_over"].shape == (1, 4, 2)
    assert inputs["prev_chunk_left_over"].dtype == np.float32
    assert inputs["inference_delay"].shape == ()
    assert inputs["inference_delay"].dtype == np.int64
    assert inputs["max_guidance_weight"].dtype == np.float32


def test_proxy_measures_rpc_and_forwards_rtc_inputs(tmp_path):
    store = Store.create(SPEC, uuid4().hex)
    try:
        proxy = ProcessModel(_rtc_model(tmp_path), uuid4().hex, store, backend="torch", device="cpu")
        proxy._bus = MagicMock()
        proxy._bus.request_sync.return_value = ActionChunk(actions=[[0, 1]])
        proxy.latency_tracker = MagicMock()
        output = proxy(
            {
                "state": np.zeros((1, 2)),
                "prev_chunk_left_over": np.zeros((1, 10, 2)),
                "inference_delay": np.int64(1),
                "execution_horizon": np.int64(2),
                "max_guidance_weight": np.float32(5),
            }
        )
        request = proxy._bus.request_sync.call_args.args[1]
        assert request.execution_horizon == 2
        assert request.inference_delay == 1
        assert np.asarray(request.prev_chunk_left_over).shape == (1, 10, 2)
        proxy.latency_tracker.on_predict_start.assert_called_once()
        proxy.latency_tracker.on_predict_end.assert_called_once_with(output)
        proxy.reset()
        proxy.latency_tracker.on_reset.assert_called_once()
    finally:
        store.unlink()


def test_stop_during_prediction_does_not_publish_a_late_target():
    store = Store.create(SPEC, uuid4().hex)
    try:
        store.write(STATE, [0.0, 0.0], timestamp=time.monotonic())
        control = ModelControl(store, _FarModel(), ModelControlConfig())
        control.source = MagicMock()

        def finishing_prediction(*args):
            control.request_stop()
            return np.zeros(2)

        control.source.update.side_effect = finishing_prediction
        control.on_start()
        control.on_tick()
        assert store.read(ACTION) is None
        control.on_stop()
    finally:
        store.unlink()
