from __future__ import annotations

from unittest.mock import Mock, patch

import numpy as np
import pytest
from physicalai.inference.adapters.pytorch import TorchAdapter
from physicalai.introspection import VisionMaps, probe_for
from torch import nn

from schemas.runtime_session import VisionMapOptions
from workers.model_worker import Inference, InferRequest


def _fake_torch_model(policy: nn.Module | None = None) -> Mock:
    adapter = TorchAdapter()
    adapter._policy = policy if policy is not None else nn.Linear(1, 1)  # type: ignore[assignment]
    model = Mock()
    model.adapter = adapter
    model.predict_action_chunk.return_value = np.zeros((2, 1))
    return model


def test_capture_is_not_installed_until_requested_and_does_not_rehook_on_layer_or_head_changes() -> None:
    model = _fake_torch_model()
    inference = Inference(model, Mock(), {}, policy_name="pi05", backend="torch")
    maps = VisionMaps(probe=probe_for("pi05"))
    remove = Mock()
    maps.cleanup.callback(remove)
    off = InferRequest(state=[0.0])
    attn_a = InferRequest(state=[0.0], vision_maps=VisionMapOptions(source="attention", layers=[10, 12], head="auto"))
    attn_b = InferRequest(state=[0.0], vision_maps=VisionMapOptions(source="attention", layers=[14, 16], head=2))

    with patch("physicalai.introspection.attach", return_value=maps) as mock_attach:
        assert inference.infer(off).actions == [[0.0], [0.0]]
        mock_attach.assert_not_called()
        inference.infer(attn_a)
        # Tweaking layers/head must NOT tear down and re-attach hooks.
        inference.infer(attn_b)
        mock_attach.assert_called_once_with(model.adapter.policy, attention=True, policy_name="pi05")
        inference.infer(off)
        remove.assert_called_once_with()


def test_non_torch_model_reports_no_introspection_capabilities() -> None:
    model = Mock()
    model.adapter = Mock()  # not a TorchAdapter (e.g. OpenVINO, ONNX, ExecuTorch)
    inference = Inference(model, Mock(), {"images.top": "top"}, policy_name="act", backend="openvino")
    caps = inference.capabilities()
    assert caps.sources == []
    assert caps.num_layers == 0


def test_failed_prediction_clears_partial_vision_captures() -> None:
    maps = VisionMaps(probe=probe_for("smolvla"))
    reset_calls = 0

    def _reset() -> None:
        nonlocal reset_calls
        reset_calls += 1

    maps.data.on_drain.append(_reset)

    def _failing_predict(_obs: dict) -> np.ndarray:
        maps.outputs.append(np.ones((1, 16, 4), dtype=np.float32))
        maps.attention[0] = np.ones((1, 2, 16), dtype=np.float32)
        raise RuntimeError("forward failed")

    model = _fake_torch_model()
    model.predict_action_chunk.side_effect = _failing_predict
    inference = Inference(model, Mock(), {}, policy_name="smolvla", backend="torch")
    req = InferRequest(state=[0.0], vision_maps=VisionMapOptions(source="attention"))
    with (
        patch("physicalai.introspection.attach", return_value=maps),
        pytest.raises(RuntimeError, match="forward failed"),
    ):
        inference.infer(req)
    assert not maps.outputs
    assert not maps.attention
    assert reset_calls == 1
