from __future__ import annotations

import asyncio
import os
from multiprocessing import shared_memory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import pytest
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.inference.preprocessors.observation_history import ObservationWindow, StackObservationHistory

from runtime_session.bus import Bus
from runtime_session.model import ModelInputs, ProcessModel
from runtime_session.store import FeatureSpec, ImageSpec, Store
from schemas.model import Model
from workers.model_worker import (
    RTC_INPUTS,
    ActionChunk,
    Inference,
    InferRequest,
    RtcInputs,
    check_graph,
    graph_inputs,
    history_image_layout,
)

if TYPE_CHECKING:
    from pathlib import Path


class _Recorder:
    """Keeps what the worker hands the model."""

    def __init__(self) -> None:
        self.observation: dict[str, Any] = {}

    def predict_action_chunk(self, observation: dict[str, Any]) -> np.ndarray:
        self.observation = observation
        return np.zeros((4, 2), dtype=np.float32)

    def reset(self) -> None:
        pass


def _inference(rtc_chunk: tuple[int, int] | None) -> tuple[Inference, _Recorder]:
    model = _Recorder()
    return Inference(model, cast("Any", None), {}, rtc_chunk), model


def _request(rtc: RtcInputs | None = None) -> InferRequest:
    return InferRequest(state=[0.1, 0.2], task="pick", rtc=rtc)


def _first_chunk(chunk: tuple[int, int]) -> RtcInputs:
    """What ``RTCExecution`` sends for its first chunk: no tail, guidance weight 1e-8."""
    return RtcInputs(
        prev_chunk_left_over=np.zeros(chunk).tolist(), inference_delay=0, max_guidance_weight=1e-8, execution_horizon=1
    )


def test_an_rtc_export_gets_the_rtc_inputs_it_is_sent() -> None:
    inference, model = _inference((4, 2))
    left_over = [[1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [0.0, 0.0]]
    rtc = RtcInputs(prev_chunk_left_over=left_over, inference_delay=1, max_guidance_weight=5, execution_horizon=2)
    inference.infer(_request(rtc))
    sent = model.observation
    assert sent["prev_chunk_left_over"].shape == (1, 4, 2)
    np.testing.assert_array_equal(sent["prev_chunk_left_over"][0], left_over)
    assert (int(sent["inference_delay"]), float(sent["max_guidance_weight"]), int(sent["execution_horizon"])) == (
        1,
        5.0,
        2,
    )


def test_an_rtc_export_run_without_rtc_inputs_is_refused_not_filled_in() -> None:
    inference, model = _inference((4, 2))
    with pytest.raises(ValueError, match=r"exported with real-time chunking \(RTC\), so it runs only with RTC"):
        inference.infer(_request())
    assert model.observation == {}


def test_a_plain_export_refuses_rtc_inputs() -> None:
    inference, model = _inference(None)
    inference.infer(_request())
    assert not set(RTC_INPUTS) & set(model.observation)
    rtc = RtcInputs(prev_chunk_left_over=[[0.0, 0.0]], inference_delay=0, max_guidance_weight=5, execution_horizon=1)
    with pytest.raises(ValueError, match=r"exported without real-time chunking \(RTC\), so it cannot run with RTC"):
        inference.infer(_request(rtc))


def test_a_left_over_of_another_shape_is_refused() -> None:
    inference, _ = _inference((4, 2))
    rtc = RtcInputs(prev_chunk_left_over=[[0.0, 0.0]], inference_delay=0, max_guidance_weight=5, execution_horizon=1)
    with pytest.raises(ValueError, match=r"takes \(4, 2\)"):
        inference.infer(_request(rtc))


def _tiny_rtc_onnx(path: Path, *, rtc: bool = True) -> Path:
    """A 10 x 2 chunk ONNX graph: state, plus weight * tail when it takes RTC inputs (delay and horizon times 0)."""
    from onnx import TensorProto, helper, save

    inputs = [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, 2])]
    nodes = [helper.make_node("Unsqueeze", ["state", "axis"], ["base"])]
    initializers = [helper.make_tensor("axis", TensorProto.INT64, [1], [1])]
    out = "base"
    if rtc:
        inputs += [
            helper.make_tensor_value_info("prev_chunk_left_over", TensorProto.FLOAT, [1, 10, 2]),
            helper.make_tensor_value_info("inference_delay", TensorProto.INT64, []),
            helper.make_tensor_value_info("max_guidance_weight", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("execution_horizon", TensorProto.INT64, []),
        ]
        nodes += [
            helper.make_node("Mul", ["prev_chunk_left_over", "max_guidance_weight"], ["guided"]),
            helper.make_node("Add", ["inference_delay", "execution_horizon"], ["ticks"]),
            helper.make_node("Cast", ["ticks"], ["ticks_f"], to=TensorProto.FLOAT),
            helper.make_node("Mul", ["ticks_f", "zero"], ["unused"]),
            helper.make_node("Add", ["base", "guided"], ["sum"]),
            helper.make_node("Add", ["sum", "unused"], ["action"]),
        ]
        initializers.append(helper.make_tensor("zero", TensorProto.FLOAT, [], [0.0]))
        out = "action"
    else:
        nodes.append(helper.make_node("Expand", ["base", "chunk"], ["action"]))
        initializers.append(helper.make_tensor("chunk", TensorProto.INT64, [3], [1, 10, 2]))
        out = "action"
    graph = helper.make_graph(
        nodes, "tiny", inputs, [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)], initializers
    )
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)
    return path


@pytest.mark.parametrize("guided", [False, True], ids=["first-chunk", "guided"])
def test_onnx_runtime_takes_the_rtc_inputs_the_worker_sends(tmp_path: Path, guided: bool) -> None:
    from physicalai.inference.adapters.onnx import ONNXAdapter

    adapter = ONNXAdapter()
    adapter.load(_tiny_rtc_onnx(tmp_path / "tiny.onnx"))
    inference, model = _inference((10, 2))
    tail = [[1.0, 1.0]] * 3 + [[0.0, 0.0]] * 7
    rtc = RtcInputs(prev_chunk_left_over=tail, inference_delay=1, max_guidance_weight=2, execution_horizon=3)
    inference.infer(_request(rtc if guided else _first_chunk((10, 2))))
    sent = {name: value for name, value in model.observation.items() if name != "task"}

    action = adapter.predict(sent)["action"]

    assert action.shape == (1, 10, 2)
    np.testing.assert_allclose(action[0, 0], [2.1, 2.2] if guided else [0.1, 0.2], rtol=1e-5)


def _tiny_rtc_openvino(path: Path) -> Path:
    """The same graph as ``_tiny_rtc_onnx``, built with OpenVINO."""
    import openvino as ov
    import openvino.opset13 as ops

    state = ops.parameter([1, 2], np.float32, name="state")
    tail = ops.parameter([1, 10, 2], np.float32, name="prev_chunk_left_over")
    delay = ops.parameter([], np.int64, name="inference_delay")
    weight = ops.parameter([], np.float32, name="max_guidance_weight")
    horizon = ops.parameter([], np.int64, name="execution_horizon")
    for parameter in (state, tail, delay, weight, horizon):
        parameter.output(0).set_names({parameter.get_friendly_name()})
    unused = ops.multiply(ops.convert(ops.add(delay, horizon), np.float32), ops.constant(np.float32(0)))
    base = ops.unsqueeze(state, ops.constant(np.array([1], np.int64)))
    action = ops.add(ops.add(base, ops.multiply(tail, weight)), unused)
    result = ops.result(action)
    result.output(0).set_names({"action"})
    ov.save_model(ov.Model([result], [state, tail, delay, weight, horizon], "tiny"), path)
    return path


@pytest.mark.parametrize("guided", [False, True], ids=["first-chunk", "guided"])
def test_openvino_takes_the_rtc_inputs_the_worker_sends(tmp_path: Path, guided: bool) -> None:
    from physicalai.inference.adapters.openvino import OpenVINOAdapter

    adapter = OpenVINOAdapter()
    adapter.load(_tiny_rtc_openvino(tmp_path / "tiny.xml"))
    inference, model = _inference((10, 2))
    tail = [[1.0, 1.0]] * 3 + [[0.0, 0.0]] * 7
    rtc = RtcInputs(prev_chunk_left_over=tail, inference_delay=1, max_guidance_weight=2, execution_horizon=3)
    inference.infer(_request(rtc if guided else _first_chunk((10, 2))))
    sent = {name: value for name, value in model.observation.items() if name != "task"}

    action = next(iter(adapter.predict(sent).values()))

    np.testing.assert_allclose(np.asarray(action)[0, 0], [2.1, 2.2] if guided else [0.1, 0.2], rtol=1e-5)


def test_the_worker_sends_rank_zero_arrays_of_the_declared_dtypes() -> None:
    model = _Recorder()
    dtypes = {
        "prev_chunk_left_over": "float16",
        "inference_delay": "int32",
        "max_guidance_weight": "float16",
        "execution_horizon": "int32",
    }
    inference = Inference(model, cast("Any", None), {}, (4, 2), dtypes)
    inference.infer(_request(_first_chunk((4, 2))))
    for name, dtype in dtypes.items():
        sent = model.observation[name]
        assert isinstance(sent, np.ndarray)
        assert sent.dtype == np.dtype(dtype)
        assert sent.ndim == (3 if name == "prev_chunk_left_over" else 0)


def test_the_worker_reports_the_graph_s_input_names_where_its_adapter_names_them(tmp_path: Path) -> None:
    from physicalai.inference.adapters.onnx import ONNXAdapter

    plain, rtc = ONNXAdapter(), ONNXAdapter()
    plain.load(_tiny_rtc_onnx(tmp_path / "plain.onnx", rtc=False))
    rtc.load(_tiny_rtc_onnx(tmp_path / "rtc.onnx"))
    # The runtime's mode check compares these with the manifest's RTC inputs.
    assert not set(RTC_INPUTS) & set(graph_inputs(cast("Any", SimpleNamespace(adapter=plain))) or ())
    assert set(RTC_INPUTS) <= set(graph_inputs(cast("Any", SimpleNamespace(adapter=rtc))) or ())
    # Where the adapter names none (torch) or there is no adapter, the manifest decides.
    assert graph_inputs(cast("Any", SimpleNamespace(adapter=SimpleNamespace(input_names=[])))) is None
    assert graph_inputs(cast("Any", SimpleNamespace())) is None


def test_a_graph_that_disagrees_with_its_manifest_is_refused_before_it_serves(tmp_path: Path) -> None:
    from physicalai.inference.adapters.onnx import ONNXAdapter
    from physicalai.runtime import ExecutionModeError

    plain, rtc = ONNXAdapter(), ONNXAdapter()
    plain.load(_tiny_rtc_onnx(tmp_path / "plain.onnx", rtc=False))
    rtc.load(_tiny_rtc_onnx(tmp_path / "rtc.onnx"))
    rtc_manifest = ("state", *RTC_INPUTS)
    check_graph(cast("Any", SimpleNamespace(adapter=rtc)), rtc_manifest)
    check_graph(cast("Any", SimpleNamespace(adapter=plain)), ("state",))
    with pytest.raises(
        ExecutionModeError, match=r"export is broken, so Studio cannot run it: .* takes none of the RTC"
    ):
        check_graph(cast("Any", SimpleNamespace(adapter=plain)), rtc_manifest)
    with pytest.raises(ExecutionModeError, match=r"export is broken, so Studio cannot run it: its manifest lists none"):
        check_graph(cast("Any", SimpleNamespace(adapter=rtc)), ("state",))
    # Where the adapter names no inputs (torch), the manifest decides and nothing is refused.
    check_graph(cast("Any", SimpleNamespace(adapter=SimpleNamespace(input_names=[]))), rtc_manifest)
    check_graph(cast("Any", SimpleNamespace()), rtc_manifest)


@pytest.fixture
def store():
    value = Store.create(FeatureSpec(("joint",), {"cam": ImageSpec(2, 3), "other": ImageSpec(1, 2)}), uuid4().hex)
    try:
        yield value
    finally:
        value.unlink()


@pytest.mark.parametrize(
    "images", [{}, {"images.cam": "cam"}, {"images": "cam"}, {"images.cam": "cam", "images.other": "other"}]
)
@pytest.mark.parametrize("steps", [1, 3])
def test_proxy_transports_fixed_windows_and_worker_owns_copies(store, images, steps):
    history = ObservationHistorySpec(n_obs_steps=steps)
    proxy = ProcessModel.__new__(ProcessModel)
    proxy.inputs = ModelInputs(1, images, observation_history=history)
    proxy._spec = store.spec
    proxy._history_prefix = f"pai-{os.getpid()}-{uuid4().hex[:8]}-"
    inference = Inference(Mock(), store, images, observation_history=history, history_prefix=proxy._history_prefix)
    observation = {"state": ObservationWindow(np.array([[tick]], np.float32) for tick in range(steps)), "task": ["now"]}
    for camera in images.values():
        key = "images" if len(images) == 1 else f"images.{camera}"
        observation[key] = ObservationWindow(
            np.full((1, *store.spec.observations[camera].shape), tick + 10, np.uint8) for tick in range(steps)
        )
    descriptors = []
    owned = []

    def request(_topic, request, _response, **_kwargs):
        descriptors.append(request.history_images)
        assert "base64" not in request.model_dump_json()
        with patch.object(store, "read_observation", side_effect=AssertionError("Temporal request reread Store")):
            owned.append(inference._history_input(request))
        if request.history_images:
            block = shared_memory.SharedMemory(request.history_images, track=False)
            try:
                block.buf[:] = bytes(block.size)
            finally:
                block.close()
        return ActionChunk(actions=[[7]])

    proxy._bus = SimpleNamespace(request_sync=request)
    np.testing.assert_array_equal(proxy.predict_action_chunk(observation), [[7]])
    result = StackObservationHistory()(owned[0])
    assert result["state"].shape == (1, steps, 1)
    assert result["task"] == ["now"]
    for name, camera in images.items():
        assert result[name].shape == (1, steps, *store.spec.observations[camera].shape)
        np.testing.assert_array_equal(result[name][0, :, 0, 0, 0], np.arange(steps) + 10)
        assert not owned[0][name][0].flags.writeable
    if images:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(descriptors[0], track=False)
    else:
        assert descriptors == [None]


@pytest.mark.parametrize("failure", [RuntimeError("worker error"), TimeoutError("timeout")])
def test_creator_unlinks_on_request_failure(store, failure):
    proxy = ProcessModel.__new__(ProcessModel)
    proxy.inputs = ModelInputs(1, {"images.cam": "cam"}, observation_history=ObservationHistorySpec(n_obs_steps=1))
    proxy._spec = store.spec
    proxy._history_prefix = f"pai-{os.getpid()}-{uuid4().hex[:8]}-"
    names = []

    def request(_topic, request, _response, **_kwargs):
        names.append(request.history_images)
        raise failure

    proxy._bus = SimpleNamespace(request_sync=request)
    observation = {"state": (np.zeros((1, 1)),), "images": (np.zeros((1, 2, 3, 3), np.uint8),)}
    with pytest.raises(type(failure)):
        proxy.predict_action_chunk(observation)
    with pytest.raises(FileNotFoundError):
        shared_memory.SharedMemory(names[0], track=False)


def test_creator_unlinks_on_malformed_image_selection(store):
    proxy = ProcessModel.__new__(ProcessModel)
    proxy.inputs = ModelInputs(1, {"images.cam": "cam"}, observation_history=ObservationHistorySpec(n_obs_steps=1))
    proxy._spec = store.spec
    proxy._history_prefix = f"pai-{os.getpid()}-{uuid4().hex[:8]}-"
    proxy._bus = Mock()
    names = []
    create = shared_memory.SharedMemory

    def record(**kwargs):
        block = create(**kwargs)
        names.append(block.name)
        return block

    with (
        patch("runtime_session.model.shared_memory.SharedMemory", side_effect=record),
        pytest.raises(ValueError, match="image selection"),
    ):
        proxy.predict_action_chunk({"state": (np.zeros((1, 1)),)})
    assert len(names) == 1
    with pytest.raises(FileNotFoundError):
        create(names[0], track=False)
    proxy._bus.request_sync.assert_not_called()


def test_worker_rejects_malformed_descriptors_before_inference(store):
    prefix = f"pai-{os.getpid()}-{uuid4().hex[:8]}-"
    images = {"images.cam": "cam"}
    inference = Inference(
        Mock(), store, images, observation_history=ObservationHistorySpec(n_obs_steps=1), history_prefix=prefix
    )
    for name in [None, "another-session", prefix + "../bad!!", prefix + "f" * 9]:
        with pytest.raises(ValueError, match="namespace"):
            inference.infer(InferRequest(state=[[0]], history_images=name))
    _, size = history_image_layout(store.spec, images, 1)
    block = shared_memory.SharedMemory(prefix + "12345678", create=True, size=size + 1)
    try:
        with pytest.raises(ValueError, match="size"):
            inference.infer(InferRequest(state=[[0]], history_images=block.name))
        with pytest.raises(ValueError, match="state shape"):
            inference.infer(InferRequest(state=[0], history_images=block.name))
    finally:
        block.close()
        block.unlink()
    inference.model.predict_action_chunk.assert_not_called()


def test_no_history_reads_latest_store_frame_without_temporal_axes(store):
    store.write_observation("cam", np.full((2, 3, 3), 42, np.uint8), timestamp=1)
    model = Mock()
    model.predict_action_chunk.return_value = np.zeros((1, 1))
    inference = Inference(model, store, {"images.cam": "cam"})
    inference.infer(InferRequest(state=[5], task="pick"))
    observation = model.predict_action_chunk.call_args.args[0]
    assert observation["state"].shape == (1, 1)
    assert observation["images.cam"].shape == (1, 2, 3, 3)
    assert observation["task"] == ["pick"]
    np.testing.assert_array_equal(observation["images.cam"], 42)


def test_a_history_request_carries_the_rtc_inputs_to_the_model(store):
    history = ObservationHistorySpec(n_obs_steps=2)
    prefix = f"pai-{os.getpid()}-{uuid4().hex[:8]}-"
    model = _Recorder()
    inference = Inference(model, store, {}, rtc_chunk=(4, 1), observation_history=history, history_prefix=prefix)
    proxy = ProcessModel.__new__(ProcessModel)
    proxy.inputs = ModelInputs(1, {}, rtc_chunk=(4, 1), observation_history=history)
    proxy._spec = store.spec
    proxy._history_prefix = prefix
    proxy._bus = SimpleNamespace(request_sync=lambda _topic, request, _response, **_kwargs: inference.infer(request))
    left_over = np.array([[[1.0], [2.0], [0.0], [0.0]]], np.float32)
    observation = {
        "state": ObservationWindow(np.array([[tick]], np.float32) for tick in range(2)),
        "prev_chunk_left_over": left_over,
        "inference_delay": np.array(1),
        "max_guidance_weight": np.array(5.0),
        "execution_horizon": np.array(2),
    }
    proxy({**observation})
    sent = model.observation
    assert isinstance(sent["state"], tuple)
    assert len(sent["state"]) == 2
    np.testing.assert_array_equal(sent["prev_chunk_left_over"], left_over)
    assert (int(sent["inference_delay"]), float(sent["max_guidance_weight"]), int(sent["execution_horizon"])) == (
        1,
        5.0,
        2,
    )


@pytest.mark.integration
async def test_real_temporal_export_worker_and_runtime_parity(store, tmp_path):
    import torch
    from physicalai.export.backends import ExportBackend, OpenVINOExportParameters
    from physicalai.export.mixin_policy import ExportablePolicyMixin
    from physicalai.inference import InferenceModel
    from physicalai.inference.data import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
    from physicalai.inference.manifest import ComponentSpec, Manifest
    from physicalai.runtime import ChunkedActionQueue, PolicySource, SyncExecution
    from physicalai.runtime._callback_bus import _CallbackBus

    history = ObservationHistorySpec(n_obs_steps=3, stride=2)

    class TemporalModel(torch.nn.Module):
        def forward(self, batch):
            state = batch["state"]
            return (state[:, 0] + 2 * state[:, 1] + 3 * state[:, 2]).unsqueeze(1)

    class TemporalPolicy(ExportablePolicyMixin):
        def __init__(self):
            self.model = TemporalModel().eval()
            self._preprocessor = torch.nn.Identity()
            self.device = torch.device("cpu")

        @property
        def inputs_schema(self):
            return [InferenceFeature(InferenceFeatureType.STATE, (1,), "state", InferenceFeatureDtype.FLOAT32)]

        @property
        def extra_export_args(self):
            return {
                "openvino": OpenVINOExportParameters(
                    inputs=["state"],
                    observation_history=history,
                    preprocessors_specs=[ComponentSpec(type="stack_observation_history")],
                )
            }

        @staticmethod
        def get_supported_export_backends():
            return [ExportBackend.OPENVINO]

    policy = TemporalPolicy()
    export_dir = tmp_path / "exports" / "openvino"
    policy.export(export_dir, backend="openvino", input_sample={"state": torch.zeros(1, 3, 1)})
    manifest = Manifest.load(export_dir)
    assert manifest.model.observation_history == history
    assert [spec.type for spec in manifest.model.preprocessors] == ["stack_observation_history"]
    assert (export_dir / "temporalpolicy.xml").is_file()
    assert (export_dir / "temporalpolicy.bin").is_file()
    model = Model(id=uuid4(), name="Temporal", path=str(tmp_path), policy="temporal", properties={}, project_id=uuid4())
    session_id = uuid4().hex

    with Bus.host(session_id), InferenceModel(export_dir, backend="openvino", device="CPU") as runtime_model:
        async with ProcessModel(model, session_id, store, backend="openvino", device="CPU") as proxy:
            assert proxy.inputs.observation_history == history
            assert proxy._worker.pid != os.getpid()
            assert proxy._worker.is_alive()
            source = PolicySource(
                proxy,
                execution=SyncExecution(request_threshold=0.0),
                action_queue=ChunkedActionQueue(),
            )
            source.connect(bus=_CallbackBus([]), session_id=session_id)
            try:
                for values in ([1, 2, 3, 4, 5], [9, 10]):
                    for tick, value in enumerate(values):
                        observation = SimpleNamespace(state=np.array([value], np.float32), images=None)
                        selected = source.to_model_input(observation, {})
                        # An independent oracle catches lost history, wrong order/stride, and stale reset padding.
                        states = np.array(
                            [values[max(0, tick - 4)], values[max(0, tick - 2)], value], np.float32
                        ).reshape(1, 3, 1)
                        expected = policy.model({"state": torch.from_numpy(states)}).detach().numpy()[0]
                        direct = runtime_model.predict_action_chunk(selected)
                        transported = await asyncio.to_thread(proxy.predict_action_chunk, selected)
                        assert direct.shape == transported.shape == (1, 1)
                        np.testing.assert_allclose(direct, expected, rtol=1e-6, atol=1e-6)
                        np.testing.assert_allclose(transported, expected, rtol=1e-6, atol=1e-6)
                        action = await asyncio.to_thread(source.update, observation, {}, tick)
                        assert action.shape == (1,)
                        np.testing.assert_allclose(action, expected[0], rtol=1e-6, atol=1e-6)
                    await asyncio.to_thread(source.reset)
            finally:
                source.disconnect()
        assert not proxy._worker.is_alive()
        assert proxy._worker.failure is None
