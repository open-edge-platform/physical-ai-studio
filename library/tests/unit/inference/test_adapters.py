# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for inference adapters contributed by ``physicalai-train``.

Covers the ``torch`` and ``executorch`` adapters that this distribution
registers via the ``physicalai.inference.adapters`` entry-point group.

Tests for the core ``onnx`` and ``openvino`` adapters live in
``physicalai/tests/unit/inference/test_adapters.py``.
"""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from physicalai.data.observation import PREV_CHUNK_LEFT_OVER, Observation
from physicalai.export.backends import TorchExportParameters
from physicalai.export.mixin_policy import ExportBackend
from physicalai.inference.adapters import get_adapter
from physicalai.inference.adapters.executorch import ExecuTorchAdapter
from physicalai.inference.adapters.pytorch import TorchAdapter
from physicalai.policies.mixins.rtc import RTCPolicyMixin


class TestGetAdapter:
    """Test adapter factory function for adapters contributed here."""

    @pytest.mark.parametrize("backend_type", [ExportBackend, str])
    def test_get_torch_adapter(self, backend_type: type) -> None:
        """Test get_adapter returns TorchAdapter for both enum and string inputs."""
        backend = backend_type("torch") if backend_type == ExportBackend else "torch"
        adapter = get_adapter(backend)
        assert isinstance(adapter, TorchAdapter)


class TestTorchAdapter:
    """Test Torch inference adapter."""

    @staticmethod
    def _write_policy_manifest(tmp_path: Path, input_feature_names: list[str] | None = None) -> Path:
        model_path = tmp_path / "model.pt"
        manifest_path = tmp_path / "manifest.json"
        model_path.touch()
        manifest = {
            "format": "policy_package",
            "version": "1.0",
            "policy": {
                "name": "act",
                "source": {"class_path": "physicalai.policies.act.ACT"},
            },
            "model": {
                "input_features": [
                    {
                        "class_path": "physicalai.inference.data.features.InferenceFeature",
                        "init_args": {"name": name},
                    }
                    for name in input_feature_names or []
                ],
            },
        }
        with manifest_path.open("w") as f:
            json.dump(manifest, f)
        return model_path

    def test_lifecycle(self, tmp_path: Path) -> None:
        """Test complete adapter lifecycle: init, load, predict with numpy inputs."""
        model_path = self._write_policy_manifest(tmp_path)

        mock_model = MagicMock()
        # Policy forward returns a tensor (action output)
        mock_model.return_value = torch.tensor([[1.0, 2.0]])
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model.extra_export_args = {"torch": TorchExportParameters()}

        with patch("physicalai.policies.act.ACT.load_from_checkpoint", return_value=mock_model):
            adapter = TorchAdapter(device="cpu")
            assert adapter.device == "cpu"
            assert "cpu" in repr(adapter)

            adapter.load(model_path)
            # Torch adapter intentionally keeps input_names empty and parses
            # structured payloads in predict() via Observation.from_dict(...).
            assert adapter.input_names == []
            assert adapter.output_names == ["action"]

            # Predict with dict[str, np.ndarray] — same contract as all adapters
            outputs = adapter.predict({
                "state": np.array([[0.5, 0.3]], dtype=np.float32),
                "images": np.random.rand(1, 3, 96, 96).astype(np.float32),
            })
            assert "action" in outputs
            assert isinstance(outputs["action"], np.ndarray)
            np.testing.assert_array_almost_equal(outputs["action"], [[1.0, 2.0]])

    def test_predict_with_nested_images(self, tmp_path: Path) -> None:
        """Test predict with multi-camera images (dict of numpy arrays)."""
        model_path = self._write_policy_manifest(tmp_path)

        mock_model = MagicMock()
        mock_model.return_value = torch.tensor([[0.1, 0.2]])
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model.model.sample_input = {"state": torch.zeros(1, 2), "images": torch.zeros(1, 3, 96, 96)}
        mock_model.extra_export_args = {"torch": TorchExportParameters()}

        with patch("physicalai.policies.act.ACT.load_from_checkpoint", return_value=mock_model):
            adapter = TorchAdapter(device="cpu")
            adapter.load(model_path)

            # Multi-camera images as a nested dict
            outputs = adapter.predict({
                "state": np.array([[1.0, 2.0]], dtype=np.float32),
                "images": {
                    "top": np.random.rand(1, 3, 96, 96).astype(np.float32),
                    "front": np.random.rand(1, 3, 96, 96).astype(np.float32),
                },
            })
            assert "action" in outputs
            assert isinstance(outputs["action"], np.ndarray)

    def test_load_with_missing_sample_input_keeps_empty_input_names(self, tmp_path: Path) -> None:
        """Test missing sample_input still keeps empty input_names for torch adapter."""
        model_path = self._write_policy_manifest(tmp_path)

        mock_model = MagicMock()
        mock_model.return_value = torch.tensor([[0.1, 0.2]])
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        if hasattr(mock_model.model, "sample_input"):
            del mock_model.model.sample_input
        mock_model.extra_export_args = {"torch": TorchExportParameters()}

        with patch("physicalai.policies.act.ACT.load_from_checkpoint", return_value=mock_model):
            adapter = TorchAdapter(device="cpu")
            adapter.load(model_path)

            assert adapter.input_names == []
            assert adapter.output_names == ["action"]

    def test_observation_from_numpy_inputs(self) -> None:
        """Test that numpy dict inputs are correctly converted to an Observation with torch tensors."""
        inputs = {
            "state": np.array([[1.0, 2.0]], dtype=np.float32),
            "images": {
                "top": np.array([[[[0.5]]]], dtype=np.float32),
            },
        }
        obs = Observation.from_dict(inputs).to_torch("cpu")

        assert isinstance(obs.state, torch.Tensor)
        assert isinstance(obs.images["top"], torch.Tensor)
        torch.testing.assert_close(obs.state, torch.tensor([[1.0, 2.0]]))

    def test_error_cases(self, tmp_path: Path) -> None:
        """Test error handling for file not found and predict without load."""
        adapter = TorchAdapter()

        with pytest.raises(FileNotFoundError, match="Model file not found"):
            adapter.load(Path("/nonexistent/model.pt"))

        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.predict({"input": np.array([1.0])})

    def test_load_failure(self, tmp_path: Path) -> None:
        """Test error handling when torch.load fails."""
        model_path = self._write_policy_manifest(tmp_path)

        with patch("physicalai.policies.act.ACT.load_from_checkpoint", side_effect=RuntimeError("Load error")):
            adapter = TorchAdapter()
            with pytest.raises(RuntimeError, match="Failed to load"):
                adapter.load(model_path)

    def test_load_rejects_non_policy_class(self, tmp_path: Path) -> None:
        """Test adapter rejects metadata without checkpoint-loading interface."""
        model_path = self._write_policy_manifest(tmp_path)
        manifest_path = tmp_path / "manifest.json"
        with manifest_path.open() as f:
            manifest = json.load(f)
        manifest["policy"]["source"]["class_path"] = "builtins.dict"
        with manifest_path.open("w") as f:
            json.dump(manifest, f)

        adapter = TorchAdapter()
        with pytest.raises(RuntimeError, match="does not define callable load_from_checkpoint"):
            adapter.load(model_path)

    def test_load_accepts_class_with_checkpoint_loader(self, tmp_path: Path) -> None:
        """Test interface validation accepts classes with load_from_checkpoint."""
        model_path = self._write_policy_manifest(tmp_path)

        mock_model = MagicMock()
        mock_model.return_value = torch.tensor([[1.0, 2.0]])
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model.extra_export_args = {"torch": TorchExportParameters()}

        with patch("physicalai.policies.act.ACT.load_from_checkpoint", return_value=mock_model):
            adapter = TorchAdapter()
            adapter.load(model_path)
            assert adapter.output_names == ["action"]

    def test_device_selection(self) -> None:
        """Test device selection for Torch adapter."""
        adapter_cpu = TorchAdapter(device="cpu")
        assert adapter_cpu.device == "cpu"

        adapter_cuda = TorchAdapter(device="cuda")
        assert adapter_cuda.device == "cuda"

    def test_input_output_names_before_load(self) -> None:
        """Test input/output names return empty lists before model is loaded."""
        adapter = TorchAdapter()
        adapter._policy = MagicMock()

        assert adapter.input_names == []
        assert adapter.output_names == []

    def test_compile_model_passed_to_load_from_checkpoint(self, tmp_path: Path) -> None:
        """Test compile_model flag is forwarded to load_from_checkpoint()."""
        model_path = self._write_policy_manifest(tmp_path)

        mock_model = MagicMock()
        mock_model.eval.return_value = mock_model
        mock_model.to.return_value = mock_model
        mock_model.extra_export_args = {"torch": TorchExportParameters()}

        with patch("physicalai.policies.act.ACT.load_from_checkpoint", return_value=mock_model) as mock_load:
            adapter = TorchAdapter(device="cpu", compile_model=True)
            assert adapter.compile_model is True

            adapter.load(model_path)
            assert mock_load.call_args.kwargs["compile_model"] is True


class TestExecuTorchAdapter:
    """Test ExecuTorch inference adapter."""

    def test_import_without_torch(self) -> None:
        """The adapter imports without Torch or ExecuTorch export helpers."""
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; sys.modules['torch'] = None; sys.modules['executorch.exir'] = None; "
                    "from physicalai.inference.adapters.executorch import ExecuTorchAdapter"
                ),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    @staticmethod
    def _build_executorch_mocks() -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
        """Build the mock objects for executorch.runtime.

        Returns:
            Tuple of (mock_et_runtime, mock_runtime_instance, mock_program, mock_method).
        """
        mock_method = MagicMock()
        mock_program = MagicMock()
        mock_program.load_method.return_value = mock_method

        mock_runtime_instance = MagicMock()
        mock_runtime_instance.load_program.return_value = mock_program

        mock_runtime_class = MagicMock()
        mock_runtime_class.get.return_value = mock_runtime_instance

        mock_et_runtime = MagicMock()
        mock_et_runtime.Runtime = mock_runtime_class

        return mock_et_runtime, mock_runtime_instance, mock_program, mock_method

    def test_load_happy_path(self, tmp_path: Path) -> None:
        """Test successful load with manifest."""
        model_path = tmp_path / "model.pte"
        model_path.touch()

        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text('{"input_names": ["state", "action"], "output_names": ["prediction"]}')

        mock_et_runtime, _, _, _ = self._build_executorch_mocks()

        with patch.dict("sys.modules", {"executorch": MagicMock(), "executorch.runtime": mock_et_runtime}):
            adapter = ExecuTorchAdapter()
            adapter.load(model_path)

            assert adapter.input_names == ["state", "action"]
            assert adapter.output_names == ["prediction"]

    def test_load_prefers_embedded_names(self, tmp_path: Path) -> None:
        """Names stored in the program override older manifest metadata."""
        model_path = tmp_path / "model.pte"
        model_path.touch()
        (tmp_path / "manifest.json").write_text('{"input_names": ["old"], "output_names": ["old_out"]}')

        mock_et_runtime, _, mock_program, mock_method = self._build_executorch_mocks()
        names_by_method = {"input_names": ["state", "images"], "output_names": ["action"]}
        mock_program.method_names = {"forward", *names_by_method}
        mock_program.load_method.side_effect = lambda name: (
            mock_method if name == "forward" else MagicMock(execute=MagicMock(return_value=names_by_method[name]))
        )

        with patch.dict("sys.modules", {"executorch": MagicMock(), "executorch.runtime": mock_et_runtime}):
            adapter = ExecuTorchAdapter()
            adapter.load(model_path)

        assert adapter.input_names == ["state", "images"]
        assert adapter.output_names == ["action"]

    def test_load_rejects_invalid_embedded_names(self, tmp_path: Path) -> None:
        """Invalid embedded names fail loading instead of using the manifest."""
        model_path = tmp_path / "model.pte"
        model_path.touch()
        (tmp_path / "manifest.json").write_text('{"input_names": ["state"]}')

        mock_et_runtime, _, mock_program, mock_method = self._build_executorch_mocks()
        mock_program.method_names = {"forward", "input_names"}
        mock_program.load_method.side_effect = lambda name: (
            mock_method if name == "forward" else MagicMock(execute=MagicMock(return_value=[1]))
        )

        with (
            patch.dict("sys.modules", {"executorch": MagicMock(), "executorch.runtime": mock_et_runtime}),
            pytest.raises(ValueError, match="input_names"),
        ):
            ExecuTorchAdapter().load(model_path)

    def test_load_file_not_found(self) -> None:
        """Test FileNotFoundError for missing file."""
        adapter = ExecuTorchAdapter()
        with pytest.raises(FileNotFoundError, match="Model file not found"):
            adapter.load(Path("/nonexistent/model.pte"))

    def test_load_import_error(self, tmp_path: Path) -> None:
        """Test ImportError when executorch not installed."""
        model_path = tmp_path / "model.pte"
        model_path.touch()

        with patch.dict("sys.modules", {"executorch": None, "executorch.runtime": None}):
            adapter = ExecuTorchAdapter()
            with pytest.raises(ImportError, match="executorch"):
                adapter.load(model_path)

    def test_predict_happy_path(self, tmp_path: Path) -> None:
        """Test successful prediction."""
        model_path = tmp_path / "model.pte"
        model_path.touch()

        manifest_path = tmp_path / "manifest.json"
        manifest_path.write_text('{"input_names": ["state"], "output_names": ["action"]}')

        mock_et_runtime, _, _, mock_method = self._build_executorch_mocks()
        mock_method.execute.return_value = [np.array([[1.0, 2.0]], dtype=np.float32)]

        with patch.dict("sys.modules", {"executorch": MagicMock(), "executorch.runtime": mock_et_runtime}):
            adapter = ExecuTorchAdapter()
            adapter.load(model_path)

            outputs = adapter.predict({"state": np.array([[0.5]])})
            assert "action" in outputs
            assert isinstance(outputs["action"], np.ndarray)
            np.testing.assert_array_almost_equal(outputs["action"], [[1.0, 2.0]])

    def test_predict_not_loaded(self) -> None:
        """Test RuntimeError when predict called before load."""
        adapter = ExecuTorchAdapter()
        with pytest.raises(RuntimeError, match="not loaded"):
            adapter.predict({"state": np.array([[0.5]])})

    def test_predict_dict_to_tuple_ordering(self) -> None:
        """Test input order matches input_names, not dict insertion order."""
        adapter = ExecuTorchAdapter()
        mock_method = MagicMock()
        mock_method.execute.return_value = [np.array([[0.0]], dtype=np.float32)]

        adapter._method = mock_method
        adapter._input_names = ["b_input", "a_input"]
        adapter._output_names = ["out"]

        adapter.predict({"a_input": np.array([[1.0]]), "b_input": np.array([[2.0]])})

        # Verify execute was called with ordered inputs matching input_names order
        call_args = mock_method.execute.call_args[0][0]
        # First tensor should be b_input (2.0), second should be a_input (1.0)
        assert all(isinstance(value, np.ndarray) for value in call_args)
        np.testing.assert_array_almost_equal(call_args[0], [[2.0]])
        np.testing.assert_array_almost_equal(call_args[1], [[1.0]])

    def test_predict_casts_inputs(self) -> None:
        """NumPy inputs are cast to the model's expected dtypes."""
        adapter = ExecuTorchAdapter()
        adapter._method = MagicMock()
        adapter._method.execute.return_value = [np.array([0.0], dtype=np.float32)]
        adapter._input_names = ["state", "ids"]
        adapter._input_dtypes = [np.dtype("float32"), np.dtype("int64")]

        adapter.predict({
            "state": np.arange(6, dtype=np.float64).reshape(2, 3),
            "ids": np.array([1, 2], dtype=np.int32),
        })

        state, ids = adapter._method.execute.call_args[0][0]
        assert state.dtype == np.float32
        np.testing.assert_array_equal(state, np.arange(6, dtype=np.float32).reshape(2, 3))
        assert ids.dtype == np.int64
        np.testing.assert_array_equal(ids, [1, 2])

    @pytest.mark.parametrize("stride", [1, 2, -1])
    def test_predict_normalizes_input_layout(self, stride: int) -> None:
        """Unsupported slices become contiguous without copying already contiguous inputs."""
        state = np.arange(12, dtype=np.float32)[::stride]
        adapter = ExecuTorchAdapter()
        adapter._method = MagicMock()
        adapter._method.execute.return_value = [np.zeros(1, dtype=np.float32)]
        adapter._input_dtypes = [np.dtype("float32")]

        adapter.predict({"state": state})

        value = adapter._method.execute.call_args[0][0][0]
        assert value.flags.c_contiguous
        np.testing.assert_array_equal(value, state)
        if stride == 1:
            assert value is state

    def test_predict_preserves_scalar_shape(self) -> None:
        """Contiguous conversion must not add dimensions to scalar tensor inputs."""
        adapter = ExecuTorchAdapter()
        adapter._method = MagicMock()
        adapter._method.execute.return_value = np.array(2.0, dtype=np.float32)
        adapter._input_dtypes = [np.dtype("float32")]

        outputs = adapter.predict({"scale": np.array(1.0, dtype=np.float64)})

        value = adapter._method.execute.call_args[0][0][0]
        assert isinstance(value, np.ndarray)
        assert value.shape == ()
        assert value.dtype == np.float32
        assert outputs["output_0"].shape == ()

    def test_predict_converts_buffer_outputs(self) -> None:
        """Lightweight runtime tensor buffers must be returned as NumPy arrays."""
        expected = np.array([[1.0, 2.0]], dtype=np.float32)
        adapter = ExecuTorchAdapter()
        adapter._method = MagicMock()
        adapter._method.execute.return_value = [memoryview(expected)]
        adapter._output_names = ["action"]

        outputs = adapter.predict({"state": np.zeros((1, 2), dtype=np.float32)})

        assert isinstance(outputs["action"], np.ndarray)
        np.testing.assert_array_equal(outputs["action"], expected)

    def test_input_output_names(self) -> None:
        """Test properties return correct values."""
        adapter = ExecuTorchAdapter()
        adapter._input_names = ["x"]
        adapter._output_names = ["y"]

        assert adapter.input_names == ["x"]
        assert adapter.output_names == ["y"]

    def test_read_input_dtypes(self) -> None:
        """Runtime dtype names map to NumPy without importing EXIR or Torch."""

        def input_tensor_meta(i: int) -> MagicMock:
            if i == 2:
                raise RuntimeError("non-tensor input")
            return MagicMock(dtype_name=MagicMock(return_value=["float32", "int64", None, "unknown"][i]))

        adapter = ExecuTorchAdapter()
        adapter._method = MagicMock()
        adapter._method.metadata.num_inputs.return_value = 4
        adapter._method.metadata.input_tensor_meta.side_effect = input_tensor_meta

        with patch.dict("sys.modules", {"executorch.exir": None, "executorch.exir.tensor": None}):
            assert adapter._read_input_dtypes() == [np.dtype("float32"), np.dtype("int64"), None, None]

    def test_read_input_dtypes_without_metadata_returns_empty(self) -> None:
        """Methods without readable metadata disable dtype casting."""
        adapter = ExecuTorchAdapter()
        adapter._method = object()  # no ``metadata`` attribute

        assert adapter._read_input_dtypes() == []
