# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for mixin_export module."""

import json
import logging
from dataclasses import dataclass
from unittest.mock import MagicMock, patch
from pathlib import Path

import onnx
import openvino
import pytest
import torch

from physicalai.export.backends import (
    ExecuTorchExportParameters,
    ExportParameters,
    ONNXExportParameters,
    OpenVINOExportParameters,
    TorchExportParameters,
)
from physicalai.export.mixin_policy import (
    ExportablePolicyMixin,
    ExportBackend,
    _set_openvino_input_names,  # noqa: PLC2701
    _quiet_onnx_export_logs,  # noqa: PLC2701
)
from physicalai.inference.data import (
    InferenceFeature,
    InferenceFeatureDtype,
    InferenceFeatureType,
)
from physicalai.inference.manifest import ComponentSpec, Manifest, ObservationHistorySpec


# Test configurations
@dataclass
class SimpleConfig:
    """Simple configuration for testing."""

    input_dim: int = 10
    output_dim: int = 5


# Test models
class SimpleModel(torch.nn.Module):
    """Simple PyTorch model for testing."""

    def __init__(self, config: SimpleConfig):
        super().__init__()
        self.config = config
        self.linear = torch.nn.Linear(config.input_dim, config.output_dim)

    def forward(self, x):
        return self.linear(x)


class ModelWithSampleInput(torch.nn.Module):
    """Model implementing sample_input property."""

    def __init__(self, input_dim: int = 10, output_dim: int = 5):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = torch.nn.Linear(input_dim, output_dim)

    def forward(self, batch):
        # batch is a dict passed as the first parameter
        return self.linear(batch["input_tensor"])

    @property
    def sample_input(self) -> dict[str, torch.Tensor]:
        """Generate sample input."""
        return {"input_tensor": torch.randn(1, self.input_dim)}


class ModelWithExtraExportArgs(torch.nn.Module):
    """Model implementing extra_export_args property."""

    def __init__(self, input_dim: int = 10, output_dim: int = 5):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.linear = torch.nn.Linear(input_dim, output_dim)

    def forward(self, batch):
        # batch is a dict passed as the first parameter
        return self.linear(batch["x"])

    @property
    def sample_input(self) -> dict[str, torch.Tensor]:
        """Generate sample input."""
        return {"x": torch.randn(1, self.input_dim)}

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        """Extra ONNX export arguments."""
        return {
            "onnx": ONNXExportParameters(
                exporter_kwargs={"output_names": ["output"]},
            ),
        }


class ModelWithMultipleInputs(torch.nn.Module):
    """Model with multiple inputs in the dict."""

    def __init__(self):
        super().__init__()
        self.linear1 = torch.nn.Linear(5, 10)
        self.linear2 = torch.nn.Linear(5, 10)
        self.combine = torch.nn.Linear(20, 8)

    def forward(self, batch):
        # batch is a dict containing multiple tensors
        x1 = self.linear1(batch["input_a"])
        x2 = self.linear2(batch["input_b"])
        combined = torch.cat([x1, x2], dim=-1)
        return self.combine(combined)

    @property
    def sample_input(self) -> dict[str, torch.Tensor]:
        """Generate sample input."""
        return {
            "input_a": torch.randn(1, 5),
            "input_b": torch.randn(1, 5),
        }


class ModelWithDictInput(torch.nn.Module):
    """Model accepting dict input (single parameter)."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(10, 5)

    def forward(self, batch):
        # batch is expected to be a dict
        return self.linear(batch["data"])

    @property
    def sample_input(self) -> dict[str, torch.Tensor]:
        """Generate sample input."""
        return {"data": torch.randn(1, 10)}


class IdentityPreprocessor(torch.nn.Module):
    """Identity preprocessor that returns input as-is."""

    def forward(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return x


class ExportWrapper(ExportablePolicyMixin):
    """Wrapper class for testing Export mixin."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self._preprocessor = IdentityPreprocessor()
        self.device = torch.device("cpu")
        self._extra_export_args = {
            ExportBackend.ONNX: ONNXExportParameters(),
            ExportBackend.OPENVINO: OpenVINOExportParameters(),
        }

    @property
    def sample_input(self) -> dict[str, torch.Tensor] | None:
        # Delegate to the test model's ``sample_input`` if it exposes one.
        model_sample = getattr(self.model, "sample_input", None)
        return model_sample if isinstance(model_sample, dict) else None

    @property
    def extra_export_args(self):
        return self._extra_export_args

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        return [ExportBackend.TORCH, ExportBackend.ONNX, ExportBackend.OPENVINO, ExportBackend.EXECUTORCH]


def test_export_name_preserves_default_and_allows_override() -> None:
    class NamedExportWrapper(ExportWrapper):
        @property
        def export_name(self) -> str:
            return "canonical_name"

    model = ModelWithSampleInput()
    assert ExportWrapper(model).export_name == "exportwrapper"
    assert NamedExportWrapper(model).export_name == "canonical_name"


class TestToOnnx:
    """Tests for to_onnx method."""

    def test_to_onnx_with_sample_input_from_model(self, tmp_path):
        """Test ONNX export using model's sample_input property."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        wrapper.to_onnx(output_path)

        assert output_path.exists()
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        # Verify the ONNX model can be loaded
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

    def test_to_onnx_with_provided_input_sample(self, tmp_path):
        """Test ONNX export with explicitly provided input sample."""
        model = SimpleModel(SimpleConfig(input_dim=8, output_dim=4))

        # Wrap the model with a forward that accepts batch dict
        class WrappedModel(torch.nn.Module):
            def __init__(self, inner_model):
                super().__init__()
                self.inner = inner_model

            def forward(self, batch):
                return self.inner(batch["x"])

        wrapped = WrappedModel(model)
        wrapper = ExportWrapper(wrapped)

        input_sample = {"x": torch.randn(1, 8)}
        output_path = tmp_path / "model.onnx"

        wrapper.to_onnx(output_path, input_sample=input_sample)

        assert output_path.exists()
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        # Verify the ONNX model
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

    def test_to_onnx_kwargs_override_model_args(self, tmp_path):
        """Test that provided kwargs override model's extra_export_args."""
        model = ModelWithExtraExportArgs(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        # Override the output_names from the model
        wrapper.to_onnx(output_path, output_names=["custom_output"])

        assert output_path.exists()
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        # Verify the ONNX model
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

        # Check that custom output name is used
        output_names = [output.name for output in onnx_model.graph.output]
        assert "custom_output" in output_names

    def test_to_onnx_with_multiple_inputs(self, tmp_path):
        """Test ONNX export with model having multiple inputs."""
        model = ModelWithMultipleInputs()
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        wrapper.to_onnx(output_path)

        assert output_path.exists()
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        # Verify the ONNX model
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

        # Check that both inputs are in the model
        input_names = [input.name for input in onnx_model.graph.input]
        assert "input_a" in input_names
        assert "input_b" in input_names

    def test_to_onnx_with_dict_input(self, tmp_path):
        """Test ONNX export with model accepting dict as single parameter."""
        model = ModelWithDictInput()
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        wrapper.to_onnx(output_path)

        assert output_path.exists()
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        # Verify the ONNX model
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

    def test_to_onnx_without_sample_input_raises_error(self, tmp_path):
        """Test that RuntimeError is raised when no input sample is provided."""
        # Model without sample_input property
        model = SimpleModel(SimpleConfig())
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        with pytest.raises(RuntimeError, match="input sample must be provided"):
            wrapper.to_onnx(output_path)

    def test_to_onnx_via_export_method(self, tmp_path):
        """Test ONNX export using the generic export method."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        wrapper.export(backend="onnx", output_path=output_path)

        assert output_path.exists()
        assert ExportBackend.ONNX in wrapper.get_supported_export_backends()

        # Verify the ONNX model can be loaded
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)

    def test_to_onnx_suppresses_per_node_exporter_logs(self, tmp_path, caplog):
        """Test that the exporter's per-node INFO chatter is not propagated."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        with caplog.at_level(logging.INFO):
            wrapper.to_onnx(tmp_path / "model.onnx")

        noisy = [
            record
            for record in caplog.records
            if record.levelno <= logging.INFO and record.name.split(".")[0] in {"onnxscript", "onnx_ir"}
        ]
        assert noisy == []


class TestQuietOnnxExportLogs:
    """Tests for the _quiet_onnx_export_logs context manager."""

    def test_levels_restored_on_exception(self):
        """Test that original levels are restored even when the block raises."""
        onnxscript_logger = logging.getLogger("onnxscript")
        onnxscript_logger.setLevel(logging.DEBUG)

        try:
            with pytest.raises(ValueError, match="boom"), _quiet_onnx_export_logs():
                assert onnxscript_logger.level == logging.WARNING
                raise ValueError("boom")

            assert onnxscript_logger.level == logging.DEBUG
        finally:
            onnxscript_logger.setLevel(logging.NOTSET)

    def test_explicitly_quieter_logger_left_untouched(self):
        """Test that a logger already above WARNING keeps its configured level."""
        onnxscript_logger = logging.getLogger("onnxscript")
        onnxscript_logger.setLevel(logging.ERROR)

        try:
            with _quiet_onnx_export_logs():
                assert onnxscript_logger.level == logging.ERROR
        finally:
            onnxscript_logger.setLevel(logging.NOTSET)


class TestObservationHistory:
    """Tests for runtime sampling requirements in exported manifests."""

    @pytest.mark.parametrize("backend", [ExportBackend.TORCH, ExportBackend.ONNX, ExportBackend.OPENVINO])
    @pytest.mark.parametrize("history", [None, ObservationHistorySpec(n_obs_steps=3, stride=2)])
    def test_exports_observation_history(
        self, tmp_path: Path, backend: ExportBackend, history: ObservationHistorySpec | None
    ) -> None:
        """Sampling requirements round-trip without inserting a preprocessor."""
        wrapper = ExportWrapper(ModelWithSampleInput())
        wrapper._extra_export_args[backend] = backend.parameter_class(observation_history=history)

        wrapper.export(backend=backend, output_path=tmp_path / f"model{backend.extension}")

        manifest = Manifest.load(tmp_path)
        assert manifest.model.observation_history == history
        assert manifest.model.preprocessors == []
        raw = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert "observation_history" not in raw
        if history is None:
            assert "observation_history" not in raw["model"]
        else:
            assert raw["model"]["observation_history"] == {"n_obs_steps": 3, "stride": 2}


class TestToOpenVINO:
    """Tests for to_openvino method."""

    def test_exported_tokenizer_enables_truncation(self, tmp_path) -> None:
        """Converted tokenizers enforce the same fixed width as training."""
        wrapper = ExportWrapper(ModelWithSampleInput())
        wrapper._preprocessor.tokenizer = MagicMock()
        wrapper._preprocessor.max_token_len = 31
        wrapper._extra_export_args = {
            ExportBackend.OPENVINO: OpenVINOExportParameters(
                export_tokenizer=True,
                tokenizer_truncation=True,
            ),
        }
        converted_tokenizer = MagicMock()

        with (
            patch(
                "physicalai.export.mixin_policy.openvino_tokenizers.convert_tokenizer",
                return_value=converted_tokenizer,
            ) as convert_tokenizer,
            patch("physicalai.export.mixin_policy.openvino.save_model"),
        ):
            wrapper.to_openvino(tmp_path / "model.xml")

        convert_tokenizer.assert_called_once_with(
            wrapper._preprocessor.tokenizer,
            with_detokenizer=False,
            max_length=31,
            use_max_padding=True,
            truncation=True,
        )

    def test_to_openvino_with_sample_input_from_model(self, tmp_path):
        """Test OpenVINO export using model's sample_input property."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.xml"
        wrapper.to_openvino(output_path)

        assert ExportBackend.OPENVINO in wrapper.get_supported_export_backends()
        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()

    def test_to_openvino_default_export_args(self, tmp_path):
        """Test that provided kwargs override model's extra_export_args."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)

        wrapper = ExportWrapper(model)
        wrapper._extra_export_args = {}
        output_path = tmp_path / "model.xml"
        wrapper.to_openvino(output_path)

        assert output_path.exists()
        assert ExportBackend.OPENVINO in wrapper.get_supported_export_backends()

    def test_to_openvino_with_provided_input_sample(self, tmp_path):
        """Test OpenVINO export with explicitly provided input sample."""
        model = SimpleModel(SimpleConfig(input_dim=8, output_dim=4))

        # Wrap the model with a forward that accepts batch dict
        class WrappedModel(torch.nn.Module):
            def __init__(self, inner_model):
                super().__init__()
                self.inner = inner_model

            def forward(self, batch):
                return self.inner(batch["x"])

        wrapped = WrappedModel(model)
        wrapper = ExportWrapper(wrapped)

        input_sample = {"x": torch.randn(1, 8)}
        output_path = tmp_path / "model.xml"

        wrapper.to_openvino(output_path, input_sample=input_sample)

        assert ExportBackend.OPENVINO in wrapper.get_supported_export_backends()
        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()

    def test_to_openvino_with_multiple_inputs(self, tmp_path):
        """Test OpenVINO export with model having multiple inputs."""
        model = ModelWithMultipleInputs()
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.xml"
        wrapper.to_openvino(output_path)

        assert ExportBackend.OPENVINO in wrapper.get_supported_export_backends()
        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()

    def test_to_openvino_with_dict_input(self, tmp_path):
        """Test OpenVINO export with model accepting dict as single parameter."""
        model = ModelWithDictInput()
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.xml"
        wrapper.to_openvino(output_path)

        assert ExportBackend.OPENVINO in wrapper.get_supported_export_backends()
        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()

    def test_to_openvino_without_sample_input_raises_error(self, tmp_path):
        """Test that RuntimeError is raised when no input sample is provided."""
        # Model without sample_input property
        model = SimpleModel(SimpleConfig())
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.xml"

        with pytest.raises(RuntimeError, match="input sample must be provided"):
            wrapper.to_openvino(output_path)

    @pytest.mark.parametrize("fp16", [True, False])
    def test_to_openvino_via_export_method(self, tmp_path, fp16):
        """Test OpenVINO export using the generic export method."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        wrapper._extra_export_args = {
            "openvino": OpenVINOExportParameters(
                compress_to_fp16=fp16,
            ),
        }

        output_path = tmp_path / "model.xml"
        wrapper.export(backend="openvino", output_path=output_path)

        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()

    def test_to_openvino_via_onnx(self, tmp_path):
        """Test OpenVINO export via ONNX intermediate model."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        wrapper._extra_export_args = {
            ExportBackend.OPENVINO: OpenVINOExportParameters(
                via_onnx=True,
            ),
        }

        output_path = tmp_path / "model.xml"
        wrapper.to_openvino(output_path)

        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()

    def test_to_openvino_converts_and_saves_on_cpu_then_restores_device(self, tmp_path):
        """Convert and save run with the model on CPU; the original device is restored afterwards."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        # Pretend the policy lives on an accelerator; ``to`` is mocked so no real move happens.
        wrapper.device = torch.device("meta")
        input_sample = {"input_tensor": torch.randn(1, 10)}

        calls = MagicMock()
        calls.convert_model.side_effect = openvino.convert_model
        calls.save_model.side_effect = openvino.save_model
        with (
            patch.object(model, "to", side_effect=lambda *_args, **_kwargs: calls.to(*_args) or model),
            patch("physicalai.export.mixin_policy.openvino.convert_model", calls.convert_model),
            patch("physicalai.export.mixin_policy.openvino.save_model", calls.save_model),
        ):
            wrapper.to_openvino(tmp_path / "model.xml", input_sample=input_sample)

        call_names = [name for name, *_ in calls.mock_calls if name in {"to", "convert_model", "save_model"}]
        assert call_names == ["to", "convert_model", "save_model", "to"]
        assert calls.to.call_args_list[0].args == ("cpu",)
        assert calls.to.call_args_list[-1].args == (torch.device("meta"),)

    def test_to_openvino_restores_device_when_conversion_fails(self, tmp_path):
        """The original device is restored even if conversion raises."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        wrapper.device = torch.device("meta")

        to_calls = []
        with (
            patch.object(model, "to", side_effect=lambda *args, **_kwargs: to_calls.append(args) or model),
            patch(
                "physicalai.export.mixin_policy.openvino.convert_model",
                side_effect=RuntimeError("conversion failed"),
            ),
            pytest.raises(RuntimeError, match="conversion failed"),
        ):
            wrapper.to_openvino(tmp_path / "model.xml", input_sample={"input_tensor": torch.randn(1, 10)})

        assert to_calls == [("cpu",), (torch.device("meta"),)]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_to_openvino_bf16_cuda_model(self, tmp_path):
        """Regression: bf16 weights on CUDA used to segfault in ``openvino.save_model``."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5).to("cuda", torch.bfloat16)
        wrapper = ExportWrapper(model)
        wrapper.device = torch.device("cuda")

        output_path = tmp_path / "model.xml"
        wrapper.to_openvino(
            output_path, input_sample={"input_tensor": torch.randn(1, 10, device="cuda", dtype=torch.bfloat16)}
        )

        assert output_path.exists()
        assert (tmp_path / "model.bin").exists()
        assert next(model.parameters()).device.type == "cuda"


class TestOpenVINOInputNames:
    """Tests for OpenVINO input name normalization."""

    def test_set_openvino_input_names_matches_alias_sets(self) -> None:
        """Configured names collapse the matching port's aliases to one name."""
        port_a = MagicMock()
        port_b = MagicMock()
        port_a.get_names.return_value = {"3497", "position_ids", "3496"}
        port_b.get_names.return_value = {"input_ids"}
        ov_model = MagicMock()
        ov_model.inputs = [port_a, port_b]

        _set_openvino_input_names(ov_model, ["position_ids", "input_ids"])

        port_a.tensor.set_names.assert_called_once_with({"position_ids"})
        port_b.tensor.set_names.assert_called_once_with({"input_ids"})

    def test_set_openvino_input_names_is_noop_when_not_configured(self) -> None:
        """Policies that do not opt in leave OpenVINO input names untouched."""
        port = MagicMock()
        ov_model = MagicMock()
        ov_model.inputs = [port]

        _set_openvino_input_names(ov_model, [])

        port.tensor.set_names.assert_not_called()

    def test_set_openvino_input_names_skips_unmatched_names(self) -> None:
        """Unmatched configured names leave unrelated ports untouched."""
        port_a = MagicMock()
        port_b = MagicMock()
        port_a.get_names.return_value = {"pixel_values"}
        port_b.get_names.return_value = {"input_ids"}
        ov_model = MagicMock()
        ov_model.inputs = [port_a, port_b]

        _set_openvino_input_names(ov_model, ["position_ids", "input_ids"])

        port_a.tensor.set_names.assert_not_called()
        port_b.tensor.set_names.assert_called_once_with({"input_ids"})


class TestToExecutorch:
    """Tests for to_executorch method."""

    def _mock_executorch_modules(self):
        """Create mock modules for executorch lazy imports.

        Returns a dict of mock modules and key mock objects for assertions.
        """
        mock_exir = MagicMock()
        mock_to_edge = MagicMock()
        mock_exir.to_edge_transform_and_lower = mock_to_edge

        mock_edge_program = MagicMock()
        mock_to_edge.return_value = mock_edge_program

        mock_exec_program = MagicMock()
        mock_edge_program.to_executorch.return_value = mock_exec_program

        mock_openvino_partitioner_mod = MagicMock()
        mock_backend_details_mod = MagicMock()

        modules = {
            "executorch": MagicMock(),
            "executorch.exir": mock_exir,
            "executorch.backends": MagicMock(),
            "executorch.backends.openvino": MagicMock(),
            "executorch.backends.openvino.partitioner": mock_openvino_partitioner_mod,
            "executorch.exir.backend": MagicMock(),
            "executorch.exir.backend.backend_details": mock_backend_details_mod,
        }

        return {
            "modules": modules,
            "mock_to_edge": mock_to_edge,
            "mock_edge_program": mock_edge_program,
            "mock_exec_program": mock_exec_program,
            "mock_openvino_partitioner_mod": mock_openvino_partitioner_mod,
            "mock_backend_details_mod": mock_backend_details_mod,
        }

    def test_to_executorch_happy_path(self, tmp_path):
        """Test full ExecuTorch export flow with mocked executorch modules."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mocks = self._mock_executorch_modules()

        with patch.dict("sys.modules", mocks["modules"]), patch("torch.export.export") as mock_torch_export:
            mock_torch_export.return_value = MagicMock()  # aten_dialect

            result = wrapper.to_executorch(tmp_path / "model.pte")

            # Assert write_to_file was called (writes .pte content)
            mocks["mock_exec_program"].write_to_file.assert_called_once()

            # Assert manifest.json was created
            assert (tmp_path / "manifest.json").exists()

            # Assert .pte file was created (open() creates it even with mocked write)
            assert (tmp_path / "model.pte").exists()

            assert result == tmp_path / "model.pte"

            assert mocks["mock_to_edge"].call_args.kwargs["constant_methods"] == {
                "input_names": ["input_tensor"],
                "output_names": ["action"],
            }

    def test_to_executorch_without_optional_transformers(self, tmp_path):
        """ExecuTorch export remains available without the optional Transformers dependency."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        mocks = self._mock_executorch_modules()

        with (
            patch.dict(
                "sys.modules",
                {
                    **mocks["modules"],
                    "transformers": None,
                    "transformers.exporters": None,
                    "transformers.exporters.utils": None,
                },
            ),
            patch("torch.export.export", return_value=MagicMock()),
        ):
            result = wrapper.to_executorch(tmp_path / "model.pte")

        assert result == tmp_path / "model.pte"
        mocks["mock_exec_program"].write_to_file.assert_called_once()

    @pytest.mark.parametrize("history", [None, ObservationHistorySpec(n_obs_steps=3, stride=2)])
    def test_to_executorch_manifest_records_processors_and_input_names(
        self, tmp_path: Path, history: ObservationHistorySpec | None
    ) -> None:
        """Manifest stores processors, tensor-only input_names, and root sampling requirements."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        wrapper._extra_export_args[ExportBackend.EXECUTORCH] = ExecuTorchExportParameters(
            preprocessors_specs=[ComponentSpec(type="to_float_tensor")],
            postprocessors_specs=[ComponentSpec(type="action_chunk_trimmer", n_action_steps=5)],
            observation_history=history,
        )

        mocks = self._mock_executorch_modules()
        with patch.dict("sys.modules", mocks["modules"]), patch("torch.export.export", return_value=MagicMock()):
            wrapper.to_executorch(tmp_path / "model.pte")

        manifest = Manifest.load(tmp_path / "manifest.json")
        assert [spec.type for spec in manifest.model.preprocessors] == ["to_float_tensor"]
        assert [spec.type for spec in manifest.model.postprocessors] == ["action_chunk_trimmer"]
        assert manifest.model.observation_history == history

        raw = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert raw["input_names"] == ["input_tensor"]
        assert "observation_history" not in raw
        if history is None:
            assert "observation_history" not in raw["model"]
        else:
            assert raw["model"]["observation_history"] == {"n_obs_steps": 3, "stride": 2}

    def test_to_executorch_no_sample_input(self, tmp_path):
        """Test that RuntimeError is raised when model has no sample_input."""
        model = SimpleModel(SimpleConfig())
        wrapper = ExportWrapper(model)

        with pytest.raises(RuntimeError, match="input sample"):
            wrapper.to_executorch(tmp_path / "model.pte")

    def test_to_executorch_rejects_non_tensor_input_sample(self, tmp_path):
        """Test that ValueError lists non-tensor entries in a user-provided input_sample."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        input_sample = {"x": torch.randn(1, 10), "task": "pick up the cube"}

        with pytest.raises(ValueError, match=r"non-tensor: \['task'\]"):
            wrapper.to_executorch(tmp_path / "model.pte", input_sample=input_sample)

        assert not (tmp_path / "model.pte").exists()

    def test_to_executorch_import_error(self, tmp_path):
        """Test that ImportError is raised when executorch is not installed."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        with patch.dict("sys.modules", {"executorch.exir": None}), pytest.raises(ImportError):
            wrapper.to_executorch(tmp_path / "model.pte")

    def test_to_executorch_unsupported_delegate(self, tmp_path):
        """Test that ValueError is raised for unsupported delegate."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mocks = self._mock_executorch_modules()

        with (
            patch.dict("sys.modules", mocks["modules"]),
            patch("torch.export.export", return_value=MagicMock()),
            pytest.raises(ValueError, match="Unsupported"),
        ):
            wrapper.to_executorch(tmp_path / "model.pte", delegate="unsupported_delegate")

    def test_to_executorch_no_delegate(self, tmp_path):
        """Test ExecuTorch export in portable mode (no partitioner)."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mocks = self._mock_executorch_modules()

        with patch.dict("sys.modules", mocks["modules"]), patch("torch.export.export") as mock_torch_export:
            mock_torch_export.return_value = MagicMock()

            wrapper.to_executorch(tmp_path / "model.pte", delegate=None)

            # Assert to_edge_transform_and_lower was called without partitioner kwarg
            mocks["mock_to_edge"].assert_called_once()
            call_args = mocks["mock_to_edge"].call_args
            assert "partitioner" not in (call_args.kwargs or {})

    def test_to_executorch_custom_delegate_config(self, tmp_path):
        """Test ExecuTorch export with custom delegate configuration."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mocks = self._mock_executorch_modules()
        mock_compile_spec = mocks["mock_backend_details_mod"].CompileSpec

        with patch.dict("sys.modules", mocks["modules"]), patch("torch.export.export") as mock_torch_export:
            mock_torch_export.return_value = MagicMock()

            wrapper.to_executorch(tmp_path / "model.pte", delegate="openvino", delegate_config={"device": "GPU"})

            # Assert CompileSpec was called with ("device", b"GPU")
            mock_compile_spec.assert_called_once_with("device", b"GPU")

    @pytest.mark.parametrize(
        ("delegate", "delegate_config", "expect_compress"),
        [
            ("openvino", {"compress_weights": True}, True),
            ("openvino", None, False),
            ("xnnpack", {"compress_weights": True}, False),
        ],
    )
    def test_to_executorch_compress_weights(self, tmp_path, delegate, delegate_config, expect_compress):
        """Test that weights are compressed only for the OpenVINO delegate when requested."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mocks = self._mock_executorch_modules()
        mocks["modules"].update({
            "executorch.backends.xnnpack": MagicMock(),
            "executorch.backends.xnnpack.partition": MagicMock(),
            "executorch.backends.xnnpack.partition.xnnpack_partitioner": MagicMock(),
        })
        aten_dialect = MagicMock()

        with (
            patch.dict("sys.modules", mocks["modules"]),
            patch("torch.export.export", return_value=aten_dialect),
            patch("physicalai.export.mixin_policy.compress_weights_executorch_openvino_int8_sym") as mock_compress,
        ):
            wrapper.to_executorch(tmp_path / "model.pte", delegate=delegate, delegate_config=delegate_config)

        lowered_program = mocks["mock_to_edge"].call_args.args[0]
        if expect_compress:
            mock_compress.assert_called_once()
            assert mock_compress.call_args.args[0] is aten_dialect
            assert lowered_program is mock_compress.return_value
        else:
            mock_compress.assert_not_called()
            assert lowered_program is aten_dialect

    def test_export_dispatches_to_executorch(self, tmp_path):
        """Test that export() dispatcher calls to_executorch()."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        with patch.object(wrapper, "to_executorch") as mock_to_executorch:
            wrapper.export(backend=ExportBackend.EXECUTORCH, output_path=tmp_path / "model.pte")
            mock_to_executorch.assert_called_once()


class TorchExportWrapper(ExportablePolicyMixin):
    """Policy-like wrapper that emulates chunk-aware torch export.

    Mirrors how real policies build :class:`TorchExportParameters` based on
    ``chunk_size`` vs ``n_action_steps``, appending an ``action_chunk_trimmer``
    postprocessor when the two differ.
    """

    def __init__(self, model: torch.nn.Module, chunk_size: int, n_action_steps: int):
        self.model = model
        self._preprocessor = IdentityPreprocessor()
        self.device = torch.device("cpu")
        self.chunk_size = chunk_size
        self.n_action_steps = n_action_steps

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        postproc_specs: list[ComponentSpec] = []
        if self.chunk_size != self.n_action_steps:
            postproc_specs.append(
                ComponentSpec(
                    type="action_chunk_trimmer",
                    n_action_steps=self.n_action_steps,
                ),
            )
        return {
            ExportBackend.TORCH: TorchExportParameters(
                preprocessors_specs=[ComponentSpec(type="to_float_tensor")],
                postprocessors_specs=postproc_specs,
            )
        }

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        return [ExportBackend.TORCH]


class TestToTorch:
    """Tests for to_torch method."""

    def test_to_torch_adds_action_chunk_trimmer_when_chunk_differs(self, tmp_path):
        """Trimmer postprocessor is recorded when chunk_size != n_action_steps."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = TorchExportWrapper(model, chunk_size=10, n_action_steps=5)

        wrapper.to_torch(tmp_path)

        manifest = Manifest.load(tmp_path / "manifest.json")
        postproc_types = [spec.type for spec in manifest.model.postprocessors]
        assert "action_chunk_trimmer" in postproc_types

        trimmer = next(spec for spec in manifest.model.postprocessors if spec.type == "action_chunk_trimmer")
        assert trimmer.model_dump()["n_action_steps"] == 5

    def test_to_torch_no_trimmer_when_chunk_matches(self, tmp_path):
        """No trimmer is added when chunk_size equals n_action_steps."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = TorchExportWrapper(model, chunk_size=5, n_action_steps=5)

        wrapper.to_torch(tmp_path)

        manifest = Manifest.load(tmp_path / "manifest.json")
        postproc_types = [spec.type for spec in manifest.model.postprocessors]
        assert "action_chunk_trimmer" not in postproc_types

    def test_to_torch_records_to_float_tensor_preprocessor(self, tmp_path):
        """The ``to_float_tensor`` preprocessor spec is recorded in the manifest."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = TorchExportWrapper(model, chunk_size=5, n_action_steps=5)

        wrapper.to_torch(tmp_path)

        manifest = Manifest.load(tmp_path / "manifest.json")
        preproc_types = [spec.type for spec in manifest.model.preprocessors]
        assert "to_float_tensor" in preproc_types


class TestSampleInputFromSchema:
    """Tests for the default ``sample_input`` property derived from ``inputs_schema``."""

    def test_sample_input_built_from_inputs_schema(self):
        """``sample_input`` materializes a tensor/string per schema feature."""
        schema = [
            InferenceFeature(
                ftype=InferenceFeatureType.VISUAL,
                shape=(3, 4, 4),
                name="image",
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
            InferenceFeature(
                ftype=InferenceFeatureType.STATE,
                shape=(7,),
                name="state",
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
            InferenceFeature(
                ftype=InferenceFeatureType.COMMON,
                shape=(),
                name="step",
                dtype=InferenceFeatureDtype.INT64,
            ),
            InferenceFeature(
                ftype=InferenceFeatureType.LANGUAGE,
                shape=(),
                name="task",
                dtype=InferenceFeatureDtype.STRING,
            ),
        ]

        policy = ExportablePolicyMixin()
        with patch.object(ExportablePolicyMixin, "inputs_schema", new_callable=lambda: property(lambda _self: schema)):
            sample = policy.sample_input

        assert sample is not None
        assert set(sample.keys()) == {"image", "state", "step", "task"}

        assert isinstance(sample["image"], torch.Tensor)
        assert sample["image"].shape == (1, 3, 4, 4)
        assert sample["image"].dtype == torch.float32

        assert isinstance(sample["state"], torch.Tensor)
        assert sample["state"].shape == (1, 7)
        assert sample["state"].dtype == torch.float32

        assert isinstance(sample["step"], torch.Tensor)
        assert sample["step"].shape == ()
        assert sample["step"].dtype == torch.int64

        assert sample["task"] == "Example prompt string"


class TestDefaultExportInputSample:
    """Tests for ``_get_default_export_input_sample``."""

    def test_tensors_moved_to_policy_device(self):
        """Processed sample tensors are moved to the policy's ``device``."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)
        # ``meta`` device works without GPU hardware and is easy to assert on.
        wrapper.device = torch.device("meta")

        sample = wrapper._get_default_export_input_sample()

        assert sample is not None
        assert all(tensor.device.type == "meta" for tensor in sample.values())

    def test_returns_none_without_sample_input(self):
        """``None`` is returned when the policy provides no ``sample_input``."""
        model = SimpleModel(SimpleConfig())
        wrapper = ExportWrapper(model)

        assert wrapper._get_default_export_input_sample() is None


class TestPostExportHooks:
    """Tests for post_export_hooks in export() and compress_weights_openvino_int8_sym hook."""

    def test_hook_import_succeeds(self):
        """Test that the hook can be imported without nncf installed."""
        from physicalai.export.hooks import compress_weights_openvino_int8_sym  # noqa: F401

    def test_hook_raises_import_error_without_nncf(self, tmp_path):
        """Test that hook raises ImportError with install hint when nncf is missing."""
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "nncf":
                raise ImportError("No module named 'nncf'")
            return real_import(name, *args, **kwargs)

        from physicalai.export.hooks import compress_weights_openvino_int8_sym

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError, match="physicalai-train\\[nncf\\]"):
                compress_weights_openvino_int8_sym(tmp_path / "model.xml")

    def test_hook_calls_compress_weights_int8_sym(self, tmp_path):
        """Test that hook calls nncf.compress_weights with INT8_SYM mode."""

        from physicalai.export.hooks import compress_weights_openvino_int8_sym

        mock_nncf = MagicMock()
        mock_nncf.CompressWeightsMode.INT8_SYM = "int8_sym"
        mock_compressed = MagicMock()
        mock_nncf.compress_weights.return_value = mock_compressed

        mock_ov = MagicMock()
        mock_model = MagicMock()
        mock_ov.Core.return_value.read_model.return_value = mock_model

        # ``save_model`` writes to a temp path first; emulate it creating the staged
        # .xml/.bin files so the subsequent atomic ``Path.replace`` can find them.
        def fake_save_model(_model, path):
            Path(path).write_text("xml")
            Path(path).with_suffix(".bin").write_text("bin")

        mock_ov.save_model.side_effect = fake_save_model

        model_path = tmp_path / "model.xml"

        with patch.dict("sys.modules", {"nncf": mock_nncf, "openvino": mock_ov}):
            compress_weights_openvino_int8_sym(model_path)

        mock_ov.Core.return_value.read_model.assert_called_once_with(str(model_path))
        mock_nncf.compress_weights.assert_called_once_with(mock_model, mode="int8_sym")

        # The model is saved to a staged temp path (not the final path), then swapped
        # atomically into place. Assert on the staged call and the final placement.
        assert mock_ov.save_model.call_count == 1
        saved_model, saved_path = mock_ov.save_model.call_args.args
        assert saved_model is mock_compressed
        assert Path(saved_path).name == "model.xml"
        assert Path(saved_path) != Path(model_path)
        assert (tmp_path / "model.xml").exists()
        assert (tmp_path / "model.bin").exists()

    def test_executorch_hook_raises_import_error_without_nncf(self):
        """Test that ExecuTorch hook raises ImportError with install hint when nncf is missing."""
        import builtins

        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "nncf":
                raise ImportError("No module named 'nncf'")
            return real_import(name, *args, **kwargs)

        from physicalai.export.hooks import compress_weights_executorch_openvino_int8_sym

        with patch("builtins.__import__", side_effect=mock_import):
            with pytest.raises(ImportError, match="physicalai-train\\[nncf\\]"):
                compress_weights_executorch_openvino_int8_sym(MagicMock(), ())

    def test_executorch_hook_compresses_and_reexports(self):
        """Test that ExecuTorch hook compresses the program module with INT8_SYM and re-exports it."""
        from physicalai.export.hooks import compress_weights_executorch_openvino_int8_sym

        mock_nncf = MagicMock()
        mock_nncf.CompressWeightsMode.INT8_SYM = "int8_sym"
        mock_compressed = MagicMock()
        mock_nncf.compress_weights.return_value = mock_compressed

        exported_program = MagicMock()
        example_args = ({"x": torch.zeros(1)},)

        with (
            patch.dict("sys.modules", {"nncf": mock_nncf}),
            patch("torch.export.export") as mock_export,
        ):
            result = compress_weights_executorch_openvino_int8_sym(
                exported_program, example_args, dynamic_shapes="shapes", strict=False
            )

        mock_nncf.compress_weights.assert_called_once_with(exported_program.module.return_value, mode="int8_sym")
        mock_export.assert_called_once_with(mock_compressed, example_args, dynamic_shapes="shapes", strict=False)
        assert result is mock_export.return_value

    def test_executorch_hook_preserves_dynamic_shapes(self):
        """Test that re-exporting the compressed module keeps the dynamic batch dimension."""
        from physicalai.export.hooks import compress_weights_executorch_openvino_int8_sym

        mock_nncf = MagicMock()
        mock_nncf.compress_weights.side_effect = lambda module, mode: module  # noqa: ARG005

        model = torch.nn.Linear(4, 2).eval()
        args = (torch.randn(2, 4),)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=1, max=8)},)
        exported = torch.export.export(model, args, dynamic_shapes=dynamic_shapes)

        with patch.dict("sys.modules", {"nncf": mock_nncf}):
            result = compress_weights_executorch_openvino_int8_sym(exported, args, dynamic_shapes=dynamic_shapes)

        for batch in (1, 4):
            assert result.module()(torch.randn(batch, 4)).shape == (batch, 2)

    def test_export_invokes_post_export_hooks(self, tmp_path):
        """Test that export() calls post_export_hooks after backend dispatch."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mock_hook = MagicMock()
        output_path = tmp_path / "model.xml"
        wrapper.export(backend="openvino", output_path=output_path, post_export_hooks=[mock_hook])

        mock_hook.assert_called_once_with(str(output_path))

    def test_export_invokes_multiple_hooks_in_order(self, tmp_path):
        """Test that multiple hooks are called in sequence."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        call_order = []
        hook1 = MagicMock(side_effect=lambda path: call_order.append(("hook1", path)))
        hook2 = MagicMock(side_effect=lambda path: call_order.append(("hook2", path)))

        output_path = tmp_path / "model.xml"
        wrapper.export(backend="openvino", output_path=output_path, post_export_hooks=[hook1, hook2])

        expected_path = str(output_path)
        assert call_order == [("hook1", expected_path), ("hook2", expected_path)]

    @pytest.mark.parametrize("backend", ["onnx", "openvino"])
    def test_export_hooks_work_for_all_backends(self, tmp_path, backend):
        """Test that hooks are invoked regardless of export backend."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        mock_hook = MagicMock()
        ext = {"onnx": ".onnx", "openvino": ".xml"}[backend]
        output_path = tmp_path / f"model{ext}"
        wrapper.export(backend=backend, output_path=output_path, post_export_hooks=[mock_hook])

        mock_hook.assert_called_once_with(str(output_path))

    def test_export_no_hooks_does_not_fail(self, tmp_path):
        """Test that export works normally without hooks (regression)."""
        model = ModelWithSampleInput(input_dim=10, output_dim=5)
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.xml"
        wrapper.export(backend="openvino", output_path=output_path)

        assert output_path.exists()


class CompiledTrainingModel(torch.nn.Module):
    """Model that mirrors how policies compile and branch on training mode.

    Policies rebind hot methods on the instance (``self.forward =
    torch.compile(self.forward)``) and branch on ``self.training`` in ``forward``,
    computing a loss during training and predicting during eval. The loss branch
    needs keys the export input sample does not carry, so tracing in training mode
    fails loudly.
    """

    def __init__(self, input_dim: int = 10, output_dim: int = 5):
        super().__init__()
        self.input_dim = input_dim
        self.linear = torch.nn.Linear(input_dim, output_dim)
        self.forward = torch.compile(self.forward, mode="default")  # type: ignore[method-assign]

    def forward(self, batch):
        if self.training:
            return self.linear(batch["input_tensor"]) - batch["action"]
        return self.linear(batch["input_tensor"])

    @property
    def sample_input(self) -> dict[str, torch.Tensor]:
        """Generate sample input."""
        return {"input_tensor": torch.randn(1, self.input_dim)}


class TestExportReadyModel:
    """Tests for the _export_ready_model context manager."""

    def test_strips_instance_compile_wrapper_and_restores_it(self):
        """Compiled methods rebound on the instance are removed for the duration."""
        model = CompiledTrainingModel()
        wrapper = ExportWrapper(model)
        compiled = vars(model)["forward"]

        with wrapper._export_ready_model():
            assert "forward" not in vars(model)
            assert model.forward.__func__ is CompiledTrainingModel.forward

        assert vars(model)["forward"] is compiled

    def test_strips_compile_wrappers_on_submodules(self):
        """Nested modules are stripped too, not just the root."""
        model = ModelWithSampleInput()
        model.linear.forward = torch.compile(model.linear.forward, mode="default")
        compiled = vars(model.linear)["forward"]
        wrapper = ExportWrapper(model)

        with wrapper._export_ready_model():
            assert "forward" not in vars(model.linear)

        assert vars(model.linear)["forward"] is compiled

    @pytest.mark.parametrize("was_training", [True, False])
    def test_forces_eval_and_restores_training_mode(self, was_training):
        """The model is traced in eval mode, then put back the way it was."""
        model = ModelWithSampleInput()
        model.train(was_training)
        wrapper = ExportWrapper(model)

        with wrapper._export_ready_model():
            assert not model.training

        assert model.training is was_training

    def test_restores_state_when_the_block_raises(self):
        """A failing export must not leave the model uncompiled or in eval mode."""
        model = CompiledTrainingModel()
        model.train()
        compiled = vars(model)["forward"]
        wrapper = ExportWrapper(model)

        with pytest.raises(RuntimeError, match="export blew up"):
            with wrapper._export_ready_model():
                msg = "export blew up"
                raise RuntimeError(msg)

        assert vars(model)["forward"] is compiled
        assert model.training

    def test_export_traces_the_eval_branch_of_a_training_mode_model(self, tmp_path):
        """A model left in training mode is traced through its eval branch.

        The training branch needs an ``action`` key the export sample does not
        carry, so tracing it at all would fail.
        """
        model = CompiledTrainingModel()
        model.train()
        wrapper = ExportWrapper(model)

        output_path = tmp_path / "model.onnx"
        wrapper.to_onnx(output_path)

        assert output_path.exists()
        onnx.checker.check_model(onnx.load(str(output_path)))
        assert model.training
