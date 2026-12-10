# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for compiling the RLDX-1 action head (``Rldx1Model.enable_compile``).

CPU-only: ``torch.compile`` is routed to the ``eager`` backend where a real compile would need a C++ toolchain.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from transformers import BatchFeature

from physicalai.export.backends import ExportBackend
from physicalai.export.mixin_policy import ExportablePolicyMixin
from physicalai.policies.rldx1 import model as rldx1_model
from physicalai.policies.rldx1 import policy as rldx1_policy
from physicalai.policies.rldx1.config import Rldx1Config
from physicalai.policies.rldx1.constants import ACTION_PRED, BACKBONE_FEATURES
from physicalai.policies.rldx1.model import Rldx1Model, RLDXActionModel

_SEQ = 5


def _make_action_model() -> RLDXActionModel:
    torch.manual_seed(0)
    return RLDXActionModel(
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=48,
        max_action_dim=4,
        action_horizon=3,
        num_inference_timesteps=3,
        max_num_embodiments=2,
        max_state_dim=4,
        use_vlln=False,
        add_pos_embed=True,
        max_seq_len=16,
        state_dropout_prob=0.0,
        state_additive_noise_scale=0.0,
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
        num_timestep_buckets=1000,
        diffusion_model_cfg={
            "attention_head_dim": 8,
            "num_attention_heads": 4,
            "depth_multi_stream": 2,
            "depth_single_stream": 2,
            "output_dim": 32,
            "dropout": 0.0,
            "action_model_max_seq_len": 64,
        },
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        backbone_trainable_params_fp32=False,
    ).eval()


def _run(head: RLDXActionModel, *, mask: torch.Tensor | None) -> torch.Tensor:
    torch.manual_seed(1)
    backbone = {BACKBONE_FEATURES: torch.randn(1, _SEQ, 48)}
    if mask is not None:
        backbone["backbone_attention_mask"] = mask
    action_input = head.prepare_input({
        "state": torch.randn(1, 1, 4),
        "embodiment_id": torch.zeros(1, dtype=torch.long),
    })
    torch.manual_seed(2)
    return head.get_action(BatchFeature(data=backbone), action_input)[ACTION_PRED]


class TestCompileKwargs:
    """Intel XPU gets a fusion limit; other devices use torch.compile's defaults."""

    def test_options_limit_fusion_on_xpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.xpu, "is_available", lambda: True)
        assert rldx1_model._compile_kwargs() == {"options": {"max_fusion_size": 1}}  # noqa: SLF001

    def test_no_arguments_without_xpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
        assert rldx1_model._compile_kwargs() == {}  # noqa: SLF001

    def test_option_name_exists_in_inductor_config(self) -> None:
        inductor_config = pytest.importorskip("torch._inductor.config")
        # No skip on a missing option: torch.compile raises on unknown options, so XPU users would hit it.
        assert hasattr(inductor_config, "max_fusion_size")


class TestEnableCompile:
    """``enable_compile`` compiles only the action head's ``get_action``."""

    @pytest.mark.parametrize("xpu", [True, False])
    def test_wraps_action_head_get_action(self, monkeypatch: pytest.MonkeyPatch, xpu: bool) -> None:
        monkeypatch.setattr(torch.xpu, "is_available", lambda: xpu)
        calls: list[tuple[str, dict[str, Any]]] = []

        def record(fn: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            calls.append((fn.__name__, kwargs))
            return fn

        monkeypatch.setattr(torch, "compile", record)
        stub = SimpleNamespace(action_model=_make_action_model())
        Rldx1Model.enable_compile(stub)  # type: ignore[arg-type]

        assert calls == [("get_action", rldx1_model._compile_kwargs())]  # noqa: SLF001
        assert not ({"mode", "options"} <= calls[0][1].keys())  # torch.compile rejects both together

    def test_second_call_does_not_wrap_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        head = _make_action_model()
        real_compile = torch.compile
        compiles: list[object] = []

        def compile_eager(fn: Any, **_kwargs: Any) -> Any:  # noqa: ANN401
            compiles.append(fn)
            return real_compile(fn, backend="eager")

        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
        monkeypatch.setattr(torch, "compile", compile_eager)
        stub = SimpleNamespace(action_model=head)
        Rldx1Model.enable_compile(stub)  # type: ignore[arg-type]
        wrapped = head.get_action
        Rldx1Model.enable_compile(stub)  # type: ignore[arg-type]

        assert head.get_action is wrapped
        assert len(compiles) == 1

    @pytest.mark.parametrize("masked", [False, True])
    def test_compiled_head_matches_eager(self, monkeypatch: pytest.MonkeyPatch, masked: bool) -> None:
        """Dynamo traces the head (including the data-dependent mask branch) and returns the eager result."""
        mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool) if masked else None
        head = _make_action_model()
        eager = _run(head, mask=mask)

        real_compile = torch.compile
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
        monkeypatch.setattr(torch, "compile", lambda fn, **_: real_compile(fn, backend="eager"))
        Rldx1Model.enable_compile(SimpleNamespace(action_model=head))  # type: ignore[arg-type]
        assert hasattr(head.get_action, "_torchdynamo_orig_callable")

        torch.testing.assert_close(_run(head, mask=mask), eager, rtol=0, atol=0)

    def test_export_strips_and_restores_the_compiled_head(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Tracing for export must see the plain method, then the compiled one is put back."""

        class _Exporter(ExportablePolicyMixin):
            def __init__(self, model: torch.nn.Module) -> None:
                self.model = model

            @staticmethod
            def get_supported_export_backends() -> list[str | ExportBackend]:
                return [ExportBackend.ONNX]

        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
        head = _make_action_model()
        holder = torch.nn.Module()
        holder.action_model = head
        Rldx1Model.enable_compile(SimpleNamespace(action_model=head))  # type: ignore[arg-type]
        compiled = vars(head)["get_action"]

        with _Exporter(holder)._export_ready_model():  # noqa: SLF001
            assert "get_action" not in vars(head)

        assert vars(head)["get_action"] is compiled


class _FakeRldx1Model:
    """Stands in for ``Rldx1Model`` so the policy hook runs without loading the 8B backbone."""

    instances: list[_FakeRldx1Model] = []  # noqa: RUF012

    def __init__(self, **_: Any) -> None:  # noqa: ANN401
        self.compiled = False
        self.backbone = SimpleNamespace(named_parameters=lambda: [])
        _FakeRldx1Model.instances.append(self)

    def to(self, *_: Any) -> _FakeRldx1Model:  # noqa: ANN401
        return self

    def enable_compile(self) -> None:
        self.compiled = True


class TestPolicyHook:
    """``compile_model`` reaches the model, instead of being ignored with a warning."""

    @pytest.mark.parametrize("compile_model", [True, False])
    def test_initialize_model_enables_compile_only_when_requested(
        self, monkeypatch: pytest.MonkeyPatch, compile_model: bool
    ) -> None:
        _FakeRldx1Model.instances.clear()
        monkeypatch.setattr(rldx1_policy, "Rldx1Model", _FakeRldx1Model)
        monkeypatch.setattr(rldx1_policy, "make_rldx1_transforms", lambda **_: (None, None))
        policy = SimpleNamespace(config=Rldx1Config(), compile_model=compile_model)

        rldx1_policy.Rldx1._initialize_model(policy, {})  # type: ignore[arg-type]  # noqa: SLF001

        assert [m.compiled for m in _FakeRldx1Model.instances] == [compile_model]
