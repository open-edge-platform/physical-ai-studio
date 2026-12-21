# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for RLDX-1.1 checkpoint support: config format v2, slots, padded-action masking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import BatchFeature
from transformers.initialization import no_init_weights

from physicalai.policies.rldx1.components.action_model.ops import RoPEEmbedder1D, SwiGLUFFN
from physicalai.policies.rldx1.components.backbone.graph_safe_text import (
    GraphSafeQwen3VLTextAttention,
    GraphSafeQwen3VLTextModel,
)
from physicalai.policies.rldx1.components.backbone.layer_wrapper import masked_scatter_rows
from physicalai.policies.rldx1.components.backbone.modeling_qwen3_vl import (
    Qwen3VLTextAttention,
    Qwen3VLTextDecoderLayer,
    Qwen3VLVisionRotaryEmbedding,
)
from physicalai.policies.rldx1.components.backbone.motion import MotionModule, STSSTransformation
from physicalai.policies.rldx1.config import Rldx1Config, flatten_rldx_config, motion_overrides
from physicalai.policies.rldx1.constants import ACTION_DIM_MASK, ACTION_PRED, BACKBONE_FEATURES
from physicalai.policies.rldx1.model import RLDXActionModel, check_missing_backbone_keys
from physicalai.policies.rldx1.utils.export import (
    aligned_hidden_widths,
    build_rldx1_token_composer_params,
    f16_safe_vl_rows,
)
from physicalai.policies.rldx1.utils.pretrain import read_num_embodiments, resolve_embodiment_id

_MOTION_V2 = {
    "insert_layer": 9,
    "d_hid": 512,
    "window": [5, 9, 9],
    "ext_chnls": [256],
    "int_chnls": [256, 256, 512],
    "corr_func": "cosine",
    "n_encoders": 1,
    "use_layerscale": False,
    "layerscale_init": 1e-05,
    "use_layernorm": True,
    "use_syncbn": False,
    "injection_point": "vision_encoder",
    "pool_type": "avg",
    "drop": True,
    "gradient_check": False,
}


def _v2_config(**overrides: object) -> dict[str, object]:
    config: dict[str, object] = {
        "format_version": 2,
        "image": {"max_area": 65536, "resize_m": 32, "crop_fraction": None},
        "augmentation": {"rotation_angle": None, "color_jitter": {"brightness": 0.3}},
        "mask_padded_action_dims": True,
        "max_num_embodiments": 8,
        "motion": _MOTION_V2,
        "memory": None,
        "physics": None,
        "action_model_lora": None,
        "backbone_lora": None,
        "video_length": 4,
        "state_dropout_prob": 0.3,
    }
    config.update(overrides)
    return config


class TestFlattenConfig:
    """Format v1 / v2 ``config.json`` parsing."""

    def test_v1_defaults(self) -> None:
        """A 1.0 config keeps 36 slots and no masking."""
        config = Rldx1Config.from_dict(flatten_rldx_config({"video_length": 4, "n_cog_tokens": 64}), strict=False)
        assert config.max_num_embodiments == 36
        assert config.mask_padded_action_dims is False
        assert config.use_motion is False

    def test_v2_fields(self) -> None:
        """Nested v2 blocks resolve to the flat Studio fields."""
        flat = flatten_rldx_config(_v2_config())
        config = Rldx1Config.from_dict(flat, strict=False)
        assert config.max_num_embodiments == 8
        assert config.mask_padded_action_dims is True
        assert config.image_max_area == 65536
        assert config.use_motion is True
        assert config.motion_use_layernorm is True
        assert tuple(config.motion_window) == (5, 9, 9)
        assert tuple(config.motion_int_chnls) == (256, 256, 512)
        assert config.action_model_use_lora is False
        assert config.backbone_use_lora is False
        assert not {"image", "motion", "memory", "physics", "format_version"} & flat.keys()

    def test_v2_motion_off_and_lora(self) -> None:
        """``motion: null`` turns motion off; a LoRA block maps onto prefixed fields."""
        flat = flatten_rldx_config(_v2_config(motion=None, action_model_lora={"rank": 16, "alpha": 32}))
        config = Rldx1Config.from_dict(flat, strict=False)
        assert config.use_motion is False
        assert config.action_model_use_lora is True
        assert config.action_model_lora_rank == 16
        assert config.action_model_lora_alpha == 32

    @pytest.mark.parametrize(
        "overrides",
        [
            {"memory": {"length": 4}},
            {"physics": {"keys": ["tactile"]}},
            {"image": {"max_area": 65536, "resize_m": 32, "crop_fraction": 0.95}},
            {"format_version": 3},
        ],
    )
    def test_v2_unsupported(self, overrides: dict[str, object]) -> None:
        """Unsupported 1.1 features raise instead of loading silently."""
        with pytest.raises(ValueError, match=r"not supported|does not support|format_version"):
            flatten_rldx_config(_v2_config(**overrides))

    def test_v2_bad_block_type(self) -> None:
        """A nested block that is not an object is rejected."""
        with pytest.raises(TypeError, match="motion"):
            flatten_rldx_config(_v2_config(motion=[1, 2]))


class TestMotionOverrides:
    """``use_motion`` requests applied to a base checkpoint."""

    @pytest.mark.parametrize("has_motion", [True, False])
    def test_none_keeps_checkpoint(self, has_motion: bool) -> None:  # noqa: FBT001
        """``None`` leaves the checkpoint's motion setting alone."""
        assert motion_overrides(checkpoint_has_motion=has_motion, use_motion=None) == {}

    def test_enable_on_pt(self) -> None:
        """Turning motion on for a checkpoint without it uses upstream's v2 defaults."""
        flat = flatten_rldx_config(_v2_config(motion=None))
        flat.update(motion_overrides(checkpoint_has_motion=flat["use_motion"], use_motion=True))
        config = Rldx1Config.from_dict(flat, strict=False)
        assert config.use_motion is True
        assert config.motion_use_layernorm is True
        assert config.motion_insert_layer == 9
        assert config.motion_injection_point == "vision_encoder"

    def test_enable_on_motion_checkpoint_is_noop(self) -> None:
        """A checkpoint that already has motion keeps its own block config."""
        assert motion_overrides(checkpoint_has_motion=True, use_motion=True) == {}

    def test_disable_on_motion_checkpoint_raises(self) -> None:
        """Dropping a trained motion block is rejected."""
        with pytest.raises(ValueError, match="use_motion=False"):
            motion_overrides(checkpoint_has_motion=True, use_motion=False)


class TestEmbodimentSlots:
    """Embodiment slot resolution and slot-count probing."""

    def test_json_table_wins(self, tmp_path: Path) -> None:
        """The checkpoint's ``embodiment_id.json`` overrides the 1.0 table."""
        path = tmp_path / "embodiment_id.json"
        path.write_text(json.dumps({"general_embodiment": 0, "new_embodiment": 7, "bridge_orig": 2}))
        assert resolve_embodiment_id(path, "new_embodiment", 8) == 7
        assert resolve_embodiment_id(path, "bridge_orig", 8) == 2

    def test_fallback_table(self) -> None:
        """Without a JSON file the 1.0 slot map is used."""
        assert resolve_embodiment_id(None, "new_embodiment", 36) == 35
        assert resolve_embodiment_id(None, "general_embodiment", 8) == 0

    def test_out_of_range(self) -> None:
        """A 1.0 slot does not fit an 8-slot checkpoint."""
        with pytest.raises(ValueError, match="out of range"):
            resolve_embodiment_id(None, "new_embodiment", 8)

    def test_unknown_tag(self) -> None:
        """Unknown tags raise."""
        with pytest.raises(KeyError):
            resolve_embodiment_id(None, "no_such_robot", 8)

    def test_bad_json(self, tmp_path: Path) -> None:
        """Non-integer slots are rejected."""
        path = tmp_path / "embodiment_id.json"
        path.write_text(json.dumps({"general_embodiment": "0"}))
        with pytest.raises(TypeError):
            resolve_embodiment_id(path, "general_embodiment", 8)

    def test_read_num_embodiments(self, tmp_path: Path) -> None:
        """The slot count is read from the action decoder weight header."""
        save_file({"other": torch.zeros(1)}, str(tmp_path / "a.safetensors"))
        save_file({"action_model.action_decoder.layer1.W": torch.zeros(8, 4, 4)}, str(tmp_path / "b.safetensors"))
        shards = sorted(tmp_path.glob("*.safetensors"))
        assert read_num_embodiments(shards) == 8
        assert read_num_embodiments(shards[:1]) is None


_ACTION_DIM = 6
_ENV_ACTION_DIM = 4
_HORIZON = 3


def _make_action_model(*, mask_padded_action_dims: bool) -> RLDXActionModel:
    torch.manual_seed(0)
    return RLDXActionModel(
        hidden_size=32,
        input_embedding_dim=32,
        backbone_embedding_dim=48,
        max_action_dim=_ACTION_DIM,
        action_horizon=_HORIZON,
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
            "depth_multi_stream": 1,
            "depth_single_stream": 1,
            "output_dim": 32,
            "dropout": 0.0,
            "action_model_max_seq_len": 64,
        },
        tune_projector=True,
        tune_diffusion_model=True,
        tune_vlln=True,
        backbone_trainable_params_fp32=False,
        gradient_checkpointing=False,
        mask_padded_action_dims=mask_padded_action_dims,
    )


def _dim_mask(batch_size: int = 2) -> torch.Tensor:
    mask = torch.zeros(batch_size, _HORIZON, _ACTION_DIM)
    mask[..., :_ENV_ACTION_DIM] = 1
    return mask


def _inputs(*, with_mask: bool, with_action: bool = False) -> tuple[BatchFeature, BatchFeature]:
    torch.manual_seed(1)
    backbone = BatchFeature(data={BACKBONE_FEATURES: torch.randn(2, 5, 48)})
    data: dict[str, torch.Tensor] = {"state": torch.randn(2, 1, 4), "embodiment_id": torch.zeros(2, dtype=torch.long)}
    if with_mask:
        data[ACTION_DIM_MASK] = _dim_mask()
    if with_action:
        data["action"] = torch.randn(2, _HORIZON, _ACTION_DIM) * _dim_mask()
        data["action_mask"] = torch.ones(2, _HORIZON, _ACTION_DIM)
    return backbone, BatchFeature(data=data)


class TestPaddedActionMasking:
    """``mask_padded_action_dims`` in flow-matching inference and training."""

    def test_inference_zeroes_padded_dims_every_step(self) -> None:
        """Padded dims stay exactly 0 in every encoder input and in the output."""
        model = _make_action_model(mask_padded_action_dims=True).eval()
        encoder_inputs: list[torch.Tensor] = []
        model.action_encoder.register_forward_hook(lambda _m, args, _o: encoder_inputs.append(args[0].clone()))
        backbone, action_input = _inputs(with_mask=True)
        actions = model.get_action(backbone, action_input)[ACTION_PRED]

        assert len(encoder_inputs) == 3
        for tensor in [*encoder_inputs, actions]:
            assert torch.count_nonzero(tensor[..., _ENV_ACTION_DIM:]) == 0
        assert torch.count_nonzero(actions[..., :_ENV_ACTION_DIM]) > 0

    def test_inference_unmasked_by_default(self) -> None:
        """Without the flag padded dims are denoised as before (1.0 numerics)."""
        model = _make_action_model(mask_padded_action_dims=False).eval()
        backbone, action_input = _inputs(with_mask=True)
        actions = model.get_action(backbone, action_input)[ACTION_PRED]
        assert torch.count_nonzero(actions[..., _ENV_ACTION_DIM:]) > 0

    def test_missing_mask_raises(self) -> None:
        """Masking on without an ``action_dim_mask`` input is an error."""
        model = _make_action_model(mask_padded_action_dims=True).eval()
        backbone, action_input = _inputs(with_mask=False)
        with pytest.raises(ValueError, match=ACTION_DIM_MASK):
            model.get_action(backbone, action_input)

    def test_training_masks_noisy_trajectory(self) -> None:
        """Training noise is masked, so the noisy trajectory and target velocity are 0 on padded dims."""
        model = _make_action_model(mask_padded_action_dims=True).train()
        encoder_inputs: list[torch.Tensor] = []
        model.action_encoder.register_forward_hook(lambda _m, args, _o: encoder_inputs.append(args[0].clone()))
        backbone, action_input = _inputs(with_mask=True, with_action=True)
        out = model(backbone, action_input)

        assert torch.isfinite(out["loss"])
        assert torch.count_nonzero(encoder_inputs[0][..., _ENV_ACTION_DIM:]) == 0


class TestFp32RopeBuffers:
    """RoPE tables survive a bf16 cast unrounded (upstream parity needs exact positions)."""

    def test_bf16_cast_keeps_rope_tables_exact(self) -> None:
        """Vision and MSAT RoPE buffers stay fp32 and bit-identical after ``.to(bfloat16)``."""
        rope_modules = [Qwen3VLVisionRotaryEmbedding(36), RoPEEmbedder1D(64, [16, 48])]
        before = [{n: b.clone() for n, b in m.named_buffers()} for m in rope_modules]
        for module, expected in zip(rope_modules, before, strict=True):
            module.to(torch.bfloat16)
            for name, buf in module.named_buffers():
                assert buf.dtype == torch.float32
                assert torch.equal(buf, expected[name])


def _diagonal_global_to_local(corr_g: torch.Tensor, max_d: int, pad_value: float) -> torch.Tensor:
    """Upstream 1.0 ``torch.diagonal`` reference for ``_convert_global_to_local``."""
    offsets = range(-max_d, max_d + 1)

    def pad(i: int) -> tuple[int, int]:
        return (-i, 0) if i < 0 else (0, i)

    corr = torch.stack(
        [torch.nn.functional.pad(torch.diagonal(corr_g, i, 1, 3), pad(i), value=pad_value) for i in offsets], -1
    )
    corr = torch.stack(
        [torch.nn.functional.pad(torch.diagonal(corr, i, 1, 2), pad(i), value=pad_value) for i in offsets], -1
    )
    return corr.transpose(2, 3).contiguous()


class TestMotionExport:
    """Motion module changes needed for OpenVINO export."""

    @pytest.mark.parametrize("corr_func", ["cosine", "dotproduct_softmax"])
    @pytest.mark.parametrize("hw", [(8, 8), (6, 10)])
    def test_gather_matches_diagonal(self, corr_func: str, hw: tuple[int, int]) -> None:
        """The index gather equals the diagonal version bit for bit."""
        transform = STSSTransformation(window=(5, 9, 9), corr_func=corr_func)
        corr_g = torch.randn(2, *hw, *hw)
        expected = _diagonal_global_to_local(corr_g, 4, transform.pad_value)
        assert torch.equal(transform._convert_global_to_local(corr_g), expected)  # noqa: SLF001

    def test_trace_has_no_diagonal(self) -> None:
        """The traced correlation has no ``aten::diagonal`` (OpenVINO cannot convert it)."""
        transform = STSSTransformation(window=(3, 5, 5))

        def to_local(corr_g: torch.Tensor) -> torch.Tensor:
            return transform._convert_global_to_local(corr_g)  # noqa: SLF001

        traced = torch.jit.trace(to_local, torch.randn(1, 6, 6, 6, 6))
        assert "aten::diagonal" not in str(traced.graph)

    def test_int_grid_matches_tensor_grid(self) -> None:
        """A list of int ``(t, h, w)`` grids gives the same result as the tensor grid."""
        torch.manual_seed(0)
        module = MotionModule(
            d_in=16, d_hid=8, d_out=16, window=(3, 3, 3), ext_chnls=(8,), int_chnls=(8, 8, 8), use_layernorm=True
        ).eval()
        x = torch.randn(2 * 3 * 4 * 4, 16)
        with torch.no_grad():
            from_tensor = module(x, torch.tensor([[3, 4, 4]] * 2))
            from_ints = module(x, [(3, 4, 4)] * 2)
        assert torch.equal(from_tensor, from_ints)
        with pytest.raises(ValueError, match="equal"):
            module(x, [(3, 4, 4), (3, 2, 8)])


class TestFreshMotionInit:
    """A motion block built under ``no_init_weights`` and missing from the checkpoint."""

    @pytest.mark.parametrize("use_layernorm", [True, False])
    def test_initialize_weights_resets_norms(self, use_layernorm: bool) -> None:  # noqa: FBT001
        """``initialize_weights`` overwrites norm params and running stats left uninitialized."""
        with no_init_weights():
            module = MotionModule(
                d_in=16,
                d_hid=8,
                d_out=16,
                window=(3, 3, 3),
                ext_chnls=(8,),
                int_chnls=(8, 8, 8),
                use_layernorm=use_layernorm,
            )
        norm = module.stss_encoders[0].stss_extraction.conv0[1]
        for tensor in (norm.weight, norm.bias, getattr(norm, "running_var", None)):
            if tensor is not None:
                tensor.data.fill_(float("nan"))

        module.initialize_weights()

        assert torch.equal(norm.weight, torch.ones_like(norm.weight))
        assert torch.equal(norm.bias, torch.zeros_like(norm.bias))
        if not use_layernorm:
            assert torch.equal(norm.running_var, torch.ones_like(norm.running_var))
        out = module(torch.randn(2 * 3 * 4 * 4, 16), [(3, 4, 4)] * 2)
        assert torch.isfinite(out).all()

    def test_missing_backbone_keys(self) -> None:
        """Only fresh motion and LoRA keys may be missing from the no-init backbone."""
        check_missing_backbone_keys(
            [
                "backbone.qwen_model.model.visual.motion_block.stss_encoders.0.ln_pre.weight",
                "backbone.qwen_model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
                "action_model.mask_token",
            ],
        )
        with pytest.raises(ValueError, match="uninitialized"):
            check_missing_backbone_keys(["backbone.qwen_model.model.visual.blocks.0.norm1.weight"])


class TestF16SafeVlRows:
    """VL-row rescale of the MSAT single-stream residual stream."""

    def test_rescale_is_exact_and_restored(self) -> None:
        """Actions are unchanged, VL rows shrink by the scale and weights are restored."""
        model = _make_action_model(mask_padded_action_dims=True).eval()
        msat = model.model
        backbone, action_input = _inputs(with_mask=True)
        n_vl = backbone[BACKBONE_FEATURES].shape[1]
        weight = msat.vl_proj_to_sa.weight.clone()
        vl_peaks: list[float] = []
        msat.single_blocks[0].register_forward_hook(
            lambda _m, _a, out: vl_peaks.append(out[:, :n_vl].abs().max().item()),
        )

        torch.manual_seed(2)
        expected = model.get_action(backbone, action_input)[ACTION_PRED]
        with f16_safe_vl_rows(msat, scale=1 / 64):
            torch.manual_seed(2)
            scaled = model.get_action(backbone, action_input)[ACTION_PRED]

        # Not bit-exact: the pre-norm eps acts as eps / scale**2 on the VL rows.
        torch.testing.assert_close(scaled, expected, atol=1e-4, rtol=1e-3)
        half = len(vl_peaks) // 2
        assert vl_peaks[half] == pytest.approx(vl_peaks[0] / 64, rel=1e-3)
        assert torch.equal(msat.vl_proj_to_sa.weight, weight)
        assert msat.vl_row_scale == 1.0

    def test_traced_row_scale_covers_vl_rows_only(self) -> None:
        """Under tracing the scaled rows are exactly the VL rows, not the time token too."""
        model = _make_action_model(mask_padded_action_dims=True).eval()
        backbone, action_input = _inputs(with_mask=True)
        feats, state, mask = backbone[BACKBONE_FEATURES], action_input["state"], action_input[ACTION_DIM_MASK]
        row_scales: list[torch.Tensor] = []
        model.model.single_blocks[0].register_forward_pre_hook(
            lambda _m, _a, kw: row_scales.append(kw["row_scale"].clone()),
            with_kwargs=True,
        )

        class Wrapper(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = model

            def forward(self, feats: torch.Tensor, state: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                data = {"state": state, "embodiment_id": torch.zeros(2, dtype=torch.long), ACTION_DIM_MASK: mask}
                return self.model.get_action(BatchFeature(data={BACKBONE_FEATURES: feats}), BatchFeature(data=data))[
                    ACTION_PRED
                ]

        with torch.no_grad(), f16_safe_vl_rows(model.model, scale=0.5):
            torch.jit.trace(Wrapper(), (feats, state, mask), check_trace=False)
        n_vl = feats.shape[1]
        assert torch.all(row_scales[0][:n_vl] == 0.5)
        assert torch.all(row_scales[0][n_vl:] == 1.0)


class TestTokenComposerParams:
    """Chat-template ids baked into the runtime manifest."""

    def test_prefix_and_suffix_end_with_a_newline(self) -> None:
        """The template uses a real newline (Qwen id 198), not a literal backslash-n (id 1699)."""
        seen: list[str] = []

        class Tokenizer:
            def __call__(self, text: str, *, add_special_tokens: bool) -> dict[str, list[int]]:  # noqa: ARG002
                seen.append(text)
                return {"input_ids": [0]}

            def convert_tokens_to_ids(self, token: str) -> int:  # noqa: ARG002, PLR6301
                return 1

        build_rldx1_token_composer_params(
            tokenizer=Tokenizer(),
            image_resolution=(256, 256),
            num_views=1,
            num_frames=1,
            max_token_len=64,
        )
        assert seen == ["<|im_start|>user\n", "<|im_end|>\n"]


class TestAlignedHiddenWidths:
    """Export-time zero padding of MLP hidden widths."""

    def test_padding_is_exact_and_restored(self) -> None:
        """SwiGLU widths become multiples of the alignment, actions are unchanged, shapes are restored."""
        model = _make_action_model(mask_padded_action_dims=True).eval()
        backbone, action_input = _inputs(with_mask=True)
        mlps = [m for m in model.modules() if isinstance(m, SwiGLUFFN)]
        before = {id(m): (m.w12.weight.shape, m.w3.weight.shape) for m in mlps}
        assert any(m.w3.in_features % 16 for m in mlps)

        torch.manual_seed(3)
        expected = model.get_action(backbone, action_input)[ACTION_PRED]
        with aligned_hidden_widths(model, alignment=16):
            assert all(m.w3.in_features % 16 == 0 and m.w3.weight.shape[1] == m.w3.in_features for m in mlps)
            assert all(m.w12.weight.shape[0] == 2 * m.w3.in_features for m in mlps)
            torch.manual_seed(3)
            padded = model.get_action(backbone, action_input)[ACTION_PRED]

        torch.testing.assert_close(padded, expected, atol=1e-6, rtol=1e-6)
        assert {id(m): (m.w12.weight.shape, m.w3.weight.shape) for m in mlps} == before


class TestMaskedScatterRows:
    """Static-shape replacement for ``masked_scatter`` in the image-token scatter."""

    def test_matches_masked_scatter(self) -> None:
        """Selected rows take the source rows in order; the others are untouched."""
        torch.manual_seed(0)
        destination = torch.randn(2, 7, 4)
        row_mask = torch.rand(2, 7) > 0.5
        source = torch.randn(int(row_mask.sum()), 4)
        expected = destination.masked_scatter(row_mask[..., None].expand_as(destination), source)
        assert torch.equal(masked_scatter_rows(destination, row_mask, source), expected)

    def test_trace_has_no_nonzero(self) -> None:
        """The traced scatter has no data-dependent ``nonzero`` / ``masked_scatter``."""
        traced = torch.jit.trace(
            masked_scatter_rows,
            (torch.randn(1, 6, 4), torch.tensor([[False, True, True, False, True, False]]), torch.randn(3, 4)),
        )
        graph = str(traced.graph)
        assert "aten::nonzero" not in graph
        assert "aten::masked_scatter" not in graph


def _tiny_text_config() -> object:
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    config = Qwen3VLTextConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = "sdpa"  # noqa: SLF001
    return config


class TestGraphSafeTextAttention:
    """Text attention rewritten as one 4D SDPA (OpenVINO GPU fuses only that form)."""

    def test_matches_eager_with_left_padding(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Same output as the eager GQA attention; every SDPA input is 4D with all query heads."""
        torch.manual_seed(0)
        attn = Qwen3VLTextAttention(_tiny_text_config(), layer_idx=0).eval()
        hidden = torch.randn(2, 6, 32)
        cos, sin = torch.randn(2, 6, 8), torch.randn(2, 6, 8)
        pad = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
        mask = GraphSafeQwen3VLTextModel._causal_pad_mask(pad, torch.float32, hidden.device)  # noqa: SLF001

        calls: list[tuple[torch.Size, torch.Size, object]] = []
        sdpa = torch.nn.functional.scaled_dot_product_attention

        def recording_sdpa(q: torch.Tensor, k: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            calls.append((q.shape, k.shape, kwargs.get("enable_gqa", False)))
            return sdpa(q, k, *args, **kwargs)

        with torch.no_grad():
            expected, _ = attn(hidden, position_embeddings=(cos, sin), attention_mask=mask)
            monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
            actual, weights = GraphSafeQwen3VLTextAttention(attn)(hidden, (cos, sin), attention_mask=mask)

        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert weights is None
        assert calls == [(torch.Size([2, 4, 6, 8]), torch.Size([2, 4, 6, 8]), False)]

    def test_gqa_sdpa_keeps_kv_heads(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With gqa_sdpa the KV heads stay unexpanded and enable_gqa gives the same output."""
        torch.manual_seed(0)
        attn = Qwen3VLTextAttention(_tiny_text_config(), layer_idx=0).eval()
        hidden = torch.randn(2, 6, 32)
        cos, sin = torch.randn(2, 6, 8), torch.randn(2, 6, 8)
        pad = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
        mask = GraphSafeQwen3VLTextModel._causal_pad_mask(pad, torch.float32, hidden.device)  # noqa: SLF001

        calls: list[tuple[torch.Size, object]] = []
        sdpa = torch.nn.functional.scaled_dot_product_attention

        def recording_sdpa(q: torch.Tensor, k: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            calls.append((k.shape, kwargs.get("enable_gqa", False)))
            return sdpa(q, k, *args, **kwargs)

        graph_safe = GraphSafeQwen3VLTextAttention(attn)
        graph_safe.gqa_sdpa = True
        with torch.no_grad():
            expected, _ = attn(hidden, position_embeddings=(cos, sin), attention_mask=mask)
            monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
            actual, _ = graph_safe(hidden, (cos, sin), attention_mask=mask)

        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        assert calls == [(torch.Size([2, 2, 6, 8]), True)]

    def test_text_model_swaps_and_restores(self) -> None:
        """The graph-safe text model swaps every layer's attention and restore() undoes it."""
        layer = Qwen3VLTextDecoderLayer(_tiny_text_config(), layer_idx=0)
        text_model = torch.nn.Module()
        text_model.layers = torch.nn.ModuleList([layer])
        original = layer.self_attn

        gs = GraphSafeQwen3VLTextModel(text_model, torch.zeros(1, 6, dtype=torch.long))
        assert isinstance(layer.self_attn, GraphSafeQwen3VLTextAttention)
        gs.restore()
        assert layer.self_attn is original
