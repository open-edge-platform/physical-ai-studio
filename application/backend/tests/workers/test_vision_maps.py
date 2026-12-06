# Toy nn.Module fakes are reached into dynamically; nn.Module.__getattr__ types them as Tensor | Module.
# mypy: disable-error-code="index,union-attr,operator,assignment"
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch

import numpy as np
import openvino as ov
import pytest
import torch
from torch import nn

from runtime_session.store import ImageSpec
from schemas.runtime_session import VisionMapOptions
from workers.model_worker import Inference, InferRequest
from workers.vision_maps import (
    SdpaPolicyProbe,
    VisionMaps,
    attach,
    capabilities_of,
    hook_torch,
    probe_for,
    tap_openvino,
)

if TYPE_CHECKING:
    from pathlib import Path

CAMERAS = {"top": ImageSpec(30, 40), "wrist": ImageSpec(40, 40)}
ACTIVATION = VisionMapOptions(source="activation")


class _Policy(nn.Module):
    """Encodes each camera with its ``backbone``, as ACT does."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 8, 4, stride=4), nn.ReLU())

    def forward(self, top: torch.Tensor, wrist: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.backbone(top).mean(), self.backbone(wrist).mean()])


def test_torch_and_openvino_exports_show_the_same_letterboxed_maps(tmp_path: Path) -> None:
    policy = _Policy().eval()
    images = (torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32))
    images[0][..., 20:24, 4:8] = 10  # a bright spot in the top camera's 8x8 map, at row 5, column 1

    xml = tmp_path / "policy.xml"
    ov.save_model(ov.convert_model(policy, example_input=images), xml)
    hooked = VisionMaps()
    assert hook_torch(policy, hooked)
    with torch.no_grad():
        policy(*images)
    torch_maps = hooked.drain(CAMERAS, ACTIVATION).vision_maps

    adapter = SimpleNamespace(device="CPU", config={}, compiled_model=None)
    tapped = VisionMaps()
    assert tap_openvino(adapter, xml, tapped.outputs.extend)
    adapter.compiled_model([image.numpy() for image in images])
    openvino_maps = tapped.drain(CAMERAS, ACTIVATION).vision_maps
    adapter.compiled_model([image.numpy() for image in images])
    assert tapped.drain(CAMERAS, ACTIVATION).vision_maps.keys() == CAMERAS.keys()

    # The 4:3 frame covers the middle 6 of the square map's 8 rows.
    assert {camera: np.asarray(grid).shape for camera, grid in torch_maps.items()} == {"top": (6, 8), "wrist": (8, 8)}
    assert np.unravel_index(np.asarray(torch_maps["top"]).argmax(), (6, 8)) == (4, 1)
    for camera, grid in torch_maps.items():
        np.testing.assert_allclose(openvino_maps[camera], grid, atol=2e-2)  # CPUs with AMX run bf16


def test_square_patch_tokens_make_a_map_and_a_model_without_a_tap_has_none() -> None:
    maps = VisionMaps()
    maps.outputs.append(np.random.default_rng(0).random((2, 16, 8)))
    drained = maps.drain(CAMERAS, ACTIVATION).vision_maps
    assert {camera: np.asarray(grid).shape for camera, grid in drained.items()} == {
        "top": (3, 4),
        "wrist": (4, 4),
    }
    assert not hook_torch(nn.Linear(2, 2), maps)


def test_capture_is_not_installed_until_requested_and_does_not_rehook_on_layer_or_head_changes() -> None:
    model = Mock()
    model.predict_action_chunk.return_value = np.zeros((2, 1))
    inference = Inference(model, Mock(), {}, policy_name="pi05", backend="torch")
    maps = VisionMaps(probe=probe_for("pi05"))
    remove = Mock()
    maps.cleanup.callback(remove)
    off = InferRequest(state=[0.0])
    attn_a = InferRequest(state=[0.0], vision_maps=VisionMapOptions(source="attention", layers=[10, 12], head="auto"))
    attn_b = InferRequest(state=[0.0], vision_maps=VisionMapOptions(source="attention", layers=[14, 16], head=2))

    with patch("workers.model_worker.attach", return_value=maps) as attach:
        assert inference.infer(off).actions == [[0.0], [0.0]]
        attach.assert_not_called()
        inference.infer(attn_a)
        # Tweaking layers/head must NOT tear down and re-attach hooks.
        inference.infer(attn_b)
        attach.assert_called_once_with(model, attention=True, policy_name="pi05")
        inference.infer(off)
        remove.assert_called_once_with()


def _expert_attention(probe_name: str = "pi05") -> VisionMaps:
    """Two 4x4 cameras then 3 text keys; layer 1 head 0 focuses cleanly around (1, 2), head 1 spreads thin."""
    maps = VisionMaps(probe=probe_for(probe_name))
    maps.outputs.append(np.ones((2, 16, 8)))
    weights = np.full((2, 2, 35), 0.005, dtype=np.float32)
    # Coherent 2x2 patch blob centered on (1, 2) in layer 1 head 0.
    for r, c, val in [(1, 2, 0.5), (1, 1, 0.15), (2, 2, 0.15), (0, 2, 0.1)]:
        weights[1, 0, r * 4 + c] = val
    maps.attention = {layer: weights[layer][np.newaxis] for layer in (0, 1)}
    return maps


@pytest.mark.parametrize(
    ("options", "peak"),
    [
        (VisionMapOptions(layers=[1, 1], head=0), (1, 2)),
        (VisionMapOptions(layers=[0, 1], head="auto"), (1, 2)),
        (VisionMapOptions(layers=[0, 0], head="mean"), None),  # flat: nothing stands out
        (VisionMapOptions(layers=[5, 9], head=9), (1, 2)),  # out of range: all layers, mean of heads
    ],
)
def test_attention_maps_follow_the_chosen_layers_and_head(options: VisionMapOptions, peak: tuple | None) -> None:
    square = {"top": ImageSpec(40, 40), "wrist": ImageSpec(40, 40)}
    snapshot = _expert_attention().drain(square, options)
    top = np.asarray(snapshot.vision_maps["top"])
    assert top.shape == (4, 4)
    if peak is None:
        assert not top.any()
    else:
        assert np.unravel_index(top.argmax(), top.shape) == peak
    if options.head == "auto":
        assert snapshot.selected_heads["top"].layer == 1
        assert snapshot.selected_heads["top"].head == 0


def test_auto_head_rejects_single_patch_sink_in_favor_of_coherent_blob() -> None:
    maps = VisionMaps(probe=probe_for("pi05"))
    maps.outputs.append(np.ones((1, 64, 8)))  # 8x8 grid
    weights = np.full((1, 2, 64), 0.0005, dtype=np.float32)
    # Head 0: lone single-patch attention sink (0.45 mass in 1 pixel).
    weights[0, 0, 0] = 0.45
    # Head 1: coherent 3x3 object blob around (4, 4) with similar mass (0.48 spread over 9 patches).
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            weights[0, 1, (4 + dr) * 8 + (4 + dc)] = 0.053
    maps.attention = {0: weights[0][np.newaxis]}
    snapshot = maps.drain({"top": ImageSpec(40, 40)}, VisionMapOptions(layers=[0, 0], head="auto"))
    assert snapshot.selected_heads["top"].head == 1


def test_pi05_modality_shares_and_prompt_word_attention_split_task_from_state() -> None:
    class _FakeTokenizer:
        all_special_ids = [0]

        def __init__(self) -> None:
            self._vocab = {
                0: "<bos>",
                1: "▁Task",
                2: ":",
                3: "▁pick",
                4: "▁red",
                5: "▁cup",
                6: ",",
                7: "▁State",
                8: ":",
                9: "▁120",
                10: "▁84",
                11: ";",
                12: "Action",
            }

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [self._vocab[i] for i in ids]

        def decode(self, ids: list[int]) -> str:
            return "".join(self._vocab[i].replace("▁", " ") for i in ids)

        def __call__(self, _text: str, **_kwargs: object) -> dict[str, object]:
            # Force fallback token scan in _split_pi05_prompt_spans.
            return {}

    maps = VisionMaps(probe=probe_for("pi05"))
    maps.outputs.append(np.ones((2, 4, 8)))  # two 2x2 cameras -> 8 image tokens
    maps.data.text.raw_text = "Task: pick red cup, State: 120 84;\nAction: "
    maps.data.text.token_ids = list(range(13))
    maps.data.text.mask = [True] * 13
    maps.data.text.tokenizer = _FakeTokenizer()

    # Total keys = 8 (cams) + 13 (prompt) + 4 (action self) = 25
    w = np.zeros((1, 2, 25), dtype=np.float32)
    w[:, :, 0:4] = 0.10  # top camera = 0.40
    w[:, :, 4:8] = 0.05  # wrist camera = 0.20
    w[:, :, 4 + 4 + 3] = 0.02  # "pick"
    w[:, :, 4 + 4 + 4] = 0.12  # "red" (peak word)
    w[:, :, 4 + 4 + 5] = 0.06  # "cup"
    w[:, :, 4 + 4 + 9] = 0.10  # state bin 1
    w[:, :, 4 + 4 + 10] = 0.10  # state bin 2
    w[:, :, 21:25] = 0.05  # action self = 0.20
    maps.attention = {0: w}

    cams = {"top": ImageSpec(40, 40), "wrist": ImageSpec(40, 40)}
    snap = maps.drain(cams, VisionMapOptions(layers=[0, 0], head="mean", include_self=False, include_head_gallery=True))
    assert pytest.approx(sum(snap.modality_shares.values()), abs=1e-2) == 1.0
    assert snap.modality_shares["camera:top"] > snap.modality_shares["camera:wrist"]
    assert snap.modality_shares["state"] > 0.15
    assert snap.modality_shares["prompt"] > 0.15
    assert "actions" not in snap.modality_shares
    words = {t.text: t.weight for t in snap.token_attention}
    assert words["red"] == 1.0
    assert words["cup"] > words["pick"]
    assert "Task" not in words
    assert len(snap.head_gallery["top"]) == 2


def test_act_probe_captures_cross_attention_and_state_vs_camera_shares() -> None:
    class _ActMock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(robot_state_feature=True, env_state_feature=None)
            self.backbone = nn.Conv2d(3, 4, 4, stride=4)
            layer = nn.Module()
            layer.multihead_attn = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=False)
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList([layer])

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            feat = self.backbone(img)  # (1, 4, 2, 2) -> 4 image tokens
            src = torch.randn(6, 1, 8)  # [latent, state, 4 img tokens]
            tgt = torch.randn(3, 1, 8)
            out, _ = self.decoder.layers[0].multihead_attn(tgt, src, src)
            return out + feat.mean()

    policy = _ActMock().eval()
    model = SimpleNamespace(policy_name="act", adapter=SimpleNamespace(_policy=policy))
    caps = capabilities_of(model, policy_name="act", backend="torch", has_images=True)
    assert caps.sources == ["attention", "activation"]
    assert caps.num_layers == 1
    assert caps.num_heads == 2
    assert caps.supports_modality is True

    maps = VisionMaps()
    assert hook_torch(policy, maps, attention=True, policy_name="act")
    with torch.no_grad():
        policy(torch.randn(1, 3, 8, 8))
    snap = maps.drain({"top": ImageSpec(40, 40)}, VisionMapOptions(source="attention", layers=[0, 0], head="auto"))
    assert np.asarray(snap.vision_maps["top"]).shape == (2, 2)
    assert "state" in snap.modality_shares
    assert "camera:top" in snap.modality_shares


def test_sdpa_probe_captures_attention_from_scaled_dot_product_attention() -> None:
    class _SdpaBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 2

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    class _Xr0Mock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.post_layernorm = nn.Identity()
            self.dit = nn.Module()
            layer = nn.Module()
            layer.post_layernorm = nn.Identity()  # must NOT be mistaken for vision encoder!
            layer.attn = _SdpaBlock()
            self.dit.layers = nn.ModuleList([layer])

        def forward(self, patches: torch.Tensor) -> torch.Tensor:
            _ = self.vision_model.post_layernorm(patches)
            _ = self.dit.layers[0].post_layernorm(torch.ones(1, 2, 4))
            q = torch.randn(1, 2, 3, 4)
            k = torch.randn(1, 2, 4, 4)
            v = torch.randn(1, 2, 4, 4)
            return self.dit.layers[0].attn(q, k, v)

    policy = _Xr0Mock().eval()
    probe = SdpaPolicyProbe("sdpa_test", re.compile(r"dit\..*layers\.(\d+)\.attn$"))
    model = SimpleNamespace(policy_name="sdpa_test", adapter=SimpleNamespace(_policy=policy))
    caps = probe.capabilities(model, "torch", has_images=True)
    assert caps.sources == ["attention", "activation"]
    assert caps.num_layers == 1
    assert caps.num_heads == 2

    maps = VisionMaps(probe=probe)
    assert probe.attach_torch(model, policy, maps.data, maps.cleanup, attention=True)
    with torch.no_grad():
        policy(torch.ones(1, 4, 4))
    # Only the vision post_layernorm (4 patches) was captured, not dit.layers.0.post_layernorm.
    assert len(maps.outputs) == 1
    snap = maps.drain({"top": ImageSpec(40, 40)}, VisionMapOptions(source="attention", layers=[0, 0], head="auto"))
    assert np.asarray(snap.vision_maps["top"]).shape == (2, 2)
    maps.cleanup.close()

    # XR0 and MolmoAct2 must not advertise unsupported attention capture via probe_for.
    for unsupported in ("xr0", "molmoact2"):
        assert (
            "attention" not in capabilities_of(model, policy_name=unsupported, backend="torch", has_images=True).sources
        )


def test_nothing_is_kept_between_inferences_without_options() -> None:
    maps = _expert_attention()
    snap = maps.drain(CAMERAS, None)
    assert not snap.vision_maps
    assert not maps.outputs
    assert not maps.attention


def test_torch_hooks_collect_the_action_experts_attention() -> None:
    class _Attention(nn.Module):
        num_heads = 2

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            return x, torch.ones(1, 2, 3, 4)

    policy = nn.Module()
    policy.post_layernorm = nn.Identity()
    policy.gemma_expert = nn.Module()
    policy.gemma_expert.model = nn.Module()
    policy.gemma_expert.model.layers = nn.ModuleList([nn.Module()])
    policy.gemma_expert.model.layers[0].self_attn = _Attention()
    maps = VisionMaps()
    assert hook_torch(policy, maps)
    policy.gemma_expert.model.layers[0].self_attn(torch.zeros(1))
    assert maps.attention[0].shape == (1, 2, 4)


def test_real_act_torch_and_openvino_exports_match_attention_and_modality_shares(tmp_path: Path) -> None:
    from physicalai.inference import InferenceModel
    from physicalai.policies.act import ACT

    stats = {
        "state": {"name": "state", "type": "STATE", "shape": (6,), "mean": [0.0] * 6, "std": [1.0] * 6},
        "action": {"name": "action", "type": "ACTION", "shape": (6,), "mean": [0.0] * 6, "std": [1.0] * 6},
        "images.top": {
            "name": "images.top",
            "type": "VISUAL",
            "shape": (3, 128, 128),
            "mean": [[[0.5]], [[0.5]], [[0.5]]],
            "std": [[[0.5]], [[0.5]], [[0.5]]],
        },
    }
    policy = ACT(
        dataset_stats=stats,
        pretrained_backbone_weights=None,
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=2,
        chunk_size=5,
        n_action_steps=5,
    ).eval()
    pt_dir = tmp_path / "torch"
    ov_dir = tmp_path / "openvino"
    policy.export(pt_dir, backend="torch")
    policy.export(ov_dir, backend="openvino")

    img = np.random.default_rng(0).random((1, 3, 128, 128), dtype=np.float32)
    cameras = {"top": ImageSpec(128, 128)}
    opts = VisionMapOptions(source="attention", layers=[0, 1], head="auto", include_head_gallery=True)

    snaps = {}
    for backend, path, device in [("torch", pt_dir, "cpu"), ("openvino", ov_dir, "CPU")]:
        model = InferenceModel(path, backend=backend, device=device)
        caps = capabilities_of(model, policy_name="act", backend=backend, has_images=True)
        assert caps.sources == ["attention", "activation"]
        assert caps.num_layers == 2
        assert caps.num_heads == 4
        assert caps.supports_modality is True
        assert caps.supports_live_toggle is (backend == "torch")

        vm = attach(model, attention=True, policy_name="act")
        assert vm is not None
        img_key = "images" if any(f.name == "images" for f in model.input_features) else "images.top"
        model.predict_action_chunk({"state": np.zeros((1, 6), dtype=np.float32), img_key: img})
        snaps[backend] = vm.drain(cameras, opts)
        vm.cleanup.close()

    t_head = snaps["torch"].selected_heads["top"]
    o_head = snaps["openvino"].selected_heads["top"]
    assert (t_head.layer, t_head.head) == (o_head.layer, o_head.head)
    assert pytest.approx(t_head.score, abs=1e-3) == o_head.score
    assert pytest.approx(snaps["torch"].modality_shares, abs=1e-2) == snaps["openvino"].modality_shares
    np.testing.assert_allclose(snaps["torch"].vision_maps["top"], snaps["openvino"].vision_maps["top"], atol=5e-2)


def test_openvino_sdpa_graph_exposes_attention_and_modality(tmp_path: Path) -> None:
    class _SdpaOv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.post_layernorm = nn.LayerNorm(4)
            self.q_proj = nn.Linear(4, 8)
            self.k_proj = nn.Linear(4, 8)
            self.v_proj = nn.Linear(4, 8)

        def forward(self, patches: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
            p = self.vision_model.post_layernorm(patches)
            q = self.q_proj(actions).view(1, 2, 2, 4).transpose(1, 2)
            k = self.k_proj(p).view(1, 4, 2, 4).transpose(1, 2)
            v = self.v_proj(p).view(1, 4, 2, 4).transpose(1, 2)
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    sdpa_xml = tmp_path / "xr0.xml"
    p_in, a_in = torch.randn(1, 4, 4), torch.randn(1, 2, 4)
    ov.save_model(ov.convert_model(_SdpaOv().eval(), example_input=(p_in, a_in)), sdpa_xml)
    adapter = SimpleNamespace(device="CPU", config={}, compiled_model=ov.Core().compile_model(str(sdpa_xml), "CPU"))
    fake_model = SimpleNamespace(policy_name="xr0", adapter=adapter, preprocessors=[], _get_model_path=lambda: sdpa_xml)

    caps = capabilities_of(fake_model, policy_name="xr0", backend="openvino", has_images=True)
    assert caps.sources == ["attention", "activation"]
    assert caps.num_layers == 1
    assert caps.num_heads == 2
    assert caps.supports_live_toggle is False

    vm = attach(fake_model, attention=True, policy_name="xr0")
    assert vm is not None
    adapter.compiled_model([p_in.numpy(), a_in.numpy()])
    snap = vm.drain({"top": ImageSpec(40, 40)}, VisionMapOptions(source="attention", layers=[0, 0], head="auto"))
    assert np.asarray(snap.vision_maps["top"]).shape == (2, 2)
    assert snap.modality_shares == {"camera:top": 1.0}
    vm.cleanup.close()


def test_smolvla_interleaved_key_lengths_and_connector_pixel_shuffle() -> None:
    maps = VisionMaps(probe=probe_for("smolvla"))
    # Raw SigLIP output has 1024 patches (32x32); SmolVLM2 connector pixel-shuffles to 64 (8x8).
    maps.outputs.append(np.ones((2, 1024, 16), dtype=np.float32))
    maps.data.extra["connector_tokens"] = 64
    maps.data.text.token_ids = [1, 2, 3]
    maps.data.text.mask = [True, True, False]

    class _Tok:
        all_special_ids: list[int] = []

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            mapping = {1: "Ġred", 2: "ĠcupĊ", 3: "<pad>"}
            return [mapping[i] for i in ids]

        def decode(self, ids: list[int]) -> str:
            return "".join(self.convert_ids_to_tokens(ids))

    maps.data.text.tokenizer = _Tok()
    # Interleaved layers: layer 0 has self-attention (K=182 = 128 img + 3 lang + 1 state + 50 self),
    # layer 1 has cross-attention (K=132 = 128 img + 3 lang + 1 state).
    w0 = np.full((1, 2, 182), 0.001, dtype=np.float32)
    w1 = np.full((1, 2, 132), 0.001, dtype=np.float32)
    # Place peak at bottom-right row 7, col 3 of the 8x8 padded grid (rows 0..1 are top padding for 4:3).
    for dr in (-1, 0):
        for dc in (-1, 0, 1):
            w0[:, 0, (7 + dr) * 8 + (3 + dc)] = 0.08
    w0[:, 0, 7 * 8 + 3] = 0.25
    w0[:, :, 129] = 0.2  # "cup"
    w1[:, :, 128] = 0.05  # "red"
    maps.attention = {0: w0, 1: w1}

    snap = maps.drain(
        {"top": ImageSpec(30, 40), "wrist": ImageSpec(40, 40)},
        VisionMapOptions(source="attention", layers=[0, 1], head="auto"),
    )
    # SmolVLA pads top & left edges, so the 4:3 real image sits in the bottom 6 of 8 rows (rows 2..7 -> row 5).
    top = np.asarray(snap.vision_maps["top"])
    assert top.shape == (6, 8)
    assert np.unravel_index(top.argmax(), top.shape) == (5, 3)
    assert np.asarray(snap.vision_maps["wrist"]).shape == (8, 8)
    assert [t.text for t in snap.token_attention] == ["red", "cup"]  # "Ċ" newline glyph stripped
    assert "state" in snap.modality_shares
    assert "prompt" in snap.modality_shares


def test_act_probe_keeps_config_across_multiple_drains() -> None:
    class _ActWithEnv(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(robot_state_feature=True, env_state_feature=True)
            self.backbone = nn.Conv2d(3, 4, 4, stride=4)
            layer = nn.Module()
            layer.multihead_attn = nn.MultiheadAttention(embed_dim=8, num_heads=2, batch_first=False)
            self.decoder = nn.Module()
            self.decoder.layers = nn.ModuleList([layer])

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            feat = self.backbone(img)
            src = torch.randn(7, 1, 8)  # [latent, state, env_state, 4 img tokens]
            tgt = torch.randn(3, 1, 8)
            out, _ = self.decoder.layers[0].multihead_attn(tgt, src, src)
            return out + feat.mean()

    policy = _ActWithEnv().eval()
    maps = VisionMaps()
    assert hook_torch(policy, maps, attention=True, policy_name="act")
    opts = VisionMapOptions(source="attention", layers=[0, 0], head="mean")
    for _ in range(2):
        with torch.no_grad():
            policy(torch.randn(1, 3, 8, 8))
        snap = maps.drain({"top": ImageSpec(40, 40)}, opts)
        assert "env_state" in snap.modality_shares
        assert "task" not in snap.modality_shares
    maps.cleanup.close()


def test_pi05_empty_cameras_and_state_word_in_task_prompt() -> None:
    class _Tok:
        all_special_ids = [0]

        def __init__(self) -> None:
            self._vocab = {
                0: "<bos>",
                1: "▁Task",
                2: ":",
                3: "▁check",
                4: "▁State",
                5: "▁cup",
                6: ",",
                7: "▁State",
                8: ":",
                9: "▁120",
                10: ";",
                11: "Action",
            }

        def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
            return [self._vocab[i] for i in ids]

        def decode(self, ids: list[int]) -> str:
            return "".join(self._vocab[i].replace("▁", " ") for i in ids)

    maps = VisionMaps(probe=probe_for("pi05"))
    # 1 real camera (4 tokens) + 1 empty camera slot (4 tokens) = 8 vision tokens before prompt.
    maps.outputs.append(np.ones((2, 4, 8)))
    maps.data.persistent["empty_cameras"] = 1
    maps.data.text.raw_text = "check State cup"  # Torch raw_text without formatted "State:" wrapper
    maps.data.text.token_ids = list(range(12))
    maps.data.text.mask = [True] * 12
    maps.data.text.tokenizer = _Tok()

    # Keys: 4 real cam + 4 empty cam + 12 prompt + 4 actions = 24
    w = np.zeros((1, 2, 24), dtype=np.float32)
    w[:, :, 0:4] = 0.05  # top camera = 0.20
    w[:, :, 8 + 5] = 0.30  # "cup" in prompt (after empty camera slot)
    w[:, :, 8 + 9] = 0.40  # discretized state bin "120"
    w[:, :, 20:24] = 0.025  # action self
    maps.attention = {0: w}

    snap = maps.drain({"top": ImageSpec(40, 40)}, VisionMapOptions(layers=[0, 0], head="mean"))
    assert snap.modality_shares["state"] > 0.35
    assert snap.modality_shares["prompt"] > 0.25
    words = {t.text: t.weight for t in snap.token_attention}
    assert words["cup"] == 1.0
    assert "State" in words  # user's word "State" stayed in prompt instead of triggering split


def test_sdpa_probe_recovers_after_module_exception_and_ov_skips_dit_post_layernorm(tmp_path: Path) -> None:
    class _FlakyBlock(nn.Module):
        num_heads = 2
        fail = False

        def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            if self.fail:
                raise RuntimeError("boom")
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

    class _Xr0Policy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.post_layernorm = nn.LayerNorm(4)
            self.dit = nn.Module()
            layer = nn.Module()
            layer.post_layernorm = nn.LayerNorm(4)
            layer.attn = _FlakyBlock()
            self.dit.layers = nn.ModuleList([layer])

        def forward(self, patches: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
            p = self.vision_model.post_layernorm(patches)
            _ = self.dit.layers[0].post_layernorm(actions)
            # Unrelated vision self-attention outside dit.layers.0.attn.
            q_v = p.view(1, 2, 4, 2)
            _ = torch.nn.functional.scaled_dot_product_attention(q_v, q_v, q_v)
            q = actions.view(1, 2, 2, 2)
            k = p.view(1, 2, 4, 2)
            return self.dit.layers[0].attn(q, k, k)

    policy = _Xr0Policy().eval()
    probe = SdpaPolicyProbe("sdpa_test", re.compile(r"dit\..*layers\.(\d+)\.attn$"))
    maps = VisionMaps(probe=probe)
    assert probe.attach_torch(None, policy, maps.data, maps.cleanup, attention=True)
    policy.dit.layers[0].attn.fail = True
    with pytest.raises(RuntimeError, match="boom"):
        policy(torch.randn(1, 4, 4), torch.randn(1, 2, 4))
    # Subsequent unrelated SDPA call must not pollute data.attention after the failed forward.
    maps.data.clear()
    _ = torch.nn.functional.scaled_dot_product_attention(
        torch.randn(1, 2, 5, 2), torch.randn(1, 2, 5, 2), torch.randn(1, 2, 5, 2)
    )
    assert not maps.attention
    policy.dit.layers[0].attn.fail = False
    policy(torch.randn(1, 4, 4), torch.randn(1, 2, 4))
    snap = maps.drain({"top": ImageSpec(40, 40)}, VisionMapOptions(source="attention", layers=[0, 0], head="auto"))
    assert np.asarray(snap.vision_maps["top"]).shape == (2, 2)
    maps.cleanup.close()

    # OpenVINO export of the same structure must tap only vision_model.post_layernorm, not dit.layers.0.post_layernorm.
    xml = tmp_path / "xr0_dit.xml"
    p_in, a_in = torch.randn(1, 4, 4), torch.randn(1, 2, 4)
    ov.save_model(ov.convert_model(policy, example_input=(p_in, a_in)), xml)
    adapter = SimpleNamespace(device="CPU", config={}, compiled_model=ov.Core().compile_model(str(xml), "CPU"))
    fake_model = SimpleNamespace(policy_name="xr0", adapter=adapter, preprocessors=[], _get_model_path=lambda: xml)
    vm = attach(fake_model, attention=False, policy_name="xr0")
    assert vm is not None
    adapter.compiled_model([p_in.numpy(), a_in.numpy()])
    assert len(vm.outputs) == 1
    vm.cleanup.close()


def test_smolvla_torch_hook_captures_expert_attention_and_resets_counter_on_drain() -> None:
    class _FakeVlmWithExpert(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_vlm_layers = 4
            self.num_expert_layers = 2
            self.lm_expert = nn.Module()
            self.lm_expert.layers = nn.ModuleList([nn.Module(), nn.Module()])
            for layer in self.lm_expert.layers:
                layer.self_attn = SimpleNamespace(num_heads=2)

        def get_attention_interface(self):
            def eager(_mask, _bsz, _hd, q, _k, _v):
                return q.reshape(q.shape[0], q.shape[1], -1)

            return eager

    class _FakeSmolVla(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_model = nn.Module()
            self.vision_model.post_layernorm = nn.Identity()
            self.vlm_with_expert = _FakeVlmWithExpert()

        def forward(self, *, fail_midway: bool = False) -> None:
            _ = self.vision_model.post_layernorm(torch.ones(1, 4, 4))
            attn = self.vlm_with_expert.get_attention_interface()
            # Prefix self-attn (K == Q): must be ignored.
            attn(None, 1, 2, torch.randn(1, 5, 2, 2), torch.randn(1, 5, 2, 2), torch.randn(1, 5, 2, 2))
            # Suffix layer 0 (K > Q): captured as layer 0.
            attn(None, 1, 2, torch.randn(1, 2, 2, 2), torch.randn(1, 5, 2, 2), torch.randn(1, 5, 2, 2))
            if fail_midway:
                raise RuntimeError("interrupted")
            # Suffix layer 1 (K > Q): captured as layer 1.
            attn(None, 1, 2, torch.randn(1, 2, 2, 2), torch.randn(1, 5, 2, 2), torch.randn(1, 5, 2, 2))

    policy = _FakeSmolVla().eval()
    model = SimpleNamespace(policy_name="smolvla", adapter=SimpleNamespace(_policy=policy))
    caps = capabilities_of(model, policy_name="smolvla", backend="torch", has_images=True)
    assert caps.num_layers == 2
    assert caps.num_heads == 2

    maps = VisionMaps()
    assert hook_torch(policy, maps, attention=True, policy_name="smolvla")
    with pytest.raises(RuntimeError, match="interrupted"):
        policy(fail_midway=True)
    assert sorted(maps.attention) == [0]
    maps.drain({"top": ImageSpec(40, 40)}, None)
    # After drain resets the counter, a clean forward maps back to layers [0, 1].
    policy(fail_midway=False)
    assert sorted(maps.attention) == [0, 1]
    maps.cleanup.close()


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

    model = Mock()
    model.predict_action_chunk.side_effect = _failing_predict
    inference = Inference(model, Mock(), {}, policy_name="smolvla", backend="torch")
    req = InferRequest(state=[0.0], vision_maps=VisionMapOptions(source="attention"))
    with patch("workers.model_worker.attach", return_value=maps), pytest.raises(RuntimeError, match="forward failed"):
        inference.infer(req)
    assert not maps.outputs
    assert not maps.attention
    assert reset_calls == 1


def test_ema_resets_when_layer_range_changes_with_same_size() -> None:
    maps = VisionMaps(probe=probe_for("pi05"))
    # Two layers per range, 2 heads each, 1 camera (4x4 = 16 tokens).
    # In range [0, 1], head 0 of layer 0 has strong coherent focus; in range [2, 3], head 1 of layer 3 has focus.
    focused = np.zeros((4, 4), dtype=np.float32)
    focused[1:3, 1:3] = 0.2
    flat = np.full((4, 4), 1.0 / 16, dtype=np.float32)

    w0 = np.stack([focused.ravel(), flat.ravel()])[None, :, :]
    w1 = np.stack([flat.ravel(), flat.ravel()])[None, :, :]
    w2 = np.stack([flat.ravel(), flat.ravel()])[None, :, :]
    w3 = np.stack([flat.ravel(), (focused * 0.4).ravel()])[None, :, :]
    cams = {"top": ImageSpec(40, 40)}

    for _ in range(5):
        maps.outputs.append(np.ones((1, 16, 4), dtype=np.float32))
        maps.attention = {0: w0, 1: w1, 2: w2, 3: w3}
        snap_a = maps.drain(cams, VisionMapOptions(source="attention", layers=[0, 1], head="auto"))
    assert snap_a.selected_heads["top"].layer == 0
    assert snap_a.selected_heads["top"].head == 0

    maps.outputs.append(np.ones((1, 16, 4), dtype=np.float32))
    maps.attention = {0: w0, 1: w1, 2: w2, 3: w3}
    snap_b = maps.drain(cams, VisionMapOptions(source="attention", layers=[2, 3], head="auto"))
    # Must not blend layer 0 head 0's EMA into layer 2 head 0.
    assert snap_b.selected_heads["top"].layer == 3
    assert snap_b.selected_heads["top"].head == 1


def test_smolvla_respects_reordered_and_empty_camera_slots() -> None:
    maps = VisionMaps(probe=probe_for("smolvla"))
    # 3 slots: slot 0 empty, slot 1 = wrist, slot 2 = top (64 tokens each => 192 image prefix tokens).
    maps.data.extra["camera_slots"] = [None, "wrist", "top"]
    maps.data.extra["connector_tokens"] = 64
    maps.data.text.token_ids = [1, 2]
    maps.data.text.mask = [True, True]
    w = np.full((1, 1, 195), 0.0001, dtype=np.float32)
    # Strong focus in slot 2 (top) and on prompt token at index 192..193.
    w[0, 0, 128 : 128 + 64] = 0.01
    w[0, 0, 192] = 0.25
    w[0, 0, 193] = 0.15
    maps.attention = {0: w}

    cams = {"top": ImageSpec(40, 40), "wrist": ImageSpec(40, 40)}
    snap = maps.drain(cams, VisionMapOptions(source="attention", layers=[0, 0], head="mean"))
    assert set(snap.vision_maps) == {"top", "wrist"}
    assert snap.modality_shares["camera:top"] > snap.modality_shares["camera:wrist"]
    assert snap.modality_shares["prompt"] > 0.2

    # Activation path also respects camera_slots order (slot 0 dummy, slot 1 wrist, slot 2 top).
    maps.data.extra["camera_slots"] = [None, "wrist", "top"]
    dummy = np.zeros((1, 16, 4), dtype=np.float32)
    wrist_feat = np.zeros((1, 16, 4), dtype=np.float32)
    wrist_feat[0, 0, :] = 10.0  # row 0, col 0
    top_feat = np.zeros((1, 16, 4), dtype=np.float32)
    top_feat[0, 15, :] = 10.0  # row 3, col 3
    maps.outputs.append(np.concatenate([dummy, wrist_feat, top_feat], axis=0))
    act = maps.drain(cams, ACTIVATION)
    assert np.unravel_index(np.asarray(act.vision_maps["wrist"]).argmax(), (4, 4)) == (0, 0)
    assert np.unravel_index(np.asarray(act.vision_maps["top"]).argmax(), (4, 4)) == (3, 3)
