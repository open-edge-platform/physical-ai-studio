# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-VL's hidden states on transformers 5, as StarVLA's frameworks were trained on them (transformers 4.57)."""

import pytest

from physicalai_starvla_policy_plugin.worker import starvla_worker_common as common


def test_qwen3_vl_records_the_hidden_states_starvla_trained_on(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    text_model = qwen3_vl.Qwen3VLTextModel
    for name in ("forward", "_deepstack_process"):
        monkeypatch.setattr(text_model, name, text_model.__dict__[name])  # Undone after the test.
    monkeypatch.setattr(text_model, "_starvla_hidden_states", False, raising=False)
    config = qwen3_vl.Qwen3VLTextConfig(
        hidden_size=256,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        vocab_size=16,
    )
    torch.manual_seed(0)
    model = text_model(config).eval()
    embeds = torch.randn(1, 6, 256)
    visual = torch.tensor([[False, True, True, False, False, False]])
    deepstack = [torch.randn(2, 256)]

    def run() -> object:
        with torch.inference_mode():
            return model(
                inputs_embeds=embeds.clone(),
                visual_pos_masks=visual,
                deepstack_visual_embeds=deepstack,
                output_hidden_states=True,
                use_cache=False,
            )

    stock = run()
    # transformers 5: the last entry is the normalized output, and layer 0's entry lacks the features.
    assert torch.equal(stock.hidden_states[-1], stock.last_hidden_state)

    common.restore_qwen3_vl_hidden_states()
    common.restore_qwen3_vl_hidden_states()  # A second call changes nothing.
    restored = run()

    assert torch.equal(restored.last_hidden_state, stock.last_hidden_state)
    # The last entry is the last decoder layer's output before the final RMSNorm, as in 4.57.
    assert not torch.allclose(restored.hidden_states[-1], restored.last_hidden_state)
    assert torch.allclose(model.norm(restored.hidden_states[-1]), restored.last_hidden_state)
    # Layer 0's recorded output includes the DeepStack features at the visual positions, as in 4.57.
    assert torch.equal(restored.hidden_states[1][visual], stock.hidden_states[1][visual] + deepstack[0])
    assert torch.equal(restored.hidden_states[1][~visual], stock.hidden_states[1][~visual])
