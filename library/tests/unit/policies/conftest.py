# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for policy unit tests."""

from __future__ import annotations

import pytest


@pytest.fixture
def tiny_pi05_backbone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the Pi05 VLM backbone, action expert and vision tower to a tiny config.

    Models built under this fixture can be constructed, saved and restored in seconds,
    but not run: ``PaliGemmaWithExpertModel`` hardcodes the projection width and head count.
    """
    import physicalai.policies.pi05.model as pi05_model_mod

    tiny = pi05_model_mod.GemmaVariantConfig(
        width=64,
        depth=2,
        mlp_dim=128,
        num_heads=1,
        num_kv_heads=1,
        head_dim=64,
    )
    monkeypatch.setattr(pi05_model_mod, "get_gemma_config", lambda variant: tiny)  # noqa: ARG005

    orig_config_mapping_getitem = pi05_model_mod.CONFIG_MAPPING.__getitem__

    def _tiny_paligemma_factory() -> object:
        cfg = orig_config_mapping_getitem("paligemma")()
        cfg.vision_config.hidden_size = 32
        cfg.vision_config.intermediate_size = 64
        cfg.vision_config.num_hidden_layers = 1
        cfg.vision_config.num_attention_heads = 1
        return cfg

    class _TinyConfigMapping(dict):
        def __getitem__(self, key: str) -> object:
            if key == "paligemma":
                return _tiny_paligemma_factory
            return orig_config_mapping_getitem(key)

    monkeypatch.setattr(pi05_model_mod, "CONFIG_MAPPING", _TinyConfigMapping())
