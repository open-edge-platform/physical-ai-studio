# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from LeRobot DM0.5 (Copyright 2026 Dexmal and HuggingFace Inc. team).
# SPDX-License-Identifier: Apache-2.0

"""DM0.5 model: a Gemma3 VLM prefix and a time-modulated Gemma3 action expert.

The network runs in two stages:

1. **Prefix**: a Gemma3-4B VLM encodes the prompt and camera images. Only the
   per-layer keys and values are kept.
2. **Suffix**: a smaller Gemma3 action expert attends to the prefix keys and
   values and predicts a flow-matching velocity. Its RMSNorms are modulated by
   the denoising time (adaRMS). The velocity is integrated with a fixed number
   of Euler steps, starting from noise.

The forward pass uses only tensor operations with static shapes, so the whole
pipeline (prefix and every unrolled Euler step) traces into one OpenVINO graph.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from physicalai.data.constants import NOISE, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
from physicalai.data.observation import IMAGES
from physicalai.policies.base import Model

if TYPE_CHECKING:
    from collections.abc import Iterator

    from transformers import Gemma3Config, Gemma3TextConfig, SiglipVisionConfig
    from transformers.models.gemma3.modeling_gemma3 import Gemma3Attention, Gemma3DecoderLayer, Gemma3RMSNorm

_DTYPES: dict[str, torch.dtype] = {"bfloat16": torch.bfloat16, "float32": torch.float32}

# Gemma3 sliding-window layer pattern: every sixth layer uses full attention.
_SLIDING_WINDOW_PATTERN = 6
_GEMMA3_ROPE_PARAMETERS: dict[str, dict[str, Any]] = {
    "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1_000_000.0},
    "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
}
_TIME_EMBEDDING_MIN_PERIOD = 4e-3
_TIME_EMBEDDING_MAX_PERIOD = 4.0
# Gemma3's residual stream peaks around 3.5e5 for DM0.5, beyond the float16 range, so
# OpenVINO GPU (float16 inference) overflows to NaN. The prefix runs on residual / 64:
# RMSNorm is scale invariant once eps is scaled too, and a power of two rescales exactly.
_RESIDUAL_SCALE = 64.0


def _gemma3_layer_types(num_layers: int) -> list[str]:
    return [
        "full_attention" if (i + 1) % _SLIDING_WINDOW_PATTERN == 0 else "sliding_attention" for i in range(num_layers)
    ]


def make_dm05_backbone_configs(  # noqa: PLR0913
    *,
    vlm_hidden_size: int = 2560,
    vlm_intermediate_size: int = 10240,
    expert_hidden_size: int = 1024,
    expert_intermediate_size: int = 4096,
    num_layers: int = 34,
    num_attention_heads: int = 8,
    num_key_value_heads: int = 4,
    head_dim: int = 256,
    vocab_size: int = 262208,
    vision_hidden_size: int = 1152,
    vision_intermediate_size: int = 4304,
    vision_num_layers: int = 27,
    vision_num_heads: int = 16,
    image_size: int = 448,
    patch_size: int = 14,
    mm_tokens_per_image: int = 256,
) -> tuple[Gemma3Config, Gemma3TextConfig]:
    """Build the Gemma3 VLM and action-expert configs used by DM0.5.

    The defaults reproduce the released ``dm05_4b`` backbone (Gemma3-4B and a
    1024-wide action expert). Smaller values are useful for tests.

    Args:
        vlm_hidden_size: Hidden size of the VLM language model.
        vlm_intermediate_size: MLP size of the VLM language model.
        expert_hidden_size: Hidden size of the action expert.
        expert_intermediate_size: MLP size of the action expert.
        num_layers: Number of decoder layers, shared by the VLM and the expert.
        num_attention_heads: Query heads per attention layer.
        num_key_value_heads: Key/value heads per attention layer.
        head_dim: Attention head dimension.
        vocab_size: Tokenizer vocabulary size, including image tokens.
        vision_hidden_size: SigLIP hidden size.
        vision_intermediate_size: SigLIP MLP size.
        vision_num_layers: SigLIP encoder layers.
        vision_num_heads: SigLIP attention heads.
        image_size: SigLIP input resolution.
        patch_size: SigLIP patch size.
        mm_tokens_per_image: Image tokens per camera after pooling.

    Returns:
        Tuple of ``(vlm_config, action_expert_config)``.
    """
    from transformers import Gemma3Config, Gemma3TextConfig, SiglipVisionConfig  # noqa: PLC0415

    common: dict[str, Any] = {
        "vocab_size": vocab_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "head_dim": head_dim,
        "query_pre_attn_scalar": head_dim,
        "hidden_activation": "gelu_pytorch_tanh",
        "max_position_embeddings": 131072,
        "rms_norm_eps": 1e-6,
        "sliding_window": 4096,
        "layer_types": _gemma3_layer_types(num_layers),
        "rope_parameters": {k: dict(v) for k, v in _GEMMA3_ROPE_PARAMETERS.items()},
        "pad_token_id": 0,
        "bos_token_id": 2,
        "eos_token_id": 1,
    }
    text_config = Gemma3TextConfig(
        hidden_size=vlm_hidden_size,
        intermediate_size=vlm_intermediate_size,
        **common,
    )
    vision_config = SiglipVisionConfig(
        hidden_size=vision_hidden_size,
        intermediate_size=vision_intermediate_size,
        num_hidden_layers=vision_num_layers,
        num_attention_heads=vision_num_heads,
        image_size=image_size,
        patch_size=patch_size,
        hidden_act="gelu_pytorch_tanh",
        layer_norm_eps=1e-6,
        vision_use_head=False,  # pyrefly: ignore[unexpected-keyword]
    )
    vlm_config = Gemma3Config(
        text_config=text_config,
        vision_config=vision_config,
        mm_tokens_per_image=mm_tokens_per_image,
        boi_token_index=255999,
        eoi_token_index=256000,
        image_token_index=262144,
    )
    cast("SiglipVisionConfig", vlm_config.vision_config)._attn_implementation = "sdpa"  # noqa: SLF001
    expert_config = Gemma3TextConfig(
        hidden_size=expert_hidden_size,
        intermediate_size=expert_intermediate_size,
        **common,
    )
    return vlm_config, expert_config


@contextmanager
def _fast_init(dtype: torch.dtype) -> Iterator[None]:
    """Allocate modules directly in ``dtype`` and skip random weight init.

    Pretrained weights overwrite every parameter, so random initialization of
    the 5B-parameter backbone would only cost time and an extra float32 copy.

    Yields:
        None.
    """
    from transformers.initialization import no_init_weights  # noqa: PLC0415

    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with no_init_weights():
            yield
    finally:
        torch.set_default_dtype(previous)


def posemb_sincos(time: Tensor, dim: int, min_period: float, max_period: float) -> Tensor:
    """Compute sinusoidal embeddings of the flow-matching time.

    Args:
        time: Time values with shape ``(B,)``.
        dim: Embedding size (even).
        min_period: Smallest sinusoid period.
        max_period: Largest sinusoid period.

    Returns:
        Float32 embedding with shape ``(B, dim)``.
    """
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float32, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    sin_input = (1.0 / period * 2 * math.pi)[None, :] * time[:, None].to(torch.float32)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)


def _repeat_kv(x: Tensor, n_rep: int) -> Tensor:
    if n_rep == 1:
        return x
    bsz, heads, seq, dim = x.shape
    return x[:, :, None].expand(bsz, heads, n_rep, seq, dim).reshape(bsz, heads * n_rep, seq, dim)


def _project_qkv(attn: Gemma3Attention, x: Tensor, cos: Tensor, sin: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Project, normalize, and rotate queries/keys/values of a Gemma3 attention block.

    Returns:
        ``(query, key, value)`` with shape ``(B, heads, S, head_dim)``.
    """
    hidden_shape = (*x.shape[:-1], -1, attn.head_dim)
    query = attn.q_norm(attn.q_proj(x).view(hidden_shape).transpose(1, 2))
    key = attn.k_norm(attn.k_proj(x).view(hidden_shape).transpose(1, 2))
    value = attn.v_proj(x).view(hidden_shape).transpose(1, 2)
    return _apply_rope(query, cos, sin), _apply_rope(key, cos, sin), value


def _rms_norm(norm: Gemma3RMSNorm, x: Tensor, *, input_scale: float = 1.0, output_scale: float = 1.0) -> Tensor:
    """Gemma3 RMSNorm of ``x * input_scale``, multiplied by ``output_scale``.

    Equal to ``norm(x * input_scale) * output_scale`` without materializing the
    unscaled tensors, which may not fit in float16.

    Returns:
        The normalized tensor in the dtype of ``x``.
    """
    x32 = x.float()
    eps = norm.eps / input_scale**2
    normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * ((1.0 + norm.weight.float()) * output_scale)).to(x.dtype)


def _attend(attn: Gemma3Attention, query: Tensor, key: Tensor, value: Tensor, mask: Tensor) -> Tensor:
    """Grouped-query attention followed by the output projection.

    Returns:
        Attention output with shape ``(B, S, hidden)``.
    """
    groups = attn.num_key_value_groups
    out = F.scaled_dot_product_attention(
        query,
        _repeat_kv(key, groups),
        _repeat_kv(value, groups),
        attn_mask=mask,
        scale=attn.scaling,
    )
    return attn.o_proj(out.transpose(1, 2).reshape(*query.shape[:1], query.shape[2], -1))


class DM05ActionExpert(nn.Module):
    """Gemma3 decoder stack whose RMSNorms are modulated by the denoising time.

    Parameter names match the LeRobot checkpoint (``layers``, ``norm`` and the
    ``*_time_modulators``). The adaptive norms only borrow ``eps`` from the
    wrapped Gemma3 norms; their weights are unused, as upstream.

    Args:
        config: Gemma3 text config of the expert.
    """

    def __init__(self, config: Gemma3TextConfig) -> None:
        """Initialize the action expert."""
        super().__init__()
        from transformers.models.gemma3.modeling_gemma3 import (  # noqa: PLC0415
            Gemma3DecoderLayer,
            Gemma3RMSNorm,
        )

        hidden = config.hidden_size
        self.layer_types = list(config.layer_types or ())
        self.layers = nn.ModuleList(Gemma3DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Gemma3RMSNorm(hidden, eps=config.rms_norm_eps)
        self.input_time_modulators = nn.ModuleList(nn.Linear(hidden, 3 * hidden) for _ in self.layers)
        self.mlp_time_modulators = nn.ModuleList(nn.Linear(hidden, 3 * hidden) for _ in self.layers)
        self.final_time_modulator = nn.Linear(hidden, 3 * hidden)

    @staticmethod
    def adaptive_rmsnorm(x: Tensor, eps: float, cond: Tensor, modulator: nn.Module) -> tuple[Tensor, Tensor]:
        """Normalize ``x`` and apply a time-dependent scale, shift and gate.

        Returns:
            ``(normalized, gate)`` in the dtype of ``x``.
        """
        dtype = x.dtype
        normed = x * torch.rsqrt(torch.mean(torch.square(x.float()), dim=-1, keepdim=True) + eps)
        scale, shift, gate = torch.chunk(modulator(cond)[:, None, :], 3, dim=-1)
        normed = normed * (1.0 + scale.float()) + shift.float()
        return normed.to(dtype), gate.to(dtype)

    def forward(
        self,
        hidden: Tensor,
        cond: Tensor,
        rope: dict[str, tuple[Tensor, Tensor]],
        prefix_kv: list[tuple[Tensor, Tensor]],
        mask: Tensor,
    ) -> Tensor:
        """Run the expert on the action tokens.

        Args:
            hidden: Action token embeddings, shape ``(B, chunk, hidden)``.
            cond: Time conditioning, shape ``(B, hidden)``.
            rope: ``(cos, sin)`` per layer type for the action positions.
            prefix_kv: Prefix ``(key, value)`` for each layer.
            mask: Boolean attention mask, shape ``(B, 1, chunk, prefix + chunk)``.

        Returns:
            Final normalized hidden states, shape ``(B, chunk, hidden)``.
        """
        for i, module in enumerate(self.layers):
            layer = cast("Gemma3DecoderLayer", module)
            attn = layer.self_attn
            x, attn_gate = self.adaptive_rmsnorm(hidden, layer.input_layernorm.eps, cond, self.input_time_modulators[i])
            query, key, value = _project_qkv(attn, x, *rope[self.layer_types[i]])
            prefix_key, prefix_value = prefix_kv[i]
            key = torch.cat([prefix_key, key], dim=2)
            value = torch.cat([prefix_value, value], dim=2)
            out = _attend(attn, query, key, value, mask)
            residual = hidden + layer.post_attention_layernorm(out) * attn_gate
            x, mlp_gate = self.adaptive_rmsnorm(
                residual,
                layer.pre_feedforward_layernorm.eps,
                cond,
                self.mlp_time_modulators[i],
            )
            hidden = residual + layer.post_feedforward_layernorm(layer.mlp(x)) * mlp_gate
        hidden, _ = self.adaptive_rmsnorm(hidden, self.norm.eps, cond, self.final_time_modulator)
        return hidden


class DM05Model(Model):
    """DM0.5 flow-matching VLA (inference only).

    Args:
        vlm_config: Gemma3 VLM config (SigLIP vision tower and Gemma3 language model).
        expert_config: Gemma3 text config of the action expert. It must share the
            VLM's layer count, attention heads, head dimension and layer types.
        action_dim: Real action dimension. Larger core dimensions are masked out.
        chunk_size: Number of predicted action steps.
        max_action_dim: Action dimension of the core model.
        num_inference_steps: Euler integration steps.
        use_random_input_noise: Whether to sample Gaussian start noise when the
            batch has none. When ``False``, starts from zeros.
        dtype: Parameter dtype. Defaults to ``torch.bfloat16``.
    """

    def __init__(
        self,
        vlm_config: Gemma3Config,
        expert_config: Gemma3TextConfig,
        *,
        action_dim: int,
        chunk_size: int = 10,
        max_action_dim: int = 32,
        num_inference_steps: int = 10,
        use_random_input_noise: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        """Initialize the DM0.5 model.

        Raises:
            ValueError: If the VLM and expert configs are incompatible or
                ``action_dim`` exceeds ``max_action_dim``.
        """
        super().__init__()
        text_config = cast("Gemma3TextConfig", vlm_config.text_config)
        for name in ("num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "layer_types"):
            if getattr(text_config, name) != getattr(expert_config, name):
                msg = f"VLM and action expert configs must share {name!r}."
                raise ValueError(msg)
        if not 0 < action_dim <= max_action_dim:
            msg = f"action_dim ({action_dim}) must be in [1, max_action_dim={max_action_dim}]."
            raise ValueError(msg)

        from transformers import Gemma3Model  # noqa: PLC0415

        self.chunk_size = chunk_size
        self.max_action_dim = max_action_dim
        self.action_dim = action_dim
        self.num_inference_steps = num_inference_steps
        self.use_random_input_noise = use_random_input_noise
        self.image_token_id = int(vlm_config.image_token_id)
        self.pad_token_id = cast("int", text_config.pad_token_id)
        self.sliding_window = cast("int", text_config.sliding_window)
        self.layer_types = list(text_config.layer_types or ())

        hidden = expert_config.hidden_size
        with _fast_init(dtype):
            self.vlm = Gemma3Model(vlm_config)
            self.action_expert = DM05ActionExpert(expert_config)
            self.action_in_proj = nn.Linear(max_action_dim, hidden)
            self.action_out_proj = nn.Linear(hidden, max_action_dim)
            self.time_mlp_in = nn.Linear(hidden, hidden)
            self.time_mlp_out = nn.Linear(hidden, hidden)

    @property
    def dtype(self) -> torch.dtype:
        """Parameter dtype of the model."""
        return self.action_in_proj.weight.dtype

    @property
    def reward_delta_indices(self) -> None:
        """Reward indices.

        Returns:
            None, because DM0.5 does not use rewards.
        """
        return None

    @property
    def action_delta_indices(self) -> None:
        """Action indices.

        Returns:
            None, because DM0.5 is inference-only and loads no action targets.
        """
        return None

    @property
    def observation_delta_indices(self) -> None:
        """Observation indices.

        Returns:
            None, because DM0.5 uses only the current observation.
        """
        return None

    def compute_loss(self, batch: dict[str, Any]) -> tuple[Tensor, dict[str, Tensor | float]]:  # noqa: PLR6301
        """Training is not supported.

        Raises:
            NotImplementedError: Always. Physical AI Studio ships DM0.5 for inference only.
        """
        del batch
        msg = "DM0.5 is inference-only in Physical AI Studio; fine-tune it with LeRobot."
        raise NotImplementedError(msg)

    def forward(self, batch: dict[str, Any]) -> Tensor:
        """Predict an action chunk.

        Args:
            batch: Preprocessed batch with ``tokenized_prompt`` ``(B, L)``,
                ``tokenized_prompt_mask`` ``(B, L)``, ``images``
                ``(n_cams, B, 3, H, W)`` in ``[-1, 1]``, and optionally ``noise``
                ``(B, chunk, max_action_dim)``.

        Returns:
            Normalized actions with shape ``(B, chunk_size, action_dim)``.

        Raises:
            NotImplementedError: In training mode.
        """
        if self.training:
            msg = "DM0.5 is inference-only in Physical AI Studio; fine-tune it with LeRobot."
            raise NotImplementedError(msg)
        return self.predict_action_chunk(batch)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Any]) -> Tensor:
        """Predict an action chunk; see :meth:`forward` for the batch layout.

        Returns:
            Normalized actions with shape ``(B, chunk_size, action_dim)``.
        """
        tokens = batch[TOKENIZED_PROMPT]
        pad_mask = batch[TOKENIZED_PROMPT_MASK].bool()
        noise = batch.get(NOISE)
        if noise is None:
            shape = (tokens.shape[0], self.chunk_size, self.max_action_dim)
            sampler = torch.randn if self.use_random_input_noise else torch.zeros
            noise = sampler(shape, device=tokens.device)
        actions = self.sample_actions(tokens, pad_mask, batch[IMAGES], noise.to(tokens.device))
        return actions[:, :, : self.action_dim].float()

    def sample_actions(self, tokens: Tensor, pad_mask: Tensor, images: Tensor, noise: Tensor) -> Tensor:
        """Integrate the flow from ``noise`` to an action chunk.

        Args:
            tokens: Prompt token ids with image placeholders, shape ``(B, L)``.
            pad_mask: ``True`` for real tokens, shape ``(B, L)``.
            images: Camera images in ``[-1, 1]``, shape ``(n_cams, B, 3, H, W)``.
            noise: Start noise, shape ``(B, chunk, max_action_dim)``.

        Returns:
            Actions with shape ``(B, chunk, max_action_dim)``; padded dimensions are zero.

        Raises:
            ValueError: If the prompt is longer than the Gemma3 sliding window.
        """
        if tokens.shape[1] > self.sliding_window:
            msg = f"Prompt length {tokens.shape[1]} exceeds the Gemma3 sliding window ({self.sliding_window})."
            raise ValueError(msg)
        dtype = self.dtype
        bsz = tokens.shape[0]
        prefix_kv = self._prefix_kv(tokens, pad_mask, images)

        rotary = self.vlm.language_model.rotary_emb
        offsets = torch.arange(self.chunk_size, device=tokens.device)
        positions = pad_mask.long().sum(dim=1, keepdim=True) + offsets[None]
        rope = {lt: rotary(noise.to(dtype), positions, lt) for lt in sorted(set(self.layer_types))}
        suffix_mask = torch.cat(
            [
                pad_mask[:, None, None, :].expand(-1, 1, self.chunk_size, -1),
                torch.ones(bsz, 1, self.chunk_size, self.chunk_size, dtype=torch.bool, device=tokens.device),
            ],
            dim=-1,
        )
        dim_mask = (torch.arange(self.max_action_dim, device=tokens.device) < self.action_dim).to(dtype)

        x_t = noise.to(dtype)
        time = 1.0
        dt = -1.0 / self.num_inference_steps
        for _ in range(self.num_inference_steps):
            x_t = x_t * dim_mask  # noqa: PLR6104  # x_t may alias the caller's noise
            cond = self._time_conditioning(torch.full((bsz,), time, dtype=dtype, device=tokens.device))
            hidden = self.action_expert(self.action_in_proj(x_t), cond, rope, prefix_kv, suffix_mask)
            x_t = x_t + self.action_out_proj(hidden) * dt  # noqa: PLR6104  # see above
            time += dt
        return x_t * dim_mask

    def _time_conditioning(self, time: Tensor) -> Tensor:
        dtype = self.dtype
        emb = posemb_sincos(
            time,
            self.time_mlp_in.in_features,
            _TIME_EMBEDDING_MIN_PERIOD,
            _TIME_EMBEDDING_MAX_PERIOD,
        ).to(dtype)
        return F.silu(self.time_mlp_out(F.silu(self.time_mlp_in(emb))))

    def _embed_prefix(self, tokens: Tensor, images: Tensor) -> tuple[Tensor, Tensor]:
        """Embed prompt tokens and place the image features at the image placeholders.

        Returns:
            ``(embeddings, is_image)`` with shapes ``(B, L, hidden)`` and ``(B, L)``.
        """
        embeds = self.vlm.language_model.embed_tokens(tokens)
        n_cams, bsz = images.shape[:2]
        pixels = images.transpose(0, 1).reshape(bsz * n_cams, *images.shape[2:]).to(embeds.dtype)
        features = self.vlm.get_image_features(pixels).pooler_output.to(embeds.dtype)
        features = features.reshape(bsz, -1, features.shape[-1])
        is_image = tokens == self.image_token_id
        index = (torch.cumsum(is_image.long(), dim=1) - 1).clamp_min(0)
        gathered = torch.gather(features, 1, index.unsqueeze(-1).expand(-1, -1, features.shape[-1]))
        return torch.where(is_image.unsqueeze(-1), gathered, embeds), is_image

    @staticmethod
    def _prefix_mask(pad_mask: Tensor, is_image: Tensor) -> Tensor:
        """Causal mask where each image attends bidirectionally within itself.

        Returns:
            Boolean mask with shape ``(B, 1, L, L)``; ``True`` means "attend".
        """
        seq = torch.arange(pad_mask.shape[1], device=pad_mask.device)
        causal = seq[None, :, None] >= seq[None, None, :]
        previous_is_image = torch.cat([torch.zeros_like(is_image[:, :1]), is_image[:, :-1]], dim=1)
        image_index = torch.cumsum((is_image & ~previous_is_image).long(), dim=1)
        block = torch.where(is_image, image_index, torch.zeros_like(image_index))
        same_image = (block[:, :, None] == block[:, None, :]) & is_image[:, :, None]
        return ((causal | same_image) & pad_mask[:, None, :])[:, None]

    def _prefix_kv(self, tokens: Tensor, pad_mask: Tensor, images: Tensor) -> list[tuple[Tensor, Tensor]]:
        """Run the VLM over the prefix and collect each layer's keys and values.

        Returns:
            One ``(key, value)`` pair per layer, each ``(B, kv_heads, L, head_dim)``.
        """
        language_model = self.vlm.language_model
        hidden, is_image = self._embed_prefix(tokens, images)
        hidden /= _RESIDUAL_SCALE
        mask = self._prefix_mask(pad_mask, is_image)
        positions = (torch.cumsum(pad_mask.long(), dim=1) - 1).clamp_min(0)
        rope = {lt: language_model.rotary_emb(hidden, positions, lt) for lt in sorted(set(self.layer_types))}

        prefix_kv: list[tuple[Tensor, Tensor]] = []
        last = len(language_model.layers) - 1
        for i, layer in enumerate(language_model.layers):
            attn = layer.self_attn
            query, key, value = _project_qkv(
                attn,
                _rms_norm(layer.input_layernorm, hidden, input_scale=_RESIDUAL_SCALE),
                *rope[self.layer_types[i]],
            )
            prefix_kv.append((key, value))
            if i == last:
                # The last layer's output is never read; only its keys and values are.
                break
            attn_out = _attend(attn, query, key, value, mask)
            hidden += _rms_norm(layer.post_attention_layernorm, attn_out, output_scale=1 / _RESIDUAL_SCALE)
            mlp_out = layer.mlp(_rms_norm(layer.pre_feedforward_layernorm, hidden, input_scale=_RESIDUAL_SCALE))
            hidden += _rms_norm(layer.post_feedforward_layernorm, mlp_out, output_scale=1 / _RESIDUAL_SCALE)
        return prefix_kv
