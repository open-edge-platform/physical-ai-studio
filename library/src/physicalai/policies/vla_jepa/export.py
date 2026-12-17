# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Torch and OpenVINO export mixin and graph wrapper for VLA-JEPA."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, cast

import torch
from physicalai.inference.data import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec
from torch import Tensor, nn
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from physicalai.data import Feature, FeatureType
from physicalai.data.constants import ACTION, NOISE, STATE
from physicalai.export import ExportablePolicyMixin, ExportBackend
from physicalai.export.backends import ExportParameters, OpenVINOExportParameters, TorchExportParameters
from physicalai.policies.utils.normalization import NormalizationType
from physicalai.policies.xr0.export_openvino import (
    export_add_deepstack_embeds,
    export_build_additive_causal_mask,
    export_image_token_gather,
    export_mrope_position_ids,
    export_precompute_vision_geometry,
    export_scatter_visual_embeds,
    export_vision_attn_forward,
)

from .model import VLAJEPAModel
from .processors import _batch_key

if TYPE_CHECKING:
    from os import PathLike

    from .config import VLAJEPAConfig
    from .processors import VLAJEPAPreprocessor

# Nodes traced from VLAJEPAOpenVINOModel.text (the Qwen language model).
_TEXT_NODE = re.compile(r"__module\.text[./]")

_NORMALIZATION_STATS: dict[NormalizationType, tuple[str, ...]] = {
    NormalizationType.MEAN_STD: ("mean", "std"),
    NormalizationType.MIN_MAX: ("min", "max"),
    NormalizationType.QUANTILES: ("q01", "q99"),
    NormalizationType.IDENTITY: (),
}


class VLAJEPAOpenVINOModel(nn.Module):
    """Trace Qwen and the complete flow sampler without training-only world modules.

    State normalization and action denormalization run in Runtime's shared
    ``normalize`` and ``denormalize`` steps; the graph takes normalized state
    and emits normalized actions (clipped when configured).
    """

    interp_indices: Tensor
    interp_weights: Tensor
    position_ids: Tensor
    image_row: Tensor
    image_col: Tensor
    image_advance: Tensor
    action_clip_mask: Tensor | None

    def __init__(self, model: VLAJEPAModel, config: VLAJEPAConfig, image_grid_thw: Tensor) -> None:
        """Share inference weights and bake only the fixed camera geometry."""
        super().__init__()
        self.visual = model.qwen.visual
        self.text = model.qwen.language_model
        self.action_model = model.action_model
        self.has_state = any(f.ftype == FeatureType.STATE for f in config.input_features)
        self.clip_normalized_actions = config.clip_normalized_actions and config.action_normalization in {
            "MIN_MAX",
            "QUANTILES",
        }
        action_feature = next(f for f in config.output_features if f.ftype == FeatureType.ACTION)
        mask = action_feature.normalization_data.mask if action_feature.normalization_data is not None else None
        if self.clip_normalized_actions and mask is not None:
            self.register_buffer(
                "action_clip_mask",
                torch.as_tensor(mask, dtype=torch.bool, device=image_grid_thw.device),
            )
        else:
            self.action_clip_mask = None
        self.pre_snap_gripper = config.pre_snap_gripper
        self.gripper_dim = config.gripper_dim
        self.gripper_threshold = config.gripper_threshold
        self.image_token_id = model.qwen.config.image_token_id
        geometry = export_precompute_vision_geometry(self.visual, image_grid_thw)
        for name, tensor in geometry.items():
            self.register_buffer(name, tensor)
        merge = self.visual.spatial_merge_size
        rows, cols, advances = [], [], []
        self.split_sizes = []
        for temporal, height, width in image_grid_thw.tolist():
            self.split_sizes.extend([height * width] * temporal)
            merged_h, merged_w = height // merge, width // merge
            count = temporal * merged_h * merged_w
            rows.extend([index // merged_w for _ in range(temporal) for index in range(merged_h * merged_w)])
            cols.extend([index % merged_w for _ in range(temporal) for index in range(merged_h * merged_w)])
            advances.extend([0] * (count - 1) + [max(merged_h, merged_w)])
        for name, values in (("image_row", rows), ("image_col", cols), ("image_advance", advances)):
            self.register_buffer(name, torch.tensor(values, device=image_grid_thw.device, dtype=torch.long))

    def _vision(self, pixels: Tensor) -> tuple[Tensor, list[Tensor]]:
        visual = self.visual
        hidden = visual.patch_embed(pixels.to(visual.dtype))
        positions = (visual.pos_embed(self.interp_indices) * self.interp_weights[:, :, None]).sum(1)
        hidden = torch.add(hidden, positions.to(hidden.dtype))
        embeddings = visual.rotary_pos_emb(hidden, self.position_ids)
        deepstack = []
        for index, block in enumerate(visual.blocks):
            hidden = torch.add(
                hidden,
                export_vision_attn_forward(block.attn, self.split_sizes, block.norm1(hidden), embeddings),
            )
            hidden = torch.add(hidden, block.mlp(block.norm2(hidden)))
            if index in visual.deepstack_visual_indexes:
                deepstack.append(visual.deepstack_merger_list[visual.deepstack_visual_indexes.index(index)](hidden))
        return visual.merger(hidden), deepstack

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        """Return normalized actions, preserving the final pre-RMSNorm readout."""
        image_embeds, deepstack = self._vision(batch["pixel_values"])
        gather, mask = export_image_token_gather(batch["input_ids"], self.image_token_id, self.image_row.shape[0])
        hidden = export_scatter_visual_embeds(self.text.embed_tokens(batch["input_ids"]), gather, mask, image_embeds)
        positions = export_mrope_position_ids(
            batch["attention_mask"],
            gather,
            mask,
            self.image_row,
            self.image_col,
            self.image_advance,
        )
        attention = export_build_additive_causal_mask(batch["attention_mask"], hidden.dtype)
        embeddings = self.text.rotary_emb(hidden, positions)
        for index, layer in enumerate(self.text.layers):
            hidden = layer(hidden, attention_mask=attention, position_embeddings=embeddings, use_cache=False)
            if index < len(deepstack):
                hidden = export_add_deepstack_embeds(hidden, gather, mask, deepstack[index])
        indices = batch["embodied_positions"][:, :, None].expand(-1, -1, hidden.shape[-1])
        dtype = next(self.action_model.parameters()).dtype
        context = {"tokens": hidden.gather(1, indices).to(dtype)}
        if self.has_state:
            state = batch[STATE].to(dtype)
            context["state"] = state[:, None] if state.ndim == 2 else state  # noqa: PLR2004
        actions = self.action_model.sample(context, noise=batch["noise"].to(dtype)).float()
        if self.clip_normalized_actions:
            clipped = actions.clamp(-1, 1)
            actions = clipped if self.action_clip_mask is None else torch.where(self.action_clip_mask, clipped, actions)
        if self.pre_snap_gripper:
            actions = actions.clone()
            actions[..., self.gripper_dim] = (actions[..., self.gripper_dim] >= self.gripper_threshold).to(actions)
        return actions


def _export_stats(feature: Feature, mode: NormalizationType) -> dict[str, list[float] | list[bool]]:
    """Serialize the normalization statistics Runtime reads for ``mode``.

    Returns:
        Mapping from statistic names to JSON-serializable lists.

    Raises:
        ValueError: If ``feature`` lacks any statistic required by ``mode``.
    """
    normalization = feature.normalization_data
    stats: dict[str, list[float] | list[bool]] = {}
    for key in _NORMALIZATION_STATS[mode]:
        value = getattr(normalization, key, None)
        if value is None:
            msg = f"Feature {feature.name!r} has no {key} statistics for {mode} normalization."
            raise ValueError(msg)
        stats[key] = torch.as_tensor(value, dtype=torch.float32).reshape(-1).tolist()
    if normalization is not None and normalization.mask is not None:
        stats["mask"] = [bool(flag) for flag in normalization.mask]
    return stats


def runtime_state_normalizer_spec(config: VLAJEPAConfig) -> ComponentSpec | None:
    """Return Runtime's shared ``normalize`` spec for state, or None when stateless/identity."""
    mode = NormalizationType(config.state_normalization)
    if mode is NormalizationType.IDENTITY:
        return None
    state = next((feature for feature in config.input_features if feature.ftype == FeatureType.STATE), None)
    if state is None:
        return None
    return ComponentSpec(type="normalize", mode=mode.value.lower(), stats={STATE: _export_stats(state, mode)})


def runtime_action_denormalizer_spec(config: VLAJEPAConfig) -> ComponentSpec | None:
    """Return Runtime's shared ``denormalize`` spec for action, or None for identity."""
    mode = NormalizationType(config.action_normalization)
    if mode is NormalizationType.IDENTITY:
        return None
    action = next(feature for feature in config.output_features if feature.ftype == FeatureType.ACTION)
    return ComponentSpec(type="denormalize", mode=mode.value.lower(), stats={ACTION: _export_stats(action, mode)})


def runtime_preprocessor_spec(preprocessor: VLAJEPAPreprocessor) -> ComponentSpec:
    """Bake the Runtime ``vla_jepa`` preprocessor: camera geometry, chat prompt and token ids.

    Returns:
        A manifest component that needs only Runtime and the exported ``tokenizer.json``.
    """
    config = preprocessor.config
    image = preprocessor.processor.image_processor
    patch, merge = image.patch_size, image.merge_size
    height, width = smart_resize(
        *config.image_resolution,
        factor=patch * merge,
        min_pixels=image.size["shortest_edge"],
        max_pixels=image.size["longest_edge"],
    )
    text = config.prompt_template.format(
        instruction="{instruction}",
        actions=preprocessor.latent_prompt,
        e_actions=preprocessor.embodied_prompt,
    )
    content = [{"type": "image"} for _ in preprocessor.image_keys] + [{"type": "text", "text": text}]
    prompt = preprocessor.processor.apply_chat_template(
        [[{"role": "user", "content": content}]],
        tokenize=False,
        add_generation_prompt=True,
    )[0]
    pad = preprocessor.processor.image_token
    return ComponentSpec(
        type="vla_jepa",
        artifact="tokenizer.json",
        prompt=prompt.replace(pad, pad * ((height // patch) * (width // patch) // merge**2)),
        image_keys=preprocessor.image_keys,
        embodied_token_id=config.embodied_action_token_id,
        num_embodied_tokens=config.num_embodied_action_tokens,
        noise_shape=[config.chunk_size, config.action_dim],
        image_resolution=list(config.image_resolution),
        vision_resolution=[height, width],
        image_mean=list(image.image_mean),
        image_std=list(image.image_std),
        patch_size=patch,
        merge_size=merge,
        temporal_patch_size=image.temporal_patch_size,
    )


class VLAJEPAExportMixin(ExportablePolicyMixin):
    """Torch and batch-one OpenVINO export lifecycle for VLA-JEPA."""

    config: VLAJEPAConfig | None

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        """Return the implemented inference artifact formats."""
        return [ExportBackend.TORCH, ExportBackend.OPENVINO]

    @property
    def sample_input(self) -> dict[str, Tensor | str] | None:
        """A valid, deterministic observation for export preprocessing."""
        sample = super().sample_input
        if sample is not None:
            for value in sample.values():
                if isinstance(value, Tensor):
                    value.zero_()
        return sample

    def to_openvino(
        self,
        output_path: str | PathLike,
        input_sample: dict[str, Tensor] | None = None,
        **export_kwargs: dict,
    ) -> None:
        """Export a complete batch-one sampler, restoring the live model on failure.

        Args:
            output_path: Destination directory or XML filename.
            input_sample: Graph inputs from ``_get_default_export_input_sample``, or None to generate them.
            **export_kwargs: Additional OpenVINO conversion options.

        Raises:
            RuntimeError: If the policy has not been initialized.
            ValueError: If the tracing sample contains more than one observation.
        """
        if not isinstance(self.model, VLAJEPAModel) or self.config is None:
            msg = "Cannot export an uninitialized VLA-JEPA policy."
            raise RuntimeError(msg)
        sample = input_sample if input_sample is not None else self._get_default_export_input_sample()
        if sample is None:
            msg = "Cannot prepare VLA-JEPA export inputs."
            raise RuntimeError(msg)
        if sample["input_ids"].shape[0] != 1:
            msg = "VLA-JEPA OpenVINO export requires batch size one."
            raise ValueError(msg)
        model_path = self._prepare_export_path(output_path, ".xml")
        super().to_openvino(output_path, sample, **export_kwargs)
        (model_path.parent / "tokenizer.json").write_text(self.config.tokenizer_json, encoding="utf-8")

    def _get_default_export_input_sample(self) -> dict[str, Tensor] | None:
        """Return the graph inputs: preprocessed tokens, pixels, normalized state, and flow noise."""
        processed = super()._get_default_export_input_sample()
        if processed is None or self.config is None:
            return processed
        sample = {
            name: processed[name]
            for name in ("input_ids", "attention_mask", "pixel_values", "embodied_positions", "image_grid_thw")
        }
        if STATE in processed:
            sample[STATE] = processed[STATE].squeeze(1)
        sample[NOISE] = torch.zeros(1, self.config.chunk_size, self.config.action_dim, device=self.device)
        return sample

    def _openvino_convert_step(self, **kwargs: Any) -> Any:  # noqa: ANN401
        import openvino  # noqa: PLC0415

        sample = dict(kwargs["input_sample"])
        grid = sample.pop("image_grid_thw")
        shapes = [
            openvino.PartialShape([1, -1])
            if name in {"input_ids", "attention_mask"}
            else openvino.PartialShape(tensor.shape)
            for name, tensor in sample.items()
        ]
        model = VLAJEPAOpenVINOModel(
            cast("VLAJEPAModel", self.model),
            cast("VLAJEPAConfig", self.config),
            grid,
        ).eval()
        # Copy constants because the export wrapper and its buffers are temporary.
        export_kwargs = {"share_weights": False, **kwargs["extra_export_kwargs"]}
        converted = openvino.convert_model(
            model,
            example_input={"batch": sample},
            input=shapes,
            **export_kwargs,
        )
        # Qwen3's residual stream exceeds f16's range (~1.6e5 > 65504), so devices that compile at
        # f16 (Intel GPU's default) must keep the language model in f32. "precise_0" is OpenVINO's
        # disable-f16-conversion marker; the vision tower and action head stay free to run in f16.
        text = [node for node in converted.get_ordered_ops() if _TEXT_NODE.match(node.get_friendly_name())]
        if not text:
            msg = "Could not find the Qwen language model in the traced OpenVINO graph."
            raise RuntimeError(msg)
        for node in text:
            node.get_rt_info()["precise_0"] = ""
        return converted

    @property
    def inputs_schema(self) -> list[InferenceFeature] | None:
        """Describe raw camera, state, and task inputs consumed by Runtime."""
        if self.model is None or self.config is None:
            return None
        schema = [
            InferenceFeature(
                name=_batch_key(feature),
                ftype=InferenceFeatureType(feature.ftype),
                shape=feature.shape or (),
                dtype=InferenceFeatureDtype.FLOAT32,
            )
            for feature in self.config.input_features
            if feature.ftype in {FeatureType.VISUAL, FeatureType.STATE}
        ]
        schema.append(
            InferenceFeature(
                name="task",
                ftype=InferenceFeatureType.LANGUAGE,
                shape=(),
                dtype=InferenceFeatureDtype.STRING,
            ),
        )
        return schema

    @property
    def outputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the full denormalized action chunk before Runtime trimming."""
        if self.model is None or self.config is None:
            return None
        return [
            InferenceFeature(
                name=ACTION,
                ftype=InferenceFeatureType.ACTION,
                shape=(self.config.chunk_size, self.config.action_dim),
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
        ]

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        """Configure Runtime normalization, denormalization, and chunk trimming.

        Raises:
            RuntimeError: If the policy has not been initialized.
        """
        if self.config is None or self.model is None:
            msg = "Cannot export an uninitialized VLA-JEPA policy."
            raise RuntimeError(msg)

        torch_postprocessors = []
        if self.config.n_action_steps != self.config.chunk_size:
            torch_postprocessors.append(
                ComponentSpec(type="action_chunk_trimmer", n_action_steps=self.config.n_action_steps),
            )

        ov_preprocessors = []
        state_norm = runtime_state_normalizer_spec(self.config)
        if state_norm is not None:
            ov_preprocessors.append(state_norm)
        ov_preprocessors.append(runtime_preprocessor_spec(cast("VLAJEPAPreprocessor", self._preprocessor)))

        ov_postprocessors = []
        action_denorm = runtime_action_denormalizer_spec(self.config)
        if action_denorm is not None:
            ov_postprocessors.append(action_denorm)
        if self.config.binarize_gripper:
            ov_postprocessors.append(
                ComponentSpec(
                    type="binary_gripper",
                    index=self.config.gripper_dim,
                    threshold=self.config.gripper_threshold,
                    open_command=-1.0,
                    close_command=1.0,
                ),
            )
        ov_postprocessors.extend(torch_postprocessors)

        return {
            ExportBackend.TORCH: TorchExportParameters(
                postprocessors_specs=torch_postprocessors,
            ),
            ExportBackend.OPENVINO: OpenVINOExportParameters(
                inputs=["input_ids", "attention_mask", "pixel_values", "embodied_positions"]
                + ([STATE] if any(f.ftype == FeatureType.STATE for f in self.config.input_features) else [])
                + [NOISE],
                outputs=[ACTION],
                preprocessors_specs=ov_preprocessors,
                postprocessors_specs=ov_postprocessors,
            ),
        }
