# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""DM0.5 policy - Lightning wrapper for inference and OpenVINO export."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
from physicalai.inference.data import InferenceFeature, InferenceFeatureDtype, InferenceFeatureType
from physicalai.inference.manifest import ComponentSpec

from physicalai.data.constants import NOISE, TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK
from physicalai.data.observation import ACTION, IMAGES, STATE, TASK
from physicalai.export import ExportablePolicyMixin, ExportBackend
from physicalai.export.backends import ExportParameters, OpenVINOExportParameters
from physicalai.policies.base import Policy

from .config import DM05Config
from .model import DM05Model, make_dm05_backbone_configs
from .preprocessor import DM05Postprocessor, DM05Preprocessor, default_prompt_length, stats_to_features
from .pretrained_utils import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    PROCESSOR_SUBFOLDER,
    build_dataset_stats,
    load_dm05_weights,
    load_json,
    pretrained_config_overrides,
    resolve_pretrained_dir,
)

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedTokenizerBase

    from physicalai.data import Observation

logger = logging.getLogger(__name__)

_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
_IMAGE_PREFIX = "observation.images."


def _load_tokenizer(checkpoint_dir: Path | None) -> PreTrainedTokenizerBase:
    """Load the Gemma3 tokenizer shipped in a DM0.5 checkpoint.

    Args:
        checkpoint_dir: Local checkpoint directory, or ``None`` to use the
            pinned default checkpoint (all DM0.5 checkpoints share the tokenizer).

    Returns:
        The tokenizer.
    """
    from transformers import AutoTokenizer  # noqa: PLC0415

    if checkpoint_dir is not None:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir / PROCESSOR_SUBFOLDER)  # nosec B615  # local directory
        return cast("PreTrainedTokenizerBase", tokenizer)
    # Hardcoded first-party repo pinned to a commit SHA.
    tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
        DEFAULT_REPO_ID,
        subfolder=PROCESSOR_SUBFOLDER,
        revision=DEFAULT_REVISION,
    )
    return cast("PreTrainedTokenizerBase", tokenizer)


def _stats_camera_names(dataset_stats: dict[str, dict[str, Any]]) -> list[str]:
    return sorted(key.removeprefix(_IMAGE_PREFIX) for key in dataset_stats if key.startswith(_IMAGE_PREFIX))


class DM05(ExportablePolicyMixin, Policy):
    """DM0.5 flow-matching VLA from Dexmal, for inference and OpenVINO export.

    DM0.5 pairs a Gemma3-4B vision-language model with a 34-layer Gemma3 action
    expert. The prompt and all cameras are encoded once into a KV cache, then
    the expert integrates the action flow over ``num_inference_steps`` Euler steps.

    Physical AI Studio loads LeRobot DM0.5 checkpoints such as
    ``lerobot/dm05_libero``. Training is not supported: fine-tune with LeRobot,
    then load the result here. Export supports OpenVINO only.

    Args:
        pretrained_name_or_path: Local LeRobot checkpoint directory or Hugging Face
            repo id. ``lerobot/dm05_libero`` defaults to a pinned revision; other
            repos need ``revision``. When ``None``, the model is built from
            ``dataset_stats`` without pretrained weights. Defaults to ``None``.
        revision: 40-character commit SHA for Hub downloads. Defaults to ``None``.
        dtype: Weight precision: ``"bfloat16"`` or ``"float32"``. Defaults to ``"bfloat16"``.
        chunk_size: Predicted action steps. Read from the checkpoint when loading
            one. Defaults to 10.
        n_action_steps: Steps executed before re-planning. ``None`` keeps the
            checkpoint value (or ``chunk_size``). Defaults to ``None``.
        max_action_dim: Core model action dimension. Read from the checkpoint
            when loading one. Defaults to 32.
        num_inference_steps: Euler steps. ``None`` keeps the checkpoint value
            (or 10). Defaults to ``None``.
        image_resolution: Vision input ``(height, width)``. Defaults to ``(448, 448)``.
        tokenizer_max_length: Fixed prompt length in tokens. ``None`` sizes it
            for the camera count (640 for two cameras), capped at the
            checkpoint's limit. Defaults to ``None``.
        add_state: Whether the prompt includes the discretized state. Read from
            the checkpoint when loading one. Defaults to ``False``.
        default_task: Prompt used when an observation has none. Defaults to
            ``"Execute the robot action."``.
        camera_names: Cameras in prompt order, without the
            ``observation.images.`` prefix. Read from the checkpoint when loading
            one; otherwise the ``dataset_stats`` cameras, sorted. Defaults to ``()``.
        camera_labels: Prompt label per camera. Derived from camera names when
            empty. Defaults to ``()``.
        use_random_input_noise: Start from Gaussian noise (``True``) or zeros.
            Defaults to ``True``.
        dataset_stats: Dataset stats for building the model without a checkpoint
            (``observation.state``, ``action`` and ``observation.images.*``
            entries). Defaults to ``None``.
        **hub_kwargs: Extra ``huggingface_hub.snapshot_download`` options such as
            ``cache_dir``, ``token`` or ``local_files_only``.

    Examples:
        >>> from physicalai.policies import DM05
        >>> policy = DM05(pretrained_name_or_path="lerobot/dm05_libero")
        >>> actions = policy.predict_action_chunk(observation)  # (B, 10, 7)
        >>> policy.export("exports/dm05", backend="openvino")
    """

    def __init__(
        self,
        pretrained_name_or_path: str | Path | None = None,
        *,
        revision: str | None = None,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        chunk_size: int = 10,
        n_action_steps: int | None = None,
        max_action_dim: int = 32,
        num_inference_steps: int | None = None,
        image_resolution: tuple[int, int] = (448, 448),
        tokenizer_max_length: int | None = None,
        add_state: bool = False,
        default_task: str = "Execute the robot action.",
        camera_names: tuple[str, ...] = (),
        camera_labels: tuple[str, ...] = (),
        use_random_input_noise: bool = True,
        dataset_stats: dict[str, dict[str, Any]] | None = None,
        **hub_kwargs: Any,  # noqa: ANN401
    ) -> None:
        """Initialize the DM0.5 policy.

        Raises:
            ValueError: If neither ``pretrained_name_or_path`` nor ``dataset_stats`` is given.
        """
        config_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "chunk_size": chunk_size,
            "max_action_dim": max_action_dim,
            "image_resolution": tuple(image_resolution),
            "add_state": add_state,
            "default_task": default_task,
            "camera_names": tuple(camera_names),
            "camera_labels": tuple(camera_labels),
            "use_random_input_noise": use_random_input_noise,
        }
        checkpoint_dir = None
        prompt_limit = None
        if pretrained_name_or_path is not None:
            checkpoint_dir = resolve_pretrained_dir(pretrained_name_or_path, revision=revision, **hub_kwargs)
            hf_config = load_json(checkpoint_dir / "config.json")
            config_kwargs.update(pretrained_config_overrides(checkpoint_dir, hf_config))
            dataset_stats = build_dataset_stats(checkpoint_dir, hf_config)
            limit = hf_config.get("tokenizer_max_length")
            prompt_limit = limit if isinstance(limit, int) and not isinstance(limit, bool) else None
        elif dataset_stats is None:
            msg = "DM05 needs pretrained_name_or_path or dataset_stats."
            raise ValueError(msg)
        if tokenizer_max_length is None:
            num_cameras = len(config_kwargs["camera_names"]) or len(_stats_camera_names(dataset_stats))
            tokenizer_max_length = default_prompt_length(num_cameras)
            if prompt_limit is not None:
                tokenizer_max_length = min(tokenizer_max_length, prompt_limit)
        config_kwargs["tokenizer_max_length"] = tokenizer_max_length
        if n_action_steps is not None:
            config_kwargs["n_action_steps"] = n_action_steps
        else:
            config_kwargs.setdefault("n_action_steps", config_kwargs["chunk_size"])
        if num_inference_steps is not None:
            config_kwargs["num_inference_steps"] = num_inference_steps

        self.config = DM05Config(**config_kwargs)
        super().__init__(n_action_steps=self.config.n_action_steps)
        self.save_hyperparameters(ignore=["pretrained_name_or_path", "revision", "hub_kwargs"])
        for key, value in self.config.__dict__.items():
            self.hparams[key] = value
        self.hparams["dataset_stats"] = dataset_stats

        self._dataset_stats = dataset_stats
        self.model: DM05Model | None = None  # pyrefly: ignore[bad-override-mutable-attribute]
        self._preprocessor: DM05Preprocessor | None = None  # pyrefly: ignore[bad-override-mutable-attribute]
        self._postprocessor: DM05Postprocessor | None = None
        self._initialize_model(dataset_stats, checkpoint_dir)

    @property
    def camera_names(self) -> list[str]:
        """Camera names in prompt order, e.g. ``["front", "wrist"]``."""
        return list(self.config.camera_names) or _stats_camera_names(self._dataset_stats or {})

    def _initialize_model(self, dataset_stats: dict[str, dict[str, Any]], checkpoint_dir: Path | None) -> None:
        """Build the model and processors, and load weights from ``checkpoint_dir``.

        Raises:
            ValueError: If the stats have no action entry or no camera.
        """
        if ACTION not in dataset_stats or not self.camera_names:
            msg = "dataset_stats needs an 'action' entry and at least one 'observation.images.*' entry."
            raise ValueError(msg)
        if missing := [name for name in self.camera_names if f"{_IMAGE_PREFIX}{name}" not in dataset_stats]:
            msg = f"camera_names {missing} have no 'observation.images.*' entry in dataset_stats."
            raise ValueError(msg)
        action_dim = int(cast("tuple[int, ...]", dataset_stats[ACTION]["shape"])[-1])
        vlm_config, expert_config = make_dm05_backbone_configs(image_size=self.config.image_resolution[0])
        self.model = DM05Model(
            vlm_config,
            expert_config,
            action_dim=action_dim,
            chunk_size=self.config.chunk_size,
            max_action_dim=self.config.max_action_dim,
            num_inference_steps=self.config.num_inference_steps,
            use_random_input_noise=self.config.use_random_input_noise,
            dtype=_DTYPES[self.config.dtype],
        )
        if checkpoint_dir is not None:
            load_dm05_weights(self.model, checkpoint_dir / "model.safetensors")
        self.model.eval()

        features = stats_to_features(dataset_stats)
        self._preprocessor = DM05Preprocessor(
            _load_tokenizer(checkpoint_dir),
            self.camera_names,
            camera_labels=self.config.camera_labels,
            features=features,
            image_resolution=self.config.image_resolution,
            image_seq_length=cast("int", vlm_config.mm_tokens_per_image),
            max_token_len=self.config.tokenizer_max_length,
            add_state=self.config.add_state,
            default_task=self.config.default_task,
        )
        self._postprocessor = DM05Postprocessor(features)

    def forward(self, batch: Observation) -> torch.Tensor:
        """Predict an action chunk.

        Returns:
            Denormalized actions ``(B, chunk_size, action_dim)``.

        Raises:
            NotImplementedError: In training mode.
        """
        if self.training:
            msg = "DM0.5 is inference-only in Physical AI Studio; fine-tune it with LeRobot."
            raise NotImplementedError(msg)
        return self.predict_action_chunk(batch)

    @torch.no_grad()
    def predict_action_chunk(self, batch: Observation) -> torch.Tensor:
        """Predict a chunk of actions from an observation.

        Args:
            batch: Observation with one image per camera in ``[0, 1]``, an
                optional task, and the state when ``add_state`` is set.

        Returns:
            Denormalized actions ``(B, chunk_size, action_dim)``.

        Raises:
            ValueError: If the model is not initialized.
        """
        if self.model is None or self._preprocessor is None or self._postprocessor is None:
            msg = "Model is not initialized"
            raise ValueError(msg)
        processed = self._preprocessor(batch.to(self.device).to_dict())
        actions = self.model.predict_action_chunk(processed)
        return self._postprocessor({ACTION: actions})[ACTION]

    def training_step(self, batch: Observation, batch_idx: int) -> torch.Tensor:  # noqa: PLR6301
        """Training is not supported.

        Raises:
            NotImplementedError: Always.
        """
        del batch, batch_idx
        msg = "DM0.5 is inference-only in Physical AI Studio; fine-tune it with LeRobot."
        raise NotImplementedError(msg)

    @staticmethod
    def get_supported_export_backends() -> list[str | ExportBackend]:
        """Get the export backends supported by the policy.

        Returns:
            ``[ExportBackend.OPENVINO]``.
        """
        return [ExportBackend.OPENVINO]

    @property
    def inputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the observation fields an exported model consumes.

        Returns:
            One visual feature per camera, the task, the start noise when
            ``use_random_input_noise`` is set, and the state when ``add_state``
            is set. ``None`` before the model is built.
        """
        if self.model is None or self._dataset_stats is None:
            return None
        names = self.camera_names
        schema = [
            InferenceFeature(
                ftype=InferenceFeatureType.VISUAL,
                shape=cast("tuple", self._dataset_stats[f"{_IMAGE_PREFIX}{name}"]["shape"]),
                name=IMAGES if len(names) == 1 else f"{IMAGES}.{name}",
                dtype=InferenceFeatureDtype.FLOAT32,
            )
            for name in names
        ]
        if self.config.add_state:
            schema.append(
                InferenceFeature(
                    ftype=InferenceFeatureType.STATE,
                    shape=cast("tuple", self._dataset_stats[f"observation.{STATE}"]["shape"]),
                    name=STATE,
                    dtype=InferenceFeatureDtype.FLOAT32,
                ),
            )
        schema.append(
            InferenceFeature(
                ftype=InferenceFeatureType.LANGUAGE,
                shape=(),
                name=TASK,
                dtype=InferenceFeatureDtype.STRING,
            ),
        )
        # The start noise is a graph input: OpenVINO's GPU plugin repeats in-graph random values.
        if self.config.use_random_input_noise:
            schema.append(
                InferenceFeature(
                    ftype=InferenceFeatureType.COMMON,
                    shape=(self.config.chunk_size, self.config.max_action_dim),
                    name=NOISE,
                    dtype=InferenceFeatureDtype.FLOAT32,
                ),
            )
        return schema

    @property
    def outputs_schema(self) -> list[InferenceFeature] | None:
        """Describe the exported model output.

        Returns:
            A single ``action`` feature of shape ``(chunk_size, action_dim)``, or
            ``None`` before the model is built.
        """
        if self.model is None or self._dataset_stats is None:
            return None
        action_shape = cast("tuple", self._dataset_stats[ACTION]["shape"])
        return [
            InferenceFeature(
                ftype=InferenceFeatureType.ACTION,
                shape=(self.config.chunk_size, *action_shape),
                name=ACTION,
                dtype=InferenceFeatureDtype.FLOAT32,
            ),
        ]

    @property
    def extra_export_args(self) -> dict[str, ExportParameters]:
        """OpenVINO export parameters and the Runtime pre/postprocessing pipeline.

        The manifest runs ``normalize`` (only with ``add_state``), the
        :class:`~physicalai.policies.dm05.inference.DM05InferencePreprocessor`
        (prompt, images and start noise), then the exported OpenVINO tokenizer.
        Actions are denormalized and trimmed to ``n_action_steps``.

        Returns:
            ``{"openvino": OpenVINOExportParameters}``.

        Raises:
            ValueError: If dataset stats are not available.
        """
        if self._dataset_stats is None:
            msg = "Dataset stats are required for export."
            raise ValueError(msg)

        preprocessors: list[ComponentSpec] = []
        if self.config.add_state:
            preprocessors.append(
                ComponentSpec(
                    type="normalize",
                    stats={STATE: self._dataset_stats[f"observation.{STATE}"]},
                    mode="quantiles",
                ),
            )
        noise_shape = None
        if self.config.use_random_input_noise:
            noise_shape = [self.config.chunk_size, self.config.max_action_dim]
        preprocessors.extend([
            ComponentSpec(
                class_path="physicalai.policies.dm05.inference.DM05InferencePreprocessor",
                init_args={
                    "camera_names": self.camera_names,
                    "camera_labels": list(self.config.camera_labels),
                    "image_resolution": list(self.config.image_resolution),
                    "image_seq_length": self._preprocessor.image_seq_length if self._preprocessor else 256,
                    "add_state": self.config.add_state,
                    "default_task": self.config.default_task,
                    "noise_shape": noise_shape,
                },
            ),
            ComponentSpec(type="ov_tokenizer", artifact="tokenizer.xml"),
        ])
        postprocessors = [
            ComponentSpec(type="denormalize", stats={ACTION: self._dataset_stats[ACTION]}, mode="quantiles"),
        ]
        if self.config.chunk_size != self.config.n_action_steps:
            postprocessors.append(ComponentSpec(type="action_chunk_trimmer", n_action_steps=self.config.n_action_steps))

        return {
            "openvino": OpenVINOExportParameters(
                inputs=[TOKENIZED_PROMPT, TOKENIZED_PROMPT_MASK, IMAGES, NOISE],
                outputs=[ACTION],
                compress_to_fp16=True,
                via_onnx=False,
                export_tokenizer=True,
                exporter_kwargs={},
                preprocessors_specs=preprocessors,
                postprocessors_specs=postprocessors,
            ),
        }
