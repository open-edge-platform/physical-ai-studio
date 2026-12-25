# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""NVIDIA Isaac-GR00T N1.7 engine for Physical AI.

GR00T trains with its own upstream fine-tuning script in the pinned ``default``
environment. Native checkpoints package for the plugin's Runtime adapter. The
Robotics AI Suite enablement adds OpenVINO export in its own environment: the
same upstream commit with the Suite's verified patch series applied.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import (
    Enablement,
    Environment,
    Run,
    TrainHooks,
    TrainingEngine,
    prepare,
    run_cli,
    run_job,
    run_worker,
    visible_devices,
)

from physicalai_gr00t_policy_plugin import envs
from physicalai_gr00t_policy_plugin.envs import NATIVE, NNCF, OPENVINO, WORKER_DIR
from physicalai_gr00t_policy_plugin.runtime.descriptor import (
    BACKEND as FRAMEWORK,
)
from physicalai_gr00t_policy_plugin.runtime.descriptor import (
    FORMAT_NATIVE,
    FORMAT_OPENVINO,
    POLICY,
    RUN_INFO_NAME,
    IoSpec,
)

from .config import FinetuneConfig, config_schema, from_settings, to_argv
from .packaging import processor_modality_config, read_run, record_run, write_native_package, write_openvino_package

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai_gr00t_policy_plugin.runtime.descriptor import BinaryGripper

BACKBONE_SOURCE_ENV = "PHYSICALAI_GR00T_BACKBONE_SOURCE"
_PRECISIONS = ("fp16", "fp32", "int8")

OPENVINO_ENABLEMENT = Enablement(
    name=OPENVINO.name or "robotics-ai-suite-openvino",
    provides={POLICY: {"export": (FORMAT_OPENVINO,)}},
    upstream=(
        f"{envs.UPSTREAM.repository}@{envs.UPSTREAM.revision} + "
        f"{envs.ROBOTICS_AI_SUITE_OPENVINO.repository}@"
        f"{envs.ROBOTICS_AI_SUITE_OPENVINO.revision}:"
        f"{envs.ROBOTICS_AI_SUITE_OPENVINO.directory}"
    ),
    env=OPENVINO,
)


class Gr00tEngine(TrainingEngine):
    """Train, package, and export NVIDIA Isaac-GR00T N1.7 policies."""

    framework: ClassVar[str] = FRAMEWORK
    env: ClassVar[Environment | None] = NATIVE
    stock_export_formats: ClassVar[tuple[str, ...]] = (FORMAT_NATIVE,)
    enablements: ClassVar[tuple[Enablement, ...]] = (OPENVINO_ENABLEMENT,)

    def __init__(
        self,
        *,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        device: str = "auto",
        backbone_source: str | None = None,
    ) -> None:
        """Create an engine.

        Args:
            interpreter: User-managed interpreter for the ``default`` environment.
            project: Isaac-GR00T checkout used by *interpreter*.
            device: ``auto``, ``cuda``, or ``cuda:N``; GR00T fine-tuning requires CUDA and
                runs on one GPU: ``cuda:N``, or else the first one ``CUDA_VISIBLE_DEVICES`` lists.
            backbone_source: Development-only replacement for the checkpoint's backbone
                repository, for when the upstream backbone repository is unavailable;
                packages record the substitution. ``PHYSICALAI_GR00T_BACKBONE_SOURCE``
                also sets it.
        """
        self._interpreter = interpreter
        self._project = project
        self._env = visible_devices(device)
        if backbone_source:
            self._env[BACKBONE_SOURCE_ENV] = backbone_source

    def train(self, config: FinetuneConfig | Sequence[str], hooks: TrainHooks | None = None) -> Run:
        """Fine-tune with upstream ``launch_finetune.py`` in the ``default`` environment.

        Args:
            config: Upstream ``FinetuneConfig``, or native ``launch_finetune.py`` argument tokens.
            hooks: Optional progress and cancellation hooks.

        Returns:
            The native output directory and final checkpoint.
        """
        argv = to_argv(config) if isinstance(config, FinetuneConfig) else [str(token) for token in config]
        run = run_worker(
            NATIVE,
            WORKER_DIR,
            handler="gr00t_train_worker",
            kwargs={"argv": argv},
            device="cuda",
            hooks=hooks,
            accelerator="cuda",
            interpreter=self._interpreter,
            project=self._project,
            extra_env=dict(self._env),
        )
        if run.checkpoint is not None and (run.checkpoint / RUN_INFO_NAME).is_file():
            record_run(run.checkpoint, {"environment": envs.provenance(NATIVE)}, filename=RUN_INFO_NAME)
        return run

    @classmethod
    def cli(cls, argv: Sequence[str], *, interpreter: str | Path | None = None) -> int:
        """Run upstream ``launch_finetune.py`` with inherited streams and exit status.

        Returns:
            The native command's exit status.
        """
        return run_cli(
            NATIVE,
            argv,
            entrypoint=WORKER_DIR,
            handler="gr00t_train_worker",
            accelerator="cuda",
            interpreter=interpreter,
        )

    @classmethod
    def run(
        cls,
        settings: Mapping[str, Any],
        *,
        dataset: Path,
        output_dir: Path,
        device: str,
        hooks: TrainHooks | None = None,
        interpreter: str | Path | None = None,
    ) -> Run:
        """Run headless fine-tuning with Studio-owned dataset, output, and device.

        Returns:
            The native output directory and final checkpoint.
        """
        config = from_settings(settings, dataset=dataset, output_dir=output_dir)
        return cls(interpreter=interpreter, device=device).train(config, hooks)

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = FORMAT_NATIVE,
        **options: Any,  # ruff: ignore[any-type]  # Forwarded to export_native / export_openvino.
    ) -> Path:
        """Package a native checkpoint for Runtime, natively or through OpenVINO.

        Args:
            source: Native run or checkpoint directory.
            output_path: New Runtime package directory.
            backend: ``native`` (default) or ``openvino``.
            **options: Backend-specific options forwarded to :meth:`export_native` or :meth:`export_openvino`.

        Returns:
            The Runtime package directory.

        Raises:
            ValueError: If *backend* is not ``native`` or ``openvino``.
        """
        if backend in {None, FORMAT_NATIVE}:
            return cls.export_native(source, output_path, **options)
        if backend == FORMAT_OPENVINO:
            return cls.export_openvino(source, output_path, **options)
        msg = f"GR00T exports 'native' or 'openvino', got {backend!r}."
        raise ValueError(msg)

    @classmethod
    def export_native(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        *,
        dataset_path: str | Path | None = None,
        embodiment_tag: str | None = None,
        n_action_steps: int | None = None,
        gripper: BinaryGripper | None = None,
        cameras: Mapping[str, str] | None = None,
    ) -> Path:
        """Package the native checkpoint for PyTorch inference through Runtime.

        Args:
            source: Native run or checkpoint directory, including upstream-released checkpoints.
            output_path: New Runtime package directory.
            dataset_path: Dataset whose ``meta/modality.json`` defines the I/O mapping;
                defaults to the training dataset.
            embodiment_tag: Required for checkpoints not trained by this plugin.
            n_action_steps: Run only the first *n* actions of each predicted chunk, then predict
                again; by default Runtime runs the whole chunk.
            gripper: Binary gripper command to send in place of the gripper prediction, such as
                :data:`~physicalai_gr00t_policy_plugin.runtime.descriptor.LIBERO_GRIPPER`.
            cameras: New names for the dataset's cameras, as the robot or simulator names them,
                such as ``{"wrist_image": "image2"}``; cameras left out keep their name.

        Returns:
            The Runtime package directory.
        """
        checkpoint = _checkpoint(source)
        run_info = _run_info(checkpoint, embodiment_tag)
        return write_native_package(
            checkpoint,
            Path(output_path),
            io=_io_spec(checkpoint, run_info, dataset_path, cameras),
            run_info=run_info,
            environment=envs.provenance(NATIVE),
            n_action_steps=n_action_steps,
            gripper=gripper,
        )

    @classmethod
    def export_openvino(  # Mirrors the Suite exporter's options.
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        *,
        precision: str = "fp16",
        llm_lang_tokens: int | None = 64,
        dataset_path: str | Path | None = None,
        embodiment_tag: str | None = None,
        interpreter: str | Path | None = None,
        project: str | Path | None = None,
        n_action_steps: int | None = None,
        gripper: BinaryGripper | None = None,
        cameras: Mapping[str, str] | None = None,
    ) -> Path:
        """Export with the Robotics AI Suite single-IR OpenVINO path.

        Args:
            source: Native run or checkpoint directory, including upstream-released checkpoints.
            output_path: New Runtime package directory.
            precision: Weights of the IR: ``fp16`` (Suite default), ``fp32``, or ``int8``, which is
                half the size of ``fp16`` and predicts faster on an Intel GPU.
            llm_lang_tokens: Language tokens reserved in the static LLM sequence.
            dataset_path: Dataset that supplies representative capture inputs and
                the I/O mapping; defaults to the training dataset.
            embodiment_tag: Required for checkpoints not trained by this plugin.
            interpreter: User-managed interpreter for the patched environment.
            project: Patched checkout used by *interpreter*.
            n_action_steps: Run only the first *n* actions of each predicted chunk, then predict
                again; by default Runtime runs the whole chunk.
            gripper: Binary gripper command to send in place of the gripper prediction, such as
                :data:`~physicalai_gr00t_policy_plugin.runtime.descriptor.LIBERO_GRIPPER`.
            cameras: New names for the dataset's cameras, as the robot or simulator names them,
                such as ``{"wrist_image": "image2"}``; cameras left out keep their name.

        Returns:
            The Runtime package directory.

        Raises:
            ValueError: If *precision* is not one of the above.
        """
        if precision not in _PRECISIONS:
            msg = f"GR00T exports OpenVINO weights as {', '.join(_PRECISIONS)}, got {precision!r}."
            raise ValueError(msg)
        checkpoint = _checkpoint(source)
        run_info = _run_info(checkpoint, embodiment_tag)
        io = _io_spec(checkpoint, run_info, dataset_path, cameras)
        sample = Path(dataset_path or run_info["dataset_path"]).expanduser().resolve()

        def export(ov_dir: Path) -> dict[str, Any]:
            int8 = precision == "int8"
            return run_job(
                OPENVINO,
                WORKER_DIR,
                "export",
                handler="gr00t_export_worker",
                kwargs={
                    "model_path": str(checkpoint),
                    "dataset_path": str(sample),
                    "embodiment_tag": run_info["embodiment_tag"],
                    "output_dir": str(ov_dir),
                    "precision": "fp16" if int8 else precision,
                    "nncf_python": str(prepare(NNCF, "cpu").python) if int8 else None,
                    "llm_lang_tokens": llm_lang_tokens,
                    "device": "cpu",
                },
                device="cpu",
                accelerator="cpu",
                interpreter=interpreter,
                project=project,
            )

        return write_openvino_package(
            export,
            Path(output_path),
            checkpoint=checkpoint,
            io=io,
            run_info=run_info,
            environment=envs.provenance(OPENVINO),
            n_action_steps=n_action_steps,
            gripper=gripper,
        )

    @classmethod
    def environments(cls) -> tuple[Environment, ...]:
        """Return the engine's environments, with the one that compresses weights to INT8.

        Returns:
            Declared environments.
        """
        return (*super().environments(), NNCF)

    @classmethod
    def policies(cls) -> list[str]:
        """Return the policy identifiers this engine provides.

        Returns:
            ``["gr00t_n1d7"]``.
        """
        return [POLICY]

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Return the JSON schema of the native fine-tuning settings.

        Returns:
            JSON schema for upstream ``FinetuneConfig`` without Studio-owned paths.

        Raises:
            ValueError: If *policy* is not provided by this engine.
        """
        if policy != POLICY:
            msg = f"Unknown {FRAMEWORK} policy {policy!r}."
            raise ValueError(msg)
        return config_schema()


def _checkpoint(source: Run | str | Path) -> Path:
    checkpoint = Gr00tEngine.checkpoint_path(source)
    if not (checkpoint / "config.json").is_file():
        msg = f"No GR00T checkpoint (config.json) in {checkpoint}."
        raise FileNotFoundError(msg)
    return checkpoint


def _run_info(checkpoint: Path, embodiment_tag: str | None) -> dict[str, Any]:
    run_info = read_run(checkpoint, filename=RUN_INFO_NAME)
    if embodiment_tag is not None:
        run_info["embodiment_tag"] = embodiment_tag
    if not run_info.get("embodiment_tag"):
        msg = "Pass embodiment_tag for checkpoints that were not trained by this plugin."
        raise ValueError(msg)
    if "backbone_source" not in run_info:
        config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        run_info["backbone_source"] = config.get("model_name")
    return run_info


def _io_spec(
    checkpoint: Path,
    run_info: Mapping[str, Any],
    dataset_path: str | Path | None,
    cameras: Mapping[str, str] | None,
) -> IoSpec:
    dataset = dataset_path or run_info.get("dataset_path")
    if not dataset:
        msg = "Pass dataset_path so the package can record the dataset's modality mapping."
        raise ValueError(msg)
    modality = Path(dataset).expanduser() / "meta" / "modality.json"
    if not modality.is_file():
        msg = f"Dataset modality file not found: {modality}"
        raise FileNotFoundError(msg)
    io = IoSpec.from_modality_json(modality)
    video_keys = _processor_video_keys(checkpoint, str(run_info["embodiment_tag"]))
    if video_keys is not None and set(io.cameras) != set(video_keys):
        if len(io.cameras) != len(video_keys) or len(set(video_keys)) != len(video_keys):
            msg = (
                f"Dataset video keys {list(io.cameras)} do not match the model's "
                f"{video_keys}; counts must match for positional mapping."
            )
            raise ValueError(msg)
        io = dataclasses.replace(io, cameras=dict(zip(video_keys, io.cameras.values(), strict=True)))
    return _rename_cameras(io, cameras) if cameras else io


def _rename_cameras(io: IoSpec, names: Mapping[str, str]) -> IoSpec:
    known = set(io.cameras.values())
    if unknown := sorted(set(names) - known):
        msg = f"Cannot rename cameras {unknown}: the dataset has {sorted(known)}."
        raise ValueError(msg)
    if not all(isinstance(name, str) and name for name in names.values()):
        msg = f"Camera names must be non-empty strings, got {dict(names)}."
        raise ValueError(msg)
    if len({names.get(camera, camera) for camera in known}) != len(known):
        msg = f"Renaming cameras {dict(names)} would give two of {sorted(known)} the same name."
        raise ValueError(msg)
    return dataclasses.replace(io, cameras={key: names.get(camera, camera) for key, camera in io.cameras.items()})


def _processor_video_keys(checkpoint: Path, embodiment_tag: str) -> list[str] | None:
    entry = processor_modality_config(checkpoint, embodiment_tag)
    video = entry.get("video") if isinstance(entry, Mapping) else None
    keys = video.get("modality_keys") if isinstance(video, Mapping) else None
    return keys if isinstance(keys, list) and all(isinstance(key, str) for key in keys) else None


__all__ = ["BACKBONE_SOURCE_ENV", "NATIVE", "OPENVINO", "OPENVINO_ENABLEMENT", "FinetuneConfig", "Gr00tEngine"]
