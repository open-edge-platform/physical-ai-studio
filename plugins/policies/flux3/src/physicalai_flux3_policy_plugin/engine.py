# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Action engine: Black Forest Labs' own trainer in a locked worker environment.

The worker project under ``envs/default/`` pins ``flux-action`` to an upstream commit together with the
Torch/CUDA/NATTEN triple its video VAE needs. Nothing from ``flux-action`` is imported on the host.

``physicalai train flux3 --dataset-path ... --output-dir ...`` fine-tunes the base model on a LeRobot
dataset with upstream's SO-101 recipe (``recipes/so101.json``, copied unchanged from the pinned commit);
any other first argument, such as ``index-lerobot`` or ``export-checkpoint``, runs that native command.
"""

from __future__ import annotations

import argparse
import json
import operator
import re
from collections.abc import Mapping
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import (
    Environment,
    Run,
    TrainingEngine,
    copy_files,
    run_cli,
    run_job,
    run_worker,
    staged_package,
    visible_devices,
)
from physicalai.isolate import environment_record

from .envs import ENV, WORKER_FILE

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai.engine import TrainHooks

FRAMEWORK = "flux3"
POLICY = "flux3_action"
ARTIFACT_NAME = f"{POLICY}.flux3"
PACKAGE_FORMAT_VERSION = 1
DEFAULT_FRAME_HW: tuple[int, int] = (256, 256)
DEFAULT_SAMPLER: dict[str, Any] = {
    "sampler": "euler",
    "num_inference_steps": 4,
    "sampler_shift": 6.93,
    "guidance_scale": 3.0,
}
_VALID_EXPORT_DTYPES = frozenset({"bfloat16", "float32", "keep"})
_STEP_DIR = re.compile(r"step-(\d+)")
_PACKAGE = resources.files("physicalai_flux3_policy_plugin")
_SETTINGS = frozenset({"config", "overrides", "cameras", "index"})
RECIPE = _PACKAGE / "recipes" / "so101.json"
BASE_MODEL = "black-forest-labs/flux-3-action-base"
# Upstream's LR phases (frozen trunk, trunk warmup, heads warmup) are sized for 30k steps; shorter runs
# scale them as upstream's docs do for 3000 steps (200 / 600 / 200), or the trunk never unfreezes.
# Tuple entries are (floor, cap, divisor); upstream requires positive warmup steps (frozen_steps may be 0).
_SCHEDULE = {
    "frozen_steps": (0, 1000, 15),
    "trunk_warmup_steps": (1, 2000, 5),
    "heads_warmup_steps": (1, 1000, 15),
}


class Flux3Engine(TrainingEngine):
    """Train FLUX 3 Action with ``flux-action``'s own trainer and export its standalone policy."""

    framework: ClassVar[str] = FRAMEWORK
    env: ClassVar[Environment | None] = ENV
    stock_export_formats: ClassVar[tuple[str, ...]] = ("native",)

    @classmethod
    def cli(cls, argv: Sequence[str], *, interpreter: str | Path | None = None) -> int:
        """Fine-tune with the SO-101 recipe, or run a native ``flux-action`` subcommand.

        ``--help`` lists the recipe options. A first argument that is not an option, such as
        ``index-lerobot``, ``train`` or ``export-checkpoint``, runs that ``flux-action`` command.

        Returns:
            The native command's exit status.
        """
        if argv and not argv[0].startswith("-"):
            return run_cli(ENV, ["flux-action", *argv], accelerator="cuda", interpreter=interpreter)
        request = recipe_request(argv)  # Parse (and answer --help) before provisioning the environment.
        return run_cli(
            ENV,
            (),
            entrypoint=WORKER_FILE,
            kwargs={"request": request},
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
        """Index a LeRobot dataset and fine-tune on it, with Studio-owned dataset, output and device.

        Settings: ``config`` (a ``flux-action`` training JSON such as upstream's
        ``configs/so101/train.json``), ``cameras`` (policy stream to dataset video feature),
        optional ``overrides`` (``KEY=VALUE``, as ``flux-action train --override`` takes them) and
        optional ``index`` (keyword options of ``index-lerobot``, e.g. ``chunk_size``).
        ``source_root``, ``index_dir`` and ``output_dir`` always come from this call.

        Returns:
            The native output directory and its newest complete ``step-N`` checkpoint.
        """
        request = _request(settings, dataset=dataset, output_dir=output_dir)
        return run_worker(
            ENV,
            WORKER_FILE,
            kwargs={"request": request},
            device="cuda",
            hooks=hooks,
            accelerator="cuda",
            interpreter=interpreter,
            extra_env=visible_devices(device),
        )

    @classmethod
    def export(
        cls,
        source: Run | str | Path,
        output_path: str | Path,
        backend: str | None = "native",
        *,
        cameras: Mapping[str, str] | None = None,
        frame_hw: tuple[int, int] | None = None,
        sampler: Mapping[str, Any] | None = None,
        dtype: str = "bfloat16",
        interpreter: str | Path | None = None,
        video_vae_id: str | None = None,
        text_encoder_id: str | None = None,
        **options: Any,  # ruff: ignore[any-type]  # Matches TrainingEngine.export signature.
    ) -> Path:
        """Package a FLUX 3 checkpoint or standalone export for Physical AI Runtime.

        Accepts a :class:`Run` with a checkpoint, a training run directory containing
        ``step-N`` checkpoints, a ``step-N`` training checkpoint directory, or an
        already-exported standalone directory (``model.safetensors`` + ``config.json``).

        Returns:
            The completed Runtime package directory, loadable with ``InferenceModel``.

        Raises:
            ValueError: If *backend*, *dtype*, *cameras*, *frame_hw*, or extra options are invalid.
        """
        if backend not in {None, "native"}:
            msg = f"{FRAMEWORK} exports only the native format, got {backend!r}."
            raise ValueError(msg)
        if options:
            msg = f"{FRAMEWORK} native export does not accept extra options: {', '.join(sorted(options))}."
            raise ValueError(msg)
        if dtype not in _VALID_EXPORT_DTYPES:
            msg = f"Unsupported export dtype {dtype!r}; expected one of {sorted(_VALID_EXPORT_DTYPES)}."
            raise ValueError(msg)

        resolved_source, is_standalone, train_config = _resolve_export_source(source)
        explicit_cameras = _normalize_cameras(cameras) if cameras is not None else None
        resolved_frame_hw = _resolve_frame_hw(frame_hw, train_config)
        env_record = environment_record(ENV, accelerator="cuda")

        with staged_package(output_path, sources=(resolved_source,)) as package_root:
            artifact_dir = package_root / ARTIFACT_NAME
            model_dir = artifact_dir / "model"
            if is_standalone:
                copy_files(resolved_source, model_dir)
            else:
                model_dir.mkdir(parents=True, exist_ok=True)
                run_job(
                    ENV,
                    WORKER_FILE,
                    "export_checkpoint",
                    kwargs={
                        "checkpoint": str(resolved_source),
                        "output_dir": str(model_dir),
                        "dtype": dtype,
                    },
                    accelerator="cuda",
                    interpreter=interpreter,
                )

            model_config = _read_json_if_present(model_dir / "config.json")
            resolved_cameras = _resolve_cameras(explicit_cameras, train_config, model_config, resolved_source)
            resolved_sampler = _resolve_sampler(sampler, model_config)

            descriptor: dict[str, Any] = {
                "format_version": PACKAGE_FORMAT_VERSION,
                "policy": POLICY,
                "model_dir": "model",
                "environment": env_record,
                "cameras": resolved_cameras,
                "frame_hw": [resolved_frame_hw[0], resolved_frame_hw[1]],
                "sampler": resolved_sampler,
            }
            if video_vae_id is not None:
                descriptor["video_vae_id"] = video_vae_id
            if text_encoder_id is not None:
                descriptor["text_encoder_id"] = text_encoder_id

            (artifact_dir / "package.json").write_text(
                json.dumps(descriptor, indent=2) + "\n",
                encoding="utf-8",
            )
            _write_manifest(package_root)

        return Path(output_path).expanduser().resolve()

    @classmethod
    def policies(cls) -> list[str]:
        """Return the policy this engine provides.

        Returns:
            ``["flux3_action"]``.
        """
        return [POLICY]

    @classmethod
    def config_schema(cls, policy: str) -> dict[str, Any]:
        """Describe the headless settings accepted by :meth:`run`.

        Returns:
            JSON schema of the settings.

        Raises:
            ValueError: If *policy* is not provided by this engine.
        """
        if policy != POLICY:
            msg = f"Unknown {FRAMEWORK} policy {policy!r}."
            raise ValueError(msg)
        return {
            "type": "object",
            "required": ["config", "cameras"],
            "additionalProperties": False,
            "properties": {
                "config": {"type": "string"},
                "cameras": {"type": "object", "additionalProperties": {"type": "string"}, "minProperties": 1},
                "overrides": {"type": "array", "items": {"type": "string"}},
                "index": {"type": "object"},
            },
        }


def recipe_request(argv: Sequence[str]) -> dict[str, Any]:
    """Parse the recipe command line into a worker request.

    Returns:
        The worker request, with ``global_batch_size`` for the worker to split across GPUs.
    """
    parser = argparse.ArgumentParser(
        prog="physicalai train flux3",
        description="Fine-tune FLUX 3 Action on a local LeRobot dataset with upstream's SO-101 recipe. "
        "Trains on every visible GPU (torchrun when there are several); choose them with CUDA_VISIBLE_DEVICES. "
        "Native flux-action commands also work: physicalai train flux3 index-lerobot --help.",
    )
    parser.add_argument("--dataset-path", type=Path, required=True, help="LeRobot v2.1 or v3.0 dataset folder")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--camera",
        action="append",
        required=True,
        metavar="STREAM=FEATURE",
        help="policy stream and dataset video feature, in canvas order; the recipe uses "
        "scene=observation.images.<top camera> wrist=observation.images.<wrist camera>",
    )
    parser.add_argument(
        "--base-model-path",
        help=f"Hub repository or local folder with the base trunk, video VAE and text encoder (default {BASE_MODEL})",
    )
    parser.add_argument("--config", type=Path, help="flux-action training JSON (default: the SO-101 recipe)")
    parser.add_argument("--max-steps", type=int, help="optimizer updates (recipe: 10000)")
    parser.add_argument("--global-batch-size", type=int, help="windows per update across all GPUs (recipe: 32/GPU)")
    parser.add_argument("--save-steps", type=int, help="checkpoint every N updates (recipe: 500)")
    parser.add_argument("--save-total-limit", type=int, help="keep only the newest N checkpoints")
    parser.add_argument("--val-episodes", type=int, default=0, help="hold out the last N episodes")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="any training config field",
    )
    args = parser.parse_args(list(argv))

    overrides = ["shard_size=null"]  # Shard over every GPU in the run, however many are visible.
    base = args.base_model_path or (BASE_MODEL if args.config is None else None)
    if base is not None:
        local = Path(base).expanduser()
        # A local folder holds the files; otherwise flux-action reads repo_id:filename specs from the Hub.
        spec = f"{local.resolve()}/" if local.is_dir() else f"{base}:"
        overrides += [
            f"policy.trunk_weights={spec}flux-3-action-base.safetensors",
            f"policy.video_vae_id={spec}video_vae.safetensors",
            f"policy.text_encoder_id={spec}text_encoder",
        ]
    if args.max_steps is not None:
        overrides.append(f"steps={args.max_steps}")
        overrides += [
            f"{name}={max(floor, min(cap, args.max_steps // div))}" for name, (floor, cap, div) in _SCHEDULE.items()
        ]
    if args.save_steps is not None:
        overrides.append(f"checkpoint_every={args.save_steps}")
    if args.save_total_limit is not None:
        overrides += [f"keep_checkpoints={args.save_total_limit}", "keep_every=null"]
    cameras: dict[str, str] = {}
    for item in args.camera:
        stream, separator, feature = item.partition("=")
        if not separator or not stream or not feature:
            parser.error(f"--camera {item!r} is not STREAM=FEATURE")
        cameras[stream] = feature
    settings = {
        "config": args.config or str(RECIPE),
        "cameras": cameras,
        "overrides": [*overrides, *args.override],  # The user's overrides win.
        "index": {"val_episodes": args.val_episodes},
    }
    request = _request(settings, dataset=args.dataset_path, output_dir=args.output_dir)
    request["global_batch_size"] = args.global_batch_size
    return request


def _request(settings: Mapping[str, Any], *, dataset: Path, output_dir: Path) -> dict[str, Any]:
    """Validate the settings and build the worker request.

    Returns:
        The JSON request the worker reads from its only argument.

    Raises:
        TypeError: If ``config`` or ``index`` has the wrong type.
        ValueError: If a setting is unknown or malformed.
    """
    unknown = set(settings) - _SETTINGS
    if unknown:
        msg = f"Unknown {FRAMEWORK} settings {sorted(unknown)}; allowed: {sorted(_SETTINGS)}."
        raise ValueError(msg)
    if not isinstance(settings.get("config"), (str, Path)):
        msg = "Settings need config, the path of a flux-action training JSON."
        raise TypeError(msg)
    cameras = settings.get("cameras")
    if (
        not isinstance(cameras, dict)
        or not cameras
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in cameras.items())
    ):
        msg = "cameras must map each policy stream to a dataset video feature, e.g. {'wrist': 'observation.images.top'}"
        raise ValueError(msg)
    overrides = settings.get("overrides", [])
    if not isinstance(overrides, (list, tuple)) or any(not isinstance(v, str) or "=" not in v for v in overrides):
        msg = "overrides must be a list of KEY=VALUE strings."
        raise ValueError(msg)
    index = settings.get("index", {})
    if not isinstance(index, dict):
        msg = "index must be a mapping of index-lerobot options."
        raise TypeError(msg)
    output = output_dir.expanduser().absolute()
    return {
        "config": str(Path(settings["config"]).expanduser().resolve(strict=True)),
        "overrides": list(overrides),
        "cameras": dict(cameras),
        "index": dict(index),
        "source_root": str(dataset.expanduser().resolve(strict=True)),
        "index_dir": str(output / "index"),
        "output_dir": str(output),
    }


def _resolve_export_source(source: Run | str | Path) -> tuple[Path, bool, dict[str, Any] | None]:
    """Resolve *source* to ``(checkpoint_dir, is_standalone, train_config)``.

    Returns:
        Tuple of resolved checkpoint directory, whether it is already a standalone export,
        and parsed ``flux3_train.json`` metadata when available.

    Raises:
        ValueError: If *source* is not a valid FLUX 3 run or directory.
    """
    run_root: Path | None = None
    if isinstance(source, Run):
        if source.framework != FRAMEWORK or source.checkpoint is None:
            msg = f"Export needs a {FRAMEWORK} run with a checkpoint."
            raise ValueError(msg)
        if source.output_dir is not None:
            run_root = Path(source.output_dir).expanduser().resolve()
        raw = Path(source.checkpoint).expanduser().resolve(strict=True)
    else:
        raw = Path(source).expanduser().resolve(strict=True)

    if not raw.is_dir():
        msg = f"FLUX 3 export source is not a directory: {raw}"
        raise ValueError(msg)

    if _is_standalone_export(raw):
        candidates = [raw / "flux3_train.json", raw.parent / "flux3_train.json"]
        if run_root is not None:
            candidates.insert(0, run_root / "flux3_train.json")
        return raw, True, _first_json_object(candidates)

    step_dirs = _find_step_dirs(raw)
    if step_dirs:
        _, latest = max(step_dirs, key=operator.itemgetter(0))
        return latest, False, _read_json_if_present(raw / "flux3_train.json")

    candidates = [raw.parent / "flux3_train.json"]
    if run_root is not None:
        candidates.insert(0, run_root / "flux3_train.json")
    return raw, False, _first_json_object(candidates)


def _is_standalone_export(directory: Path) -> bool:
    return (directory / "model.safetensors").is_file() and (directory / "config.json").is_file()


def _find_step_dirs(directory: Path) -> list[tuple[int, Path]]:
    return [
        (int(match.group(1)), child.resolve(strict=True))
        for child in directory.iterdir()
        if child.is_dir() and (match := _STEP_DIR.fullmatch(child.name))
    ]


def _read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        msg = f"Expected a JSON object in {path}."
        raise TypeError(msg)
    return data


def _first_json_object(paths: Sequence[Path]) -> dict[str, Any] | None:
    for path in paths:
        loaded = _read_json_if_present(path)
        if loaded is not None:
            return loaded
    return None


def _normalize_cameras(raw: Mapping[str, str]) -> dict[str, str]:
    """Normalize stream keys to ``images.<stream>`` and strip ``observation.images.`` prefixes.

    Returns:
        Normalized ``{"images.<stream>": "<obs_camera>"}`` mapping.

    Raises:
        ValueError: If *raw* is empty or contains invalid camera names.
    """
    normalized: dict[str, str] = {}
    for stream, obs_camera in raw.items():
        if (
            not isinstance(stream, str)
            or not stream.strip()
            or not isinstance(obs_camera, str)
            or not obs_camera.strip()
        ):
            msg = f"cameras entries must be non-empty strings, got {stream!r}: {obs_camera!r}."
            raise ValueError(msg)
        stream_key = stream if stream.startswith("images.") else f"images.{stream}"
        camera_name = obs_camera.removeprefix("observation.images.").removeprefix("images.")
        if not camera_name:
            msg = f"Camera observation name for {stream!r} is empty after prefix stripping: {obs_camera!r}."
            raise ValueError(msg)
        normalized[stream_key] = camera_name
    if not normalized:
        msg = "cameras must map at least one policy stream to a Runtime observation camera name."
        raise ValueError(msg)
    return normalized


def _resolve_cameras(
    explicit: dict[str, str] | None,
    train_config: dict[str, Any] | None,
    model_config: dict[str, Any] | None,
    resolved_source: Path,
) -> dict[str, str]:
    if explicit is not None:
        return explicit

    if train_config is not None:
        camera_map = train_config.get("camera_map")
        if isinstance(camera_map, Mapping) and camera_map:
            return _normalize_cameras(camera_map)
        index_dir = train_config.get("index_dir")
        if isinstance(index_dir, str) and index_dir:
            index_manifest = _read_json_if_present(Path(index_dir) / "manifest.json")
            if index_manifest is not None:
                index_cameras = index_manifest.get("cameras")
                if isinstance(index_cameras, Mapping) and index_cameras:
                    return _normalize_cameras(index_cameras)

    sibling_manifest = _read_json_if_present(resolved_source.parent / "index" / "manifest.json")
    if sibling_manifest is not None:
        sibling_cameras = sibling_manifest.get("cameras")
        if isinstance(sibling_cameras, Mapping) and sibling_cameras:
            return _normalize_cameras(sibling_cameras)

    camera_keys = _camera_keys_from_configs(model_config, train_config)
    if camera_keys:
        return _normalize_cameras({key: key.removeprefix("images.") for key in camera_keys})

    msg = "Unable to derive camera mapping; pass cameras={'images.<stream>': '<obs_camera>'} to export()."
    raise ValueError(msg)


def _camera_keys_from_configs(
    model_config: dict[str, Any] | None,
    train_config: dict[str, Any] | None,
) -> list[str]:
    for source in (model_config, (train_config or {}).get("policy")):
        if isinstance(source, Mapping):
            keys = source.get("camera_keys")
            if isinstance(keys, list) and keys and all(isinstance(k, str) and k for k in keys):
                return keys
    return []


def _resolve_frame_hw(
    explicit: tuple[int, int] | None,
    train_config: dict[str, Any] | None,
) -> tuple[int, int]:
    raw: Any = explicit
    if raw is None and train_config is not None:
        raw = train_config.get("frame_hw")
    if raw is None:
        return DEFAULT_FRAME_HW
    if (
        not isinstance(raw, (list, tuple))
        or len(raw) != 2  # ruff: ignore[magic-value-comparison]
        or not all(isinstance(dim, int) and not isinstance(dim, bool) and dim > 0 for dim in raw)
    ):
        msg = f"frame_hw must be a pair of positive integers, got {raw!r}."
        raise ValueError(msg)
    return (int(raw[0]), int(raw[1]))


def _resolve_sampler(
    explicit: Mapping[str, Any] | None,
    model_config: dict[str, Any] | None,
) -> dict[str, Any]:
    resolved = dict(DEFAULT_SAMPLER)
    if isinstance(model_config, Mapping):
        for key in DEFAULT_SAMPLER:
            value = model_config.get(key)
            if value is not None:
                resolved[key] = value
    if explicit is not None:
        resolved.update({key: value for key, value in explicit.items() if value is not None})
    return resolved


def _write_manifest(package_root: Path) -> None:
    """Write Runtime's ``manifest.json`` for a ``.flux3`` package (without callbacks)."""
    from physicalai.inference.manifest import (  # ruff: ignore[import-outside-top-level]
        Manifest,
        MetadataSpec,
        ModelSpec,
        PolicySource,
        PolicySpec,
    )

    Manifest(
        policy=PolicySpec(name=POLICY, source=PolicySource()),
        model=ModelSpec(artifacts={FRAMEWORK: ARTIFACT_NAME}),
        metadata=MetadataSpec(created_by="physicalai-flux3-policy-plugin"),
    ).save(package_root / "manifest.json")
