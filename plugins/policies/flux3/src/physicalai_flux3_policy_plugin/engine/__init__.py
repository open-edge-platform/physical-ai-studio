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
from collections.abc import Mapping
from importlib import resources  # nosemgrep  # Python 3.10+ only.
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from physicalai.engine import (
    Environment,
    Run,
    TrainingEngine,
    run_cli,
    run_worker,
    visible_devices,
)

from physicalai_flux3_policy_plugin.envs import ENV, WORKER_FILE
from physicalai_flux3_policy_plugin.runtime.descriptor import BACKEND, POLICY_NAME

from .packaging import export_flux3_package

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai.engine import TrainHooks

FRAMEWORK = BACKEND
POLICY = POLICY_NAME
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

        Returns:
            The completed Runtime package directory, loadable with ``InferenceModel``.
        """
        return export_flux3_package(
            source,
            output_path,
            backend,
            cameras=cameras,
            frame_hw=frame_hw,
            sampler=sampler,
            dtype=dtype,
            interpreter=interpreter,
            video_vae_id=video_vae_id,
            text_encoder_id=text_encoder_id,
            **options,
        )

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
        not isinstance(cameras, Mapping)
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
    if not isinstance(index, Mapping):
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


__all__ = [
    "BASE_MODEL",
    "ENV",
    "FRAMEWORK",
    "POLICY",
    "RECIPE",
    "WORKER_FILE",
    "Flux3Engine",
    "export_flux3_package",
    "recipe_request",
]
