# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Every change Physical AI makes to upstream Isaac-GR00T and the Robotics AI Suite.

The workers call upstream as it is; this module adapts it. Each patch fills one gap
upstream leaves. When bumping the pinned commit, recheck every upstream symbol below.

Gap upstream leaves -> patch (upstream symbol replaced or relied on):

- Model repositories may run their own code -> `guard_remote_code`
  (``transformers.dynamic_module_utils.get_class_from_dynamic_module``)
- Reads LeRobot v2.1 only -> ``gr00t_lerobot_v3.install``
  (``LeRobotEpisodeLoader._load_*``, ``gr00t.data.stats.generate_stats``)
- No progress or cancellation hook -> `finetune` (``gr00t.experiment.experiment.Gr00tTrainer``)
- Final training config is not exposed -> `finetune` (``gr00t.experiment.experiment.run``)
- Gated backbone cannot be swapped -> `finetune` (``transformers.AutoModel.from_pretrained``)
- Several GPUs trip Trainer's DataParallel -> `use_one_gpu` (``CUDA_VISIBLE_DEVICES``)
- Multi-GPU recipe trains a less accurate model than one GPU -> `finetune`: DDP instead of
  DeepSpeed (``config.training.use_ddp``), and other noise on each rank (``torch.manual_seed``)
- A checkpoint cut off while saving blocks resuming -> `last_complete_checkpoint`
  (``gr00t.experiment.trainer.get_last_checkpoint``)
- Exporter does not return its verification -> `suite_exporter`
  (``export_ov_n1d7_single_ov.verify_openvino_single_ov``)
- Suite scripts are not an importable package -> `import_suite` (``scripts/deployment`` on ``sys.path``)
- No public OpenVINO policy loader -> `suite_openvino_policy`
  (``gr00t.eval.run_gr00t_server._load_policy_config_only``, ``ov_n1d7_forward``)
- OpenVINO cache written beside the package -> `openvino_cache_view` (``<model>/../.ov_cache``)
- Noise drawn on device differs per backend -> `seeded_noise` (``torch.randn``)

Runs inside GR00T's pinned Python 3.10/3.12 worker environments with only
standard-library imports at top level and zero ``physicalai`` imports.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from collections.abc import Generator, MutableMapping, Sequence

RUN_INFO_NAME = "physicalai_run.json"

_AUTO_MODULES = (
    "transformers.models.auto.configuration_auto",
    "transformers.models.auto.auto_factory",
    "transformers.models.auto.tokenization_auto",
    "transformers.models.auto.processing_auto",
    "transformers.models.auto.image_processing_auto",
    "transformers.models.auto.feature_extraction_auto",
    "transformers.models.auto.video_processing_auto",
)


def project_dir(ctx: Any) -> Path:
    """Return the Isaac-GR00T checkout of this worker's environment.

    Returns:
        The checkout directory.

    Raises:
        RuntimeError: If the worker was started without a project.
    """
    if ctx.project is None:
        msg = "PHYSICALAI_WORKER_PROJECT must name the Isaac-GR00T checkout of this environment."
        raise RuntimeError(msg)
    return Path(ctx.project)


def guard_remote_code() -> None:
    """Block ``transformers`` remote-code execution.

    Fails closed: an upstream rename of ``get_class_from_dynamic_module`` raises
    :class:`AttributeError` instead of silently disabling the guard.
    """
    dynamic: Any = importlib.import_module("transformers.dynamic_module_utils")
    original = dynamic.get_class_from_dynamic_module

    for name in _AUTO_MODULES:
        try:
            importlib.import_module(name)  # nosemgrep  # Fixed Transformers auto-module names.
        except ImportError:
            continue

    def guarded(class_reference: str, *_args: Any, **_kwargs: Any) -> Any:
        msg = f"Loading Python code ({class_reference!r}) from a model repository is disabled by Physical AI."
        raise RuntimeError(msg)

    dynamic.get_class_from_dynamic_module = guarded
    # Transformers modules import the function by name, so rebind their copies too.
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        mod_name = str(namespace.get("__name__", ""))
        if mod_name != "transformers" and not mod_name.startswith("transformers."):
            continue
        if namespace.get("get_class_from_dynamic_module") is original:
            namespace["get_class_from_dynamic_module"] = guarded


# Training -----------------------------------------------------------------------------------------


def use_one_gpu(environ: MutableMapping[str, str] = os.environ) -> str | None:
    """Narrow ``CUDA_VISIBLE_DEVICES`` to the first visible GPU, as upstream's single-GPU recipe expects.

    Leaves *environ* unchanged under a distributed launcher (``WORLD_SIZE > 1``)
    or when at most one device is visible. Must run before CUDA initializes.

    Returns:
        The device now in ``CUDA_VISIBLE_DEVICES``, or ``None`` if *environ* was unchanged.
    """
    if int(environ.get("WORLD_SIZE", "1")) > 1:
        return None
    visible = environ.get("CUDA_VISIBLE_DEVICES")
    devices = ["0"] if visible is None else [device.strip() for device in visible.split(",") if device.strip()]
    if visible is not None and len(devices) <= 1:
        return None
    environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    print(f"GR00T fine-tunes on one GPU: CUDA_VISIBLE_DEVICES={devices[0]}", file=sys.stderr)
    return devices[0]


def run_script(script: Path, argv: Sequence[str]) -> None:
    """Run an upstream script in this process as ``python <script> <argv>``."""
    with patch.object(sys, "argv", [str(script), *(str(token) for token in argv)]):
        runpy.run_path(str(script), run_name="__main__")


@dataclass
class TrainRun:
    """What one upstream fine-tuning run did, recorded as ``physicalai_run.json`` beside its checkpoint."""

    backbone: str | None = None
    config: Any = None
    global_step: int | None = None
    cancelled_step: int | None = None

    @property
    def output_dir(self) -> Path:
        """Upstream's output directory: ``output_dir`` or ``output_dir/experiment_name``."""
        output_dir = Path(self.config.training.output_dir)
        if self.config.training.experiment_name is not None:
            output_dir /= self.config.training.experiment_name
        return output_dir.resolve()

    def raise_if_cancelled(self, ctx: Any) -> None:
        """Report the step a host cancellation stopped training at."""
        if self.cancelled_step is not None:
            ctx.raise_if_cancelled(self.cancelled_step)

    def record(self) -> None:
        """Write ``physicalai_run.json`` so a later export knows the dataset, embodiment, and backbone."""
        if os.environ.get("RANK", "0") != "0":
            return
        training = self.config.training
        dataset_path, embodiment_tag = _first_dataset(self.config)
        info = {
            "format": 1,
            "framework": "gr00t",
            "policy": "gr00t_n1d7",
            "worker": {"framework": "gr00t", "package": "gr00t", "version": importlib.metadata.version("gr00t")},
            "base_model_path": training.start_from_checkpoint,
            "dataset_path": dataset_path,
            "embodiment_tag": embodiment_tag,
            "backbone_source": self.config.model.model_name,
            "backbone_override": self.backbone is not None,
            "max_steps": training.max_steps,
            "global_step": self.global_step,
            "cancelled_step": self.cancelled_step,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / RUN_INFO_NAME).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


@contextlib.contextmanager
def finetune(ctx: Any, *, backbone: str | None = None) -> Generator[TrainRun, None, None]:
    """Adapt upstream fine-tuning for one run of ``launch_finetune.py``.

    Refuses remote code, reads LeRobot v3.0, optionally swaps the backbone, and
    reports progress and cancellation through *ctx*.

    Yields:
        The run, filled in as upstream builds its config and trains.

    Raises:
        RuntimeError: If upstream finished without building a training config.
    """
    import gr00t_lerobot_v3 as lerobot_v3

    guard_remote_code()
    lerobot_v3.install()
    from gr00t.experiment import experiment
    from gr00t.experiment import trainer as native_trainer
    from transformers import AutoModel, TrainerCallback

    run = TrainRun(backbone=backbone)
    native_run = experiment.run
    native_from_pretrained = AutoModel.from_pretrained

    def run_experiment(config: Any) -> Any:
        config.training.use_ddp = True  # DeepSpeed keeps the trained weights in bf16.
        config.training.transformers_trust_remote_code = False
        if backbone:
            config.model.model_name = backbone
        run.config = config
        run.record()  # Now, so a run killed during its final save still has one.
        return native_run(config)

    def from_pretrained(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("model_name", backbone)
        return native_from_pretrained(*args, **kwargs)

    trainer = progress_trainer(experiment.Gr00tTrainer, ctx, run, callback_base=TrainerCallback)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch.object(experiment, "run", run_experiment))
        stack.enter_context(patch.object(experiment, "Gr00tTrainer", trainer))
        stack.enter_context(patch.object(native_trainer, "get_last_checkpoint", last_complete_checkpoint))
        if backbone:
            stack.enter_context(patch.object(AutoModel, "from_pretrained", from_pretrained))
        yield run
    if run.config is None:
        msg = "Native fine-tuning finished without building a training configuration."
        raise RuntimeError(msg)
    run.record()


def last_complete_checkpoint(output_dir: str) -> str | None:
    """Return the checkpoint to resume from, skipping any that a killed run left half-written.

    Returns:
        The latest checkpoint with a readable ``trainer_state.json``, which Transformers writes last.
    """
    states = {
        int(path.parent.name.removeprefix("checkpoint-")): path
        for path in Path(output_dir).glob("checkpoint-*/trainer_state.json")
    }
    for _, state in sorted(states.items(), reverse=True):
        # Transformers does not write this file atomically, so it may be cut off too.
        with contextlib.suppress(ValueError):
            json.loads(state.read_text(encoding="utf-8"))
            return str(state.parent)
    return None


def progress_trainer(trainer_cls: type, ctx: Any, run: TrainRun, *, callback_base: type) -> type:
    """Wrap a Hugging Face ``Trainer`` class to emit ``ctx.progress`` and honor cancellation.

    Each step is reported once. On a logging step Transformers calls ``on_log``
    right after ``on_step_end``, so that step is reported from ``on_log`` with
    its metrics. Cancellation is checked once per step, as ranks must do it together.

    Returns:
        A ``trainer_cls`` subclass that installs the progress callback in ``__init__``.
    """

    class _ProgressCallback(callback_base):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self.metrics: dict[str, Any] = {}
            self.last = 0

        def _report(self, train_state: Any) -> None:
            step = int(train_state.global_step)
            if step > self.last:
                ctx.progress(step, train_state.max_steps or None, dict(self.metrics))
                self.last = step

        @staticmethod
        def on_train_begin(args: Any, train_state: Any, control: Any, **kwargs: Any) -> Any:
            del train_state, kwargs
            if args.process_index:  # Upstream seeds every rank alike, so all would draw the same noise.
                import torch

                torch.manual_seed(args.seed + args.process_index)
            return control

        def on_step_end(self, args: Any, train_state: Any, control: Any, **kwargs: Any) -> Any:
            del args, kwargs
            run.global_step = int(train_state.global_step)
            if not control.should_log:
                self._report(train_state)
            if ctx.cancelled.is_set():
                run.cancelled_step = run.global_step
                control.should_training_stop = True
            return control

        def on_log(self, args: Any, train_state: Any, control: Any, logs: Any = None, **kwargs: Any) -> Any:
            del args, kwargs
            self.metrics.update(logs or {})  # ctx.progress drops values that are not finite numbers.
            self._report(train_state)
            return control

    class _ProgressTrainer(trainer_cls):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.add_callback(_ProgressCallback())

    return _ProgressTrainer


def _first_dataset(config: Any) -> tuple[str | None, str | None]:
    datasets = list(getattr(config.data, "datasets", None) or [])
    if not datasets:
        return None, None
    first = datasets[0]
    paths = first.get("dataset_paths") if isinstance(first, dict) else getattr(first, "dataset_paths", None)
    tag = first.get("embodiment_tag") if isinstance(first, dict) else getattr(first, "embodiment_tag", None)
    path = str(Path(paths[0]).resolve()) if paths else None
    return path, (str(getattr(tag, "value", tag)) if tag is not None else None)


# Robotics AI Suite (OpenVINO) ---------------------------------------------------------------------


def import_suite(project: Path, name: str) -> Any:
    """Import one of the Suite's ``scripts/deployment`` modules, which are not an installed package.

    Returns:
        The imported module.
    """
    deployment = str(project / "scripts" / "deployment")
    if deployment not in sys.path:
        sys.path.insert(0, deployment)
    return importlib.import_module(name)  # nosemgrep  # Fixed Suite module names.


@dataclass
class SuiteExport:
    """The Suite's exporter module and the verification metrics its run reported."""

    exporter: Any
    verification: dict[str, float] | None = None


@contextlib.contextmanager
def suite_exporter(ctx: Any) -> Generator[SuiteExport, None, None]:
    """Adapt the Suite's single-IR exporter: refuse remote code, read LeRobot v3.0, keep its verification.

    Yields:
        The exporter; ``verification`` is set once the exporter verifies its IR.
    """
    import gr00t_lerobot_v3 as lerobot_v3

    guard_remote_code()
    lerobot_v3.install()  # The exporter reads dataset samples to capture and verify the model.
    suite = SuiteExport(import_suite(project_dir(ctx), "export_ov_n1d7_single_ov"))
    native_verify = suite.exporter.verify_openvino_single_ov

    def verify(*args: Any, **kwargs: Any) -> Any:
        metrics = native_verify(*args, **kwargs)
        suite.verification = _finite_numbers(metrics)
        return metrics

    with patch.object(suite.exporter, "verify_openvino_single_ov", verify):
        yield suite


def suite_openvino_policy(
    project: Path,
    model_dir: Path,
    embodiment_tag: str,
    device: str,
    *,
    static_shape: bool,
    cache_dir: str | None,
) -> Any:
    """Load a Suite single-IR export as a GR00T policy.

    Returns:
        Upstream's policy, running its model through OpenVINO.
    """
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.eval.run_gr00t_server import _load_policy_config_only  # ruff: ignore[import-private-name]

    setup = import_suite(project, "ov_n1d7_forward").setup_openvino_models_n1d7_single
    if cache_dir:
        model_dir = openvino_cache_view(model_dir, Path(cache_dir))
    policy = _load_policy_config_only(str(model_dir), EmbodimentTag.resolve(embodiment_tag))
    setup(policy, ov_model_path=str(model_dir), device=device, static_shape=static_shape)
    return policy


def openvino_cache_view(model_dir: Path, view: Path) -> Path:
    """Expose *model_dir* through a symlink in a writable cache directory.

    The Suite loader writes OpenVINO's compiled-model cache to
    ``<model_dir>/../.ov_cache``. Loading through this view keeps that cache out
    of the Runtime package, which stays unchanged and may be read-only.

    Returns:
        The symlinked model directory inside *view*.

    Raises:
        ValueError: If the target path already exists and is not a symbolic link.
    """
    view.mkdir(parents=True, exist_ok=True)
    resolved = model_dir.resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    link = view / f"{resolved.name}-{digest}"
    if link.is_symlink():
        if link.resolve() == resolved:
            return link
        link.unlink()
    elif link.exists():
        msg = f"OpenVINO cache path {link} already exists and is not a symbolic link."
        raise ValueError(msg)
    link.symlink_to(resolved, target_is_directory=True)
    return link


def _finite_numbers(metrics: Any) -> dict[str, float] | None:
    if not isinstance(metrics, dict):
        return None
    return {
        str(key): float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    }


# Inference ----------------------------------------------------------------------------------------


@contextlib.contextmanager
def seeded_noise(seed: int | None) -> Generator[None, None, None]:
    """Draw ``torch.randn`` noise from a seeded CPU generator for one block.

    Noise is drawn in float32 on the CPU, then cast to the requested device and
    dtype, so native and OpenVINO packages receive identical noise. ``None`` is a
    no-op that never imports ``torch``.

    Yields:
        Control while seeding is active.
    """
    if seed is None:
        yield
        return

    import torch

    native_randn = torch.randn
    generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def randn(*size: Any, **kwargs: Any) -> Any:
        shape = kwargs.pop("size", None)
        if shape is None:
            shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)) else size
        noise = native_randn(*tuple(shape), generator=generator, dtype=torch.float32)
        return noise.to(device=kwargs.get("device") or "cpu", dtype=kwargs.get("dtype") or torch.float32)

    with patch.object(torch, "randn", randn):
        yield
