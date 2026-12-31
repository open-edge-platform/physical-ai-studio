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
- Exporter does not return its verification -> `suite_exporter`
  (``export_ov_n1d7_single_ov.verify_openvino_single_ov``)
- Exporter writes no INT8 weights -> `suite_exporter`, with ``gr00t_int8.py`` in the NNCF environment
- Suite scripts are not an importable package -> `import_suite` (``scripts/deployment`` on ``sys.path``)
- No public OpenVINO policy loader -> `suite_openvino_policy`
  (``gr00t.eval.run_gr00t_server._load_policy_config_only``, ``ov_n1d7_forward``)
- Loads the backbone's published weights, which the package's replace -> `backbone_without_weights`
  (``transformers.Qwen3VLForConditionalGeneration.from_pretrained``)
- Loading a tokenizer needs the network -> `skip_tokenizer_lookup`
  (``PreTrainedTokenizerBase._patch_mistral_regex``)
- OpenVINO cache written beside the package -> `openvino_cache_view` (``<model>/../.ov_cache``)
- Every core wakes for tiny CPU operations -> `use_one_cpu_thread` (``torch.set_num_threads``)
- Images pass through PIL and the same prompt is tokenized on every call -> `DirectInputs`
  (``Gr00tN1d7Processor._get_vlm_inputs``, ``Gr00tPolicy.collate_fn``, ``Qwen2VLImageProcessorFast``)
- The model computes vocabulary scores it discards, and projects the same context in every
  denoising step -> `skip_repeated_work` (``Qwen3Backbone.model.lm_head``,
  ``BasicTransformerBlock.attn1``)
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
import subprocess  # ruff: ignore[suspicious-subprocess-import]  # Fixed interpreter and script.
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, MutableMapping, Sequence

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
    reports progress and cancellation through *ctx*. A config asking for several
    GPUs without a distributed launcher raises ``ValueError``.

    Yields:
        The run, filled in as upstream builds its config and trains.

    Raises:
        RuntimeError: If upstream finished without building a training config.
    """
    import gr00t_lerobot_v3 as lerobot_v3

    guard_remote_code()
    lerobot_v3.install()
    from gr00t.experiment import experiment
    from transformers import AutoModel, TrainerCallback

    run = TrainRun(backbone=backbone)
    native_run = experiment.run
    native_from_pretrained = AutoModel.from_pretrained

    def run_experiment(config: Any) -> Any:
        if config.training.num_gpus > 1 and int(os.environ.get("WORLD_SIZE", "1")) <= 1:
            msg = (
                f"num_gpus={config.training.num_gpus}: the GR00T plugin fine-tunes on one GPU. "
                "Multi-GPU training (upstream's torchrun recipe) is not supported yet."
            )
            raise ValueError(msg)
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
        if backbone:
            stack.enter_context(patch.object(AutoModel, "from_pretrained", from_pretrained))
        yield run
    if run.config is None:
        msg = "Native fine-tuning finished without building a training configuration."
        raise RuntimeError(msg)
    run.record()


def progress_trainer(trainer_cls: type, ctx: Any, run: TrainRun, *, callback_base: type) -> type:
    """Wrap a Hugging Face ``Trainer`` class to emit ``ctx.progress`` and honor cancellation.

    Each step is reported once. On a logging step Transformers calls ``on_log``
    right after ``on_step_end``, so that step is reported from ``on_log`` with
    its metrics.

    Returns:
        A ``trainer_cls`` subclass that installs the progress callback in ``__init__``.
    """

    class _ProgressCallback(callback_base):  # type: ignore[misc,valid-type]
        def __init__(self) -> None:
            self.metrics: dict[str, Any] = {}
            self.last = 0

        def _report(self, train_state: Any, control: Any, *, emit: bool = True) -> Any:
            step = int(train_state.global_step)
            run.global_step = step
            if emit and step > self.last:
                ctx.progress(step, train_state.max_steps or None, dict(self.metrics))
                self.last = step
            if ctx.cancelled.is_set():
                run.cancelled_step = step
                control.should_training_stop = True
            return control

        def on_step_end(self, args: Any, train_state: Any, control: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return self._report(train_state, control, emit=not control.should_log)

        def on_log(self, args: Any, train_state: Any, control: Any, logs: Any = None, **kwargs: Any) -> Any:
            del args, kwargs
            self.metrics.update(logs or {})  # ctx.progress drops values that are not finite numbers.
            return self._report(train_state, control)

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
def suite_exporter(ctx: Any, *, nncf_python: str | None = None) -> Generator[SuiteExport, None, None]:
    """Adapt the Suite's single-IR exporter: refuse remote code, read LeRobot v3.0, keep its verification.

    With *nncf_python*, compress the IR to INT8 before the exporter verifies it.

    Yields:
        The exporter; ``verification`` is set once the exporter verifies its IR.
    """
    import gr00t_lerobot_v3 as lerobot_v3

    guard_remote_code()
    lerobot_v3.install()  # The exporter reads dataset samples to capture and verify the model.
    suite = SuiteExport(import_suite(project_dir(ctx), "export_ov_n1d7_single_ov"))
    native_verify = suite.exporter.verify_openvino_single_ov

    def verify(output_path: str, *args: Any, **kwargs: Any) -> Any:
        if nncf_python:
            script = Path(__file__).with_name("gr00t_int8.py")
            subprocess.run([nncf_python, "-I", str(script), output_path], check=True)  # ruff: ignore[subprocess-without-shell-equals-true]
        metrics = native_verify(output_path, *args, **kwargs)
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
    from transformers.modeling_utils import no_init_weights

    setup = import_suite(project, "ov_n1d7_forward").setup_openvino_models_n1d7_single
    if cache_dir:
        model_dir = openvino_cache_view(model_dir, Path(cache_dir))
    with backbone_without_weights(), no_init_weights():  # The IR holds every weight; `setup` deletes these modules.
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


def skip_tokenizer_lookup() -> None:
    """Load tokenizers without the network.

    Transformers 4.57.3 asks the Hugging Face Hub whether each tokenizer derives from Mistral's, whose
    pattern it then repairs, even in offline mode and for cached files. GR00T's is Qwen's.

    Raises:
        AttributeError: If Transformers no longer has this lookup.
    """
    from transformers import PreTrainedTokenizerBase

    if not hasattr(PreTrainedTokenizerBase, "_patch_mistral_regex"):
        msg = "Transformers no longer has the tokenizer lookup that this patch skips; recheck it."
        raise AttributeError(msg)
    PreTrainedTokenizerBase._patch_mistral_regex = classmethod(lambda _cls, tokenizer, *_args, **_kwargs: tokenizer)


@contextlib.contextmanager
def backbone_without_weights() -> Generator[None, None, None]:
    """Build the backbone from its configuration, without the 4.9 GB of weights in its repository.

    A package has its own backbone weights: a native checkpoint overwrites the repository's, and the
    OpenVINO IR contains them. If a native checkpoint lacked one, PyTorch would refuse to move the
    empty parameter to the device.

    Yields:
        Nothing.
    """
    import torch
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    def from_config(name: str, *, torch_dtype: Any = None, trust_remote_code: bool = False, **kwargs: Any) -> Any:
        dtype = torch_dtype or torch.get_default_dtype()
        config = AutoConfig.from_pretrained(name, trust_remote_code=trust_remote_code)
        for part in (config, config.text_config, config.vision_config):
            part.dtype = dtype
        return Qwen3VLForConditionalGeneration._from_config(config, dtype=dtype, **kwargs)

    with patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", from_config):
        yield


def use_one_cpu_thread() -> None:
    """Prepare inputs on one CPU thread, unless the user set ``OMP_NUM_THREADS``.

    PyTorch otherwise splits each small operation over every core. The cores went idle while the
    model ran, so waking them takes longer than the work, and one busy core stalls the whole call.
    Call this after loading, and only if PyTorch does not run the model on the CPU.
    """
    if "OMP_NUM_THREADS" in os.environ:
        return
    import torch

    torch.set_num_threads(1)


class DirectInputs:
    """Build the inputs upstream's processor and collator build, without their detours.

    Upstream crops and resizes each frame, then converts it to channels-first, back, to PIL, and to a
    tensor again before cutting it into patches, and it formats and tokenizes the prompt on every
    call. This keeps upstream's crop, resize, and normalization, cuts the patches directly from the
    frames, and reuses the tokens while the prompt stays the same.

    The first call with a prompt runs upstream's code and compares the pixel values. If they are not
    identical, upstream's code handles every later call.
    """

    def __init__(self, policy: Any) -> None:
        """Wrap *policy*'s processor and collator; `install` puts the wrappers in place."""
        import torch

        self._policy = policy
        # What `_get_action` casts the inputs to: only the Suite's policy names it, upstream's hard-codes bf16.
        self._dtype = getattr(policy, "model_dtype", torch.bfloat16)
        self._vlm_inputs = policy.processor._get_vlm_inputs
        self._collate = policy.collate_fn
        self._images = policy.collate_fn.processor.image_processor
        self._prompt: tuple[str, tuple[int, ...]] | None = None
        self._tokens: dict[str, Any] = {}

    @classmethod
    def install(cls, policy: Any) -> None:
        """Speed up *policy*'s input preparation, if its checkpoint uses the albumentations transforms."""
        if policy.processor.use_albumentations:
            direct = cls(policy)
            policy.processor._get_vlm_inputs = direct.vlm_inputs
            policy.collate_fn = direct.collate

    def vlm_inputs(self, *, image_keys: Any, images: Any, masks: Any, image_transform: Any, language: str) -> Any:
        """Replace ``Gr00tN1d7Processor._get_vlm_inputs``.

        Returns:
            The transformed frames for a known prompt, otherwise upstream's own result.
        """
        if self._prompt is not None and self._prompt[0] == language and masks is None:
            import torch
            from gr00t.model.gr00t_n1d7.image_augmentations import apply_with_replay

            views = [apply_with_replay(image_transform, images[key])[0] for key in image_keys]
            # Upstream orders frames by time, then by camera.
            frames = torch.stack([frame.permute(1, 2, 0) for step in zip(*views, strict=True) for frame in step])
            if self._prompt[1] == tuple(frames.shape):
                return {"vlm_content": {"frames": frames}}
        return self._vlm_inputs(
            image_keys=image_keys,
            images=images,
            masks=masks,
            image_transform=image_transform,
            language=language,
        ) | {"language": language}

    def collate(self, features: list[dict[str, Any]]) -> Any:
        """Replace ``Gr00tPolicy.collate_fn`` for the one observation a worker call holds.

        Returns:
            Upstream's batch.
        """
        (feature,) = features
        feature = dict(feature)
        content = feature.pop("vlm_content")
        language = feature.pop("language", None)
        if "frames" in content:
            batch = self._collate([feature])
            batch["inputs"].update({key: value.clone() for key, value in self._tokens.items()})
            batch["inputs"]["pixel_values"] = self.pixel_values(content["frames"])
            return batch
        batch = self._collate([{**feature, "vlm_content": content}])
        self._learn(language, content["images"], {k: v for k, v in batch["inputs"].items() if k not in feature})
        return batch

    def pixel_values(self, frames: Any) -> Any:
        """Normalize ``(N, H, W, C)`` uint8 frames and cut them into the patches ``Qwen2VLImageProcessorFast`` returns.

        Returns:
            One row per patch, in the model's dtype.
        """
        import torch

        images = self._images
        count, height, width, channels = frames.shape
        size, merge = images.patch_size, images.merge_size
        rows, columns = height // (size * merge), width // (size * merge)
        patches = (
            frames
            .reshape(count, rows, merge, size, columns, merge, size, channels)
            .permute(0, 1, 4, 2, 5, 7, 3, 6)
            .reshape(-1, channels, size, size)
        )
        patches = images.rescale_and_normalize(
            patches,
            images.do_rescale,
            images.rescale_factor,
            images.do_normalize,
            tuple(images.image_mean),
            tuple(images.image_std),
        ).to(self._dtype)
        # The model reads a still image as a video that repeats one frame.
        return torch.stack([patches] * images.temporal_patch_size, dim=2).flatten(1)

    def _learn(self, language: str, images: Any, inputs: dict[str, Any]) -> None:
        """Reuse the tokens for *language* if `pixel_values` reproduces upstream's, else restore upstream's code."""
        import numpy as np
        import torch

        expected = inputs.pop("pixel_values").to(self._dtype)
        try:
            frames = torch.from_numpy(np.stack([np.asarray(image) for image in images]))
            identical = torch.equal(self.pixel_values(frames), expected)
        except (RuntimeError, ValueError):  # Frames that differ in size or that upstream resizes to whole patches.
            identical = False
        if identical:
            self._prompt, self._tokens = (language, tuple(frames.shape)), inputs
            return
        print("GR00T prepares inputs with upstream's slower code: the faster code gave other pixels.", file=sys.stderr)
        self._policy.processor._get_vlm_inputs = self._vlm_inputs
        self._policy.collate_fn = self._collate


def skip_repeated_work(policy: Any) -> None:
    """Drop work from a native policy that cannot change its actions.

    The backbone scores every token against the whole vocabulary, but GR00T reads only the hidden
    states. The action head's cross-attention projects the image and text features to keys and values
    in every denoising step, though these features change only between predictions.
    """
    import torch

    policy.model.backbone.model.lm_head = torch.nn.Identity()
    for block in policy.model.action_head.model.transformer_blocks:
        if block.cross_attention_dim is not None:
            for projection in (block.attn1.to_k, block.attn1.to_v):
                projection.forward = _reuse_last(projection.forward)


def _reuse_last(function: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Keep *function*'s last result for as long as it is called with the same object.

    Returns:
        The wrapped function.
    """
    argument = result = None

    def call(value: Any) -> Any:
        nonlocal argument, result
        if value is not argument:
            argument, result = value, function(value)
        return result

    return call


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
