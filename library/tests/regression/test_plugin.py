# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Plugin policies through the public engine path, in their prepared worker environments.

For each ``(engine, policy)`` case, on the fixed dataset and on CPU:

1. ``Engine.run`` trains a few seeded steps; progress and losses must match the golden.
2. ``physicalai train <engine>`` trains the same config through the native command line; it must
   exit cleanly and write the same weights, so the engine path adds nothing to native training.
3. ``export`` then ``Engine.load``: Runtime actions must equal the native policy's on the fixed
   frames, across a reset, and match the golden; the package manifest and file list too.

The first run prepares each worker environment (network); later runs reuse the isolate cache
(``PHYSICALAI_ISOLATE_CACHE``). Adding a framework is one ``CASES`` entry, its environment and a
golden recorded with ``--update-golden``.
"""

from __future__ import annotations

import json
import logging
import subprocess  # nosec B404  # Runs the installed `physicalai` CLI with a fixed argument list.
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pytest

from tests.regression.conftest import fixed_frames, package_files

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from tests.regression.conftest import Golden

pytestmark = [pytest.mark.regression, pytest.mark.integration]

STEPS = 5
# A run too long to finish before a cancellation request reaches the worker.
LONG_RUN = 200


class NativePolicy(Protocol):
    """A policy loaded by its own framework from a native checkpoint, as the reference."""

    def reset(self) -> None:
        """Start a new episode."""

    def select_action(self, frame: Mapping[str, np.ndarray]) -> np.ndarray:
        """Return the next action for a fixed frame."""


@dataclass(frozen=True)
class Case:
    """One plugin policy: native settings, its reference policy, and its golden tolerances."""

    engine: str
    settings: Mapping[str, Any]
    cli_args: Callable[[Mapping[str, Any], Path, Path], list[str]]
    native: Callable[[Path], NativePolicy]
    runtime_input: Callable[[Mapping[str, np.ndarray]], dict[str, np.ndarray]]
    weights: str
    # Settings overrides for a LONG_RUN-step run that writes no checkpoint on the way.
    long_run: Mapping[str, Any]
    losses: dict[str, float] = field(default_factory=lambda: {"rtol": 1e-4, "atol": 1e-5})
    actions: dict[str, float] = field(default_factory=lambda: {"rtol": 1e-4, "atol": 1e-5})


class _LeRobotNative:
    """LeRobot's own policy and processors, loaded in the host (same LeRobot version as the worker)."""

    def __init__(self, checkpoint: Path) -> None:
        from lerobot.configs.policies import PreTrainedConfig  # noqa: PLC0415
        from lerobot.policies import make_pre_post_processors  # noqa: PLC0415
        from lerobot.policies.factory import get_policy_class  # noqa: PLC0415

        config = PreTrainedConfig.from_pretrained(checkpoint)
        self.policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config).eval()
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(checkpoint),
        )

    def reset(self) -> None:
        for part in (self.policy, self.preprocessor, self.postprocessor):
            part.reset()

    def select_action(self, frame: Mapping[str, np.ndarray]) -> np.ndarray:
        import torch  # noqa: PLC0415

        observation = {
            "observation.state": torch.from_numpy(frame["state"]),
            "observation.images.top": torch.from_numpy(frame["image"]).permute(2, 0, 1).float() / 255,
        }
        with torch.inference_mode():
            action = self.postprocessor(self.policy.select_action(self.preprocessor(observation)))
        return action.reshape(-1).numpy()


def _lerobot_cli_args(settings: Mapping[str, Any], dataset: Path, output_dir: Path) -> list[str]:
    from physicalai_lerobot_policy_plugin.engine import settings_to_flags  # noqa: PLC0415

    # The overrides Engine.run applies, so both runs train the same config.
    overrides = {"dataset": {"repo_id": "local", "root": str(dataset)}, "output_dir": str(output_dir)}
    return settings_to_flags({**settings, **overrides, "policy": {**settings["policy"], "device": "cpu"}})


CASES = {
    "lerobot-act": Case(
        engine="lerobot",
        settings={
            "policy": {
                "type": "act",
                "push_to_hub": False,
                "pretrained_backbone_weights": None,
                "chunk_size": 4,
                "n_action_steps": 4,
                "dim_model": 32,
                "n_heads": 2,
                "dim_feedforward": 64,
                "n_encoder_layers": 1,
                "n_decoder_layers": 1,
                "use_vae": False,
                "dropout": 0.0,
                "optimizer_lr": 1e-3,
                "optimizer_lr_backbone": 1e-3,
            },
            "seed": 0,
            "steps": STEPS,
            "batch_size": 4,
            "num_workers": 0,
            "log_freq": 1,
            "save_freq": STEPS,
            "env_eval_freq": 0,
        },
        cli_args=_lerobot_cli_args,
        native=_LeRobotNative,
        runtime_input=lambda frame: {"observation.state": frame["state"], "observation.images.top": frame["image"]},
        weights="model.safetensors",
        long_run={"steps": LONG_RUN, "save_freq": LONG_RUN},
    ),
}


class _Progress:
    def __init__(self, stop_after: int | None = None) -> None:
        self.steps: list[tuple[int, int | None, dict[str, float]]] = []
        self.stop_after = stop_after

    def on_step(self, step: int, total: int | None, metrics: Mapping[str, float]) -> None:
        self.steps.append((step, total, dict(metrics)))

    def should_stop(self) -> bool:
        return self.stop_after is not None and len(self.steps) >= self.stop_after


@pytest.mark.parametrize("name", sorted(CASES))
def test_plugin_regression(
    name: str,
    regression_dataset: Path,
    golden: Callable[[str], Golden],
    tmp_path: Path,
) -> None:
    case = CASES[name]
    pytest.importorskip(f"physicalai_{case.engine}_policy_plugin", reason=f"needs the {case.engine} extra")
    from physicalai.engine import Engine  # noqa: PLC0415
    from safetensors.numpy import load_file  # noqa: PLC0415

    expected = golden(f"plugin-{name}")
    engine = Engine.get(case.engine)

    progress = _Progress()
    run = engine.run(case.settings, dataset=regression_dataset, output_dir=tmp_path / "run", device="cpu", hooks=progress)
    assert [(step, total) for step, total, _ in progress.steps] == [(step, STEPS) for step in range(1, STEPS + 1)]
    expected.close("losses", [metrics["loss"] for _, _, metrics in progress.steps], **case.losses)
    assert run.checkpoint is not None

    cli_output = tmp_path / "cli"
    command = [str(Path(sys.executable).with_name("physicalai")), "train", case.engine]
    native = subprocess.run(  # noqa: S603
        [*command, *case.cli_args(case.settings, regression_dataset, cli_output)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert native.returncode == 0, native.stderr[-4000:]
    cli_checkpoint = engine.checkpoint_path(cli_output / "checkpoints" / "last" / "pretrained_model")
    engine_weights, cli_weights = load_file(run.checkpoint / case.weights), load_file(cli_checkpoint / case.weights)
    assert engine_weights.keys() == cli_weights.keys()
    for key, value in engine_weights.items():
        np.testing.assert_array_equal(value, cli_weights[key], err_msg=key)

    package = engine.export(run, tmp_path / "package")
    expected.equal("manifest", json.loads((package / "manifest.json").read_text(encoding="utf-8")))
    expected.equal("files", package_files(package))

    model = Engine.load(package, device="cpu")
    reference = case.native(run.checkpoint)
    frames = fixed_frames()
    runtime_actions, native_actions = [], []
    # Four-action chunks: the policies predict at frames 0 and 4, then at frame 3 after the reset.
    for episode in (frames[:5], frames[3:]):
        model.reset()
        reference.reset()
        for frame in episode:
            runtime_actions.append(np.asarray(model.select_action(case.runtime_input(frame))).reshape(-1))
            native_actions.append(reference.select_action(frame))
    np.testing.assert_array_equal(np.stack(runtime_actions), np.stack(native_actions))
    expected.close("actions", native_actions, **case.actions)
    expected.save()


@pytest.mark.parametrize("name", sorted(CASES))
def test_plugin_training_stops_in_process_when_cancelled(
    name: str,
    regression_dataset: Path,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Studio's cancel button: the worker stops the native trainer between steps and reports the last one.

    Cancellation reaches the worker asynchronously, so the run gets many steps and the check is that it
    stopped after the request, at the step it last reported. The host must not have had to terminate
    it: that fallback also raises ``TrainingCancelledError``, after a grace period.
    """
    case = CASES[name]
    pytest.importorskip(f"physicalai_{case.engine}_policy_plugin", reason=f"needs the {case.engine} extra")
    from physicalai.engine import Engine, TrainingCancelledError  # noqa: PLC0415

    progress = _Progress(stop_after=2)
    settings = {**case.settings, **case.long_run}
    with caplog.at_level(logging.WARNING), pytest.raises(TrainingCancelledError) as cancelled:
        Engine.get(case.engine).run(settings, dataset=regression_dataset, output_dir=tmp_path / "run", device="cpu", hooks=progress)

    assert cancelled.value.step == progress.steps[-1][0]
    assert 2 <= cancelled.value.step < LONG_RUN
    assert not [record for record in caplog.records if "unresponsive" in record.getMessage()]
