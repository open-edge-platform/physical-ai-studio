# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""First-party policies: seeded training on the fixed dataset, then export parity per backend.

Parity (native policy vs Runtime ``InferenceModel`` on the exported package) is strict. Goldens
catch drift in what both sides compute: per-step training losses, native action chunks for the
fixed frames, and each backend's manifest and file list.

Cases: Physical AI's first-party policies that train offline on CPU without pretrained Hub
backbones (starting with ACT). Policies requiring Hub-hosted vision-language backbones (SmolVLA,
Pi0.5) remain in the GPU integration job (``tests/integration/test_first_party_e2e.py``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import lightning
import numpy as np
import pytest
import torch

from tests.regression.conftest import fixed_frames, package_files

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from physicalai.policies.base.policy import Policy

    from tests.regression.conftest import Golden

pytestmark = pytest.mark.regression

STEPS = 5
BACKENDS = ("torch", "openvino", "onnx", "executorch")
# Exported graphs reorder float operations; anything above this is a real export bug.
PARITY = {"rtol": 1e-5, "atol": 1e-6}


def _act() -> Policy:
    from physicalai.policies.act.policy import ACT  # noqa: PLC0415

    return ACT(
        chunk_size=4,
        n_action_steps=4,
        pretrained_backbone_weights=None,
        image_size=(32, 32),
        dim_model=32,
        n_heads=2,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        dropout=0.0,
        optimizer_lr=1e-3,
        optimizer_lr_backbone=1e-3,
    )


@dataclass(frozen=True)
class Case:
    """One first-party policy: how to build and feed it, and how far its goldens may drift across hosts."""

    build: Callable[[], Policy]
    runtime_input: Callable[[dict[str, np.ndarray]], dict[str, Any]] = field(default=lambda frame: _runtime_input(frame))
    delta_timestamps: dict[str, list[float]] | None = None
    losses: dict[str, float] = field(default_factory=lambda: {"rtol": 1e-4, "atol": 1e-5})
    actions: dict[str, float] = field(default_factory=lambda: {"rtol": 1e-4, "atol": 1e-5})


CASES = {
    "act": Case(_act),
}


class _Losses(lightning.Callback):
    """Record the loss of every optimizer step."""

    def __init__(self) -> None:
        self.values: list[float] = []

    def on_train_batch_end(self, trainer: object, pl_module: object, outputs: Any, *_: object) -> None:  # noqa: ANN401
        del trainer, pl_module
        self.values.append(float(outputs["loss"]))


@pytest.fixture(scope="module", params=sorted(CASES))
def trained(
    request: pytest.FixtureRequest,
    regression_dataset: Path,
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[str, Policy, list[float]]:
    """Train each case once for a few seeded CPU steps."""
    from physicalai.data import LeRobotDataModule  # noqa: PLC0415
    from physicalai.train import Trainer  # noqa: PLC0415

    lightning.seed_everything(0, workers=True)
    policy = CASES[request.param].build()
    losses = _Losses()
    trainer = Trainer(
        max_steps=STEPS,
        accelerator="cpu",
        deterministic=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[losses],
        default_root_dir=tmp_path_factory.mktemp("trainer"),
    )
    datamodule = LeRobotDataModule(
        repo_id=regression_dataset.name,
        root=regression_dataset,
        train_batch_size=4,
        num_workers=0,
        persistent_workers=False,
        delta_timestamps=CASES[request.param].delta_timestamps,
    )
    trainer.fit(policy, datamodule=datamodule)
    return request.param, policy.eval(), losses.values


def _observation(frame: dict[str, np.ndarray]) -> Any:  # noqa: ANN401
    from physicalai.data import Observation  # noqa: PLC0415

    image = torch.from_numpy(frame["image"]).permute(2, 0, 1).float().unsqueeze(0) / 255
    return Observation(state=torch.from_numpy(frame["state"]).unsqueeze(0), images={"top": image})


def _runtime_input(frame: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    observation = _observation(frame)
    # A single-camera export names its image input `images`.
    return {"state": observation.state.numpy(), "images": observation.images["top"].numpy()}


def test_training_losses_match_golden(trained: tuple[str, Policy, list[float]], golden: Callable[[str], Golden]) -> None:
    name, _, losses = trained
    case = golden(f"first_party-{name}")

    assert len(losses) == STEPS
    case.close("losses", losses, **CASES[name].losses)
    case.save()


@pytest.mark.parametrize("backend", BACKENDS)
def test_exported_package_matches_native_policy(
    trained: tuple[str, Policy, list[float]],
    backend: str,
    golden: Callable[[str], Golden],
    tmp_path: Path,
) -> None:
    """Runtime reproduces the native chunks and the native action queue across a reset."""
    if backend == "executorch":
        pytest.importorskip("executorch.runtime", reason="needs a working executorch extra", exc_type=ImportError)
    from physicalai.inference import InferenceModel  # noqa: PLC0415
    from physicalai.train import Trainer  # noqa: PLC0415

    name, policy, _ = trained
    if backend not in {getattr(supported, "value", supported) for supported in policy.get_supported_export_backends()}:
        pytest.skip(f"{name} does not export to {backend}")
    spec = CASES[name]
    case = golden(f"first_party-{name}")
    frames = fixed_frames()
    package = tmp_path / backend
    Trainer.export(policy, package, backend=backend)
    # Pin OpenVINO CPU to f32 so AMX/BF16-capable runners do not auto-downcast past strict FP32 parity.
    adapter_kwargs = {"INFERENCE_PRECISION_HINT": "f32"} if backend == "openvino" else {}
    model = InferenceModel(package, **adapter_kwargs)

    with torch.inference_mode():
        native = np.stack([policy.predict_action_chunk(_observation(frame))[0].numpy() for frame in frames])
    # Parity only catches input-handling bugs if the frames lead to clearly different actions.
    assert np.ptp(native, axis=0).max() > 100 * PARITY["atol"]
    _check_parity(policy, model, frames, native, spec.runtime_input)

    case.close("actions", native, **spec.actions)
    case.equal(f"{backend}.manifest", json.loads((package / "manifest.json").read_text(encoding="utf-8")))
    case.equal(f"{backend}.files", package_files(package))
    case.save()


def _check_parity(
    policy: Policy,
    model: Any,  # noqa: ANN401
    frames: list[dict[str, np.ndarray]],
    native: np.ndarray,
    runtime_input: Callable[[dict[str, np.ndarray]], dict[str, Any]],
) -> None:
    exported = np.stack([model.predict_action_chunk(runtime_input(frame)) for frame in frames])
    np.testing.assert_allclose(exported, native, **PARITY)

    native_steps, exported_steps = [], []
    # Four-action chunks: the policies predict at frames 0 and 4, then at frame 3 after the reset.
    for episode in (frames[:5], frames[3:]):
        policy.reset()
        model.reset()
        for frame in episode:
            with torch.inference_mode():
                native_steps.append(policy.select_action(_observation(frame)).reshape(-1).numpy())
            exported_steps.append(model.select_action(runtime_input(frame)))
    np.testing.assert_allclose(np.stack(exported_steps), np.stack(native_steps), **PARITY)
