# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightweight end-to-end coverage for the first-party Patch Policy."""

from typing import TYPE_CHECKING, cast

import pytest

from physicalai.data import LeRobotDataModule
from physicalai.policies import get_physicalai_policy_class
from physicalai.policies.base.policy import Policy
from physicalai.policies.patch_policy import PatchPolicy, PatchPolicyConfig

from . import test_first_party_e2e as shared_e2e

CoreE2ETests = shared_e2e.CoreE2ETests
ExportE2ETests = shared_e2e.ExportE2ETests
trainer = shared_e2e.trainer

if TYPE_CHECKING:
    from physicalai.data.dataset import Dataset


def _build_policy(datamodule: LeRobotDataModule) -> PatchPolicy:
    dataset = cast("Dataset", datamodule.train_dataset)
    config = PatchPolicyConfig(
        input_features=list(dataset.observation_features.values()),
        output_features=list(dataset.action_features.values()),
        action_dim=dataset.action_features["action"].shape[0],
        n_obs_steps=1,
        chunk_size=2,
        n_action_steps=1,
        encoder_name="resnet18",
        image_size=(32, 32),
        action_head="diffusion",
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        num_train_timesteps=4,
        num_inference_steps=2,
        eta=0.0,
        use_random_input_noise=False,
    )
    return PatchPolicy.from_config(config, encoder_pretrained=False, compile_model=False)


class _PatchPolicyFixtures:
    """Shared lightweight fixtures for Patch Policy integration tests."""

    @pytest.fixture(scope="class")
    def policy_name(self, request: pytest.FixtureRequest) -> str:
        """Return the registered Patch Policy name."""
        del self, request
        return "patch_policy"

    @pytest.fixture(scope="class")
    def datamodule(self) -> LeRobotDataModule:
        """Use one cached PushT episode for training and validation.

        Returns:
            The low-memory integration datamodule.
        """
        del self
        datamodule = LeRobotDataModule(
            repo_id="lerobot/pusht",
            train_batch_size=1,
            episodes=[0],
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
        )
        datamodule.val_eval_dataset = datamodule.train_dataset
        return datamodule

    @pytest.fixture(scope="class")
    def policy(self, policy_name: str, datamodule: LeRobotDataModule) -> Policy:
        """Create Patch Policy from the registry and resolved dataset features.

        Returns:
            The initialized Patch Policy.

        Raises:
            RuntimeError: If registry resolution does not select PatchPolicy.
        """
        del self
        if get_physicalai_policy_class(policy_name) is not PatchPolicy:
            msg = f"Expected the first-party registry to resolve {policy_name!r} to PatchPolicy."
            raise RuntimeError(msg)
        return _build_policy(datamodule)

    @pytest.fixture(scope="class")
    def initialized_policy(self, policy_name: str, datamodule: LeRobotDataModule) -> Policy:
        """Create a fresh Patch Policy for export and Runtime parity.

        Returns:
            The independently initialized Patch Policy.

        Raises:
            RuntimeError: If registry resolution does not select PatchPolicy.
        """
        del self
        if get_physicalai_policy_class(policy_name) is not PatchPolicy:
            msg = f"Expected the first-party registry to resolve {policy_name!r} to PatchPolicy."
            raise RuntimeError(msg)
        return _build_policy(datamodule).eval()


class TestPatchPolicyE2E(_PatchPolicyFixtures, CoreE2ETests):
    """Run the shared first-party training lifecycle contract."""


class TestPatchPolicyExportE2E(_PatchPolicyFixtures, ExportE2ETests):
    """Run the shared first-party export and Runtime parity contract."""
