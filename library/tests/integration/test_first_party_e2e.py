# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""End-to-end integration tests for first-party policies on a downloaded dataset.

Tests validate the complete pipeline:
1. Train a policy
2. Validate/test the trained policy
3. Export to each backend, load it with Runtime, and compare its actions with the policy's

``tests/regression/test_first_party.py`` checks ACT export parity and goldens on CPU without downloads.
"""

from pathlib import Path

import pytest
import torch

from physicalai.data import LeRobotDataModule
from physicalai.inference import InferenceModel
from physicalai.policies import get_policy
from physicalai.policies.base.policy import Policy
from physicalai.train import Trainer

DEPLOYMENT_EXPORT_BACKENDS = ["openvino", "onnx", "executorch"]
FIRST_PARTY_POLICIES_WITH_EXPORT = ["act", "smolvla", "pi05"]


@pytest.fixture(scope="class")
def trainer() -> Trainer:
    """Create trainer with fast development configuration."""
    return Trainer(
        fast_dev_run=1,
        enable_checkpointing=False,
        logger=False,
        enable_progress_bar=False,
    )


class CoreE2ETests:
    """Base class with core E2E tests (train/validate/test)."""

    @pytest.fixture(scope="class")
    def policy_name(self, request: pytest.FixtureRequest) -> str:
        """Extract policy name from parametrize."""
        return request.param

    @pytest.fixture(scope="class")
    def policy(self, policy_name: str) -> Policy:
        """Create first-party policy instance."""
        if policy_name == "pi05":
            return get_policy(
                policy_name,
                source="physicalai",
                pretrained_name_or_path=None,
                freeze_vision_encoder=True,
                train_expert_only=True,
            )
        return get_policy(policy_name, source="physicalai", pretrained_name_or_path=None)

    @pytest.fixture(scope="class")
    def trained_policy(self, policy: Policy, datamodule: LeRobotDataModule, trainer: Trainer) -> Policy:
        """Train policy once and reuse across all tests."""
        trainer.fit(policy, datamodule=datamodule)
        return policy

    @pytest.fixture(scope="class")
    def initialized_policy(self, policy_name: str, datamodule: LeRobotDataModule) -> Policy:
        """Create first-party policy instance for export/inference."""
        train_dataset = datamodule.train_dataset
        if policy_name in {"act", "smolvla"}:
            kwargs = {"pretrained_name_or_path": None} if policy_name == "smolvla" else {}
            return get_policy(
                policy_name,
                source="physicalai",
                input_features=list(train_dataset.observation_features.values()),
                output_features=list(train_dataset.action_features.values()),
                **kwargs,
            ).eval()
        return get_policy(
            policy_name,
            source="physicalai",
            pretrained_name_or_path=None,
            dataset_stats=train_dataset.stats,
        ).eval()

    def test_train_policy(self, trained_policy: Policy, trainer: Trainer) -> None:
        """Test that policy was trained successfully."""
        assert trainer.state.finished

    def test_validate_policy(self, trained_policy: Policy, datamodule: LeRobotDataModule, trainer: Trainer) -> None:
        """Test that trained policy can be validated."""
        trainer.validate(trained_policy, datamodule=datamodule)
        assert trainer.state.finished

    def test_test_policy(self, trained_policy: Policy, datamodule: LeRobotDataModule, trainer: Trainer) -> None:
        """Test that trained policy can be tested."""
        trainer.test(trained_policy, datamodule=datamodule)
        assert trainer.state.finished


@pytest.mark.slow
class ExportE2ETests:
    """Base class with export E2E tests (export/inference/consistency)."""

    @pytest.mark.parametrize("backend", DEPLOYMENT_EXPORT_BACKENDS)
    def test_numerical_consistency_training_vs_inference(
        self,
        initialized_policy: Policy,
        backend: str,
        datamodule: LeRobotDataModule,
        tmp_path: Path,
    ) -> None:
        """Test numerical consistency between training and inference outputs."""
        policy_name = initialized_policy.__class__.__name__.lower()
        if backend not in initialized_policy.get_supported_export_backends():
            pytest.skip(f"{policy_name} does not support export to {backend}")

        export_dir = tmp_path / f"{policy_name}_{backend}"

        from physicalai.data.lerobot import FormatConverter

        sample_batch = next(iter(datamodule.train_dataloader()))
        batch_observation = FormatConverter.to_observation(sample_batch)
        single_observation = batch_observation[0:1].to("cpu")

        torch.manual_seed(42)
        initialized_policy.eval()
        with torch.no_grad():
            train_action = initialized_policy.predict_action_chunk(single_observation)
        if isinstance(train_action, tuple):
            train_action = train_action[0]
        train_action = train_action.squeeze(0)
        if len(train_action.shape) > 1:
            train_action = train_action[0]

        initialized_policy.export(export_dir, backend)
        inference_model = InferenceModel(export_dir)

        torch.manual_seed(42)
        inference_input = single_observation.to_numpy().to_dict(flatten=False)
        inference_output = inference_model.select_action(inference_input)
        inference_output = torch.as_tensor(inference_output)
        inference_output_cpu: torch.Tensor = inference_output.cpu().squeeze(0)
        if len(inference_output_cpu.shape) > 1:
            inference_output_cpu = inference_output_cpu[0]

        torch.testing.assert_close(inference_output_cpu.to(train_action.dtype), train_action, rtol=0.2, atol=0.2)


@pytest.mark.parametrize("policy_name", FIRST_PARTY_POLICIES_WITH_EXPORT, indirect=True)
class TestE2E(CoreE2ETests, ExportE2ETests):
    """E2E tests for first-party policies with export support."""

    @pytest.fixture(scope="class")
    def datamodule(self) -> LeRobotDataModule:
        """Create datamodule for first-party policies."""
        return LeRobotDataModule(
            repo_id="lerobot/pusht",
            train_batch_size=8,
            episodes=list(range(10)),
        )
