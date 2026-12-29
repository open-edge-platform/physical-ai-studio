# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Base Lightning Module for Policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from typing import IO, TYPE_CHECKING, Any, ClassVar, Self

import lightning as L  # noqa: N812
import torch

from physicalai.data import Observation
from physicalai.eval import Rollout

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from physicalai.config import Config

    from physicalai.gyms import Gym

    from .model import Model


class Policy(L.LightningModule, ABC):
    """Base Lightning Module for Policies.

    Provides common functionality for all policies including:
    - Action queue management for action chunking
    - Gym evaluation with torchmetrics
    - Device transfer hooks
    """

    # Opt in only when the checkpoint can rebuild the policy without its pretrained base.
    skip_pretrained_on_checkpoint_load: ClassVar[bool] = False
    # Type of the checkpoint's ``policy_config``. When set, the CLI restores the policy through
    # ``from_config``, which must accept every constructor argument that is not a config field.
    policy_config_class: ClassVar[type[Config] | None] = None

    def __init__(self, n_action_steps: int = 1) -> None:
        """Initialize the Base Lightning Module for Policies.

        Args:
            n_action_steps: Number of action steps to execute per chunk.
                Used for action queue sizing. Defaults to 1 (no chunking).
        """
        super().__init__()
        # Only set model attribute if the subclass hasn't defined it as a property
        # (e.g., LeRobot wrappers define model as a property that returns _lerobot_policy)
        if not isinstance(getattr(type(self), "model", None), property):
            self.model: Model | None = None

        # Action queue for action chunking (unified across all policies)
        self._action_queue: deque[torch.Tensor] = deque(maxlen=n_action_steps)
        self._n_action_steps = n_action_steps

        # Initialize torchmetrics-based rollout metrics for validation and testing
        self.val_rollout = Rollout()
        self.test_rollout = Rollout()

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path | IO[bytes],
        map_location: torch.device | str | int | Callable | dict | None = None,
        hparams_file: str | Path | None = None,
        strict: bool | None = None,  # noqa: FBT001
        weights_only: bool | None = None,  # noqa: FBT001
        **kwargs: Any,  # noqa: ANN401
    ) -> Self:
        """Restore a policy from a Lightning checkpoint.

        Args:
            checkpoint_path: Checkpoint path, URL, or open binary file.
            map_location: Device mapping for checkpoint tensors.
            hparams_file: Optional YAML or CSV file with replacement hyperparameters.
            strict: Whether checkpoint keys must match the policy state dict exactly.
            weights_only: Whether to restrict deserialization to tensors and safe types.
            **kwargs: Constructor overrides. Policies that can rebuild from a full checkpoint
                always clear ``pretrained_name_or_path`` to skip the base weight load.

        Returns:
            The restored policy.
        """
        if cls.skip_pretrained_on_checkpoint_load:
            kwargs["pretrained_name_or_path"] = None
        return super().load_from_checkpoint(
            checkpoint_path,
            map_location=map_location,
            hparams_file=hparams_file,
            strict=strict,
            weights_only=weights_only,
            **kwargs,
        )

    def transfer_batch_to_device(
        self,
        batch: Observation,
        device: torch.device,
        dataloader_idx: int,
    ) -> Observation:
        """Transfer batch to device.

        PyTorch Lightning hook to move custom batch types to the correct device.
        This is called automatically by Lightning before the batch is passed to
        training_step, validation_step, etc.

        For Observation objects, uses the custom .to(device) method.
        For other types, delegates to the parent class implementation.

        Args:
            batch: The batch to move to device
            device: Target device
            dataloader_idx: Index of the dataloader (unused, required by Lightning API)

        Returns:
            Batch moved to the target device
        """
        if isinstance(batch, Observation):
            return batch.to(device)

        return super().transfer_batch_to_device(batch, device, dataloader_idx)

    @abstractmethod
    def forward(self, batch: Observation) -> Any:  # noqa: ANN401
        """Perform forward pass of the policy.

        The behavior of this method depends on the model's training mode:
        - In training mode: Should return loss information for backpropagation
          (typically a loss tensor or tuple of (loss, loss_dict))
        - In evaluation mode: Should return action chunk predictions

        The input batch is an Observation dataclass that can be converted to
        the format expected by the model using `.to_dict()` or `.to_lerobot_dict()`.

        Args:
            batch (Observation): Input batch of observations

        Returns:
            The return type depends on the training mode and specific policy implementation:
            - Training mode: Loss information (torch.Tensor or tuple[torch.Tensor, dict])
            - Evaluation mode: Action chunk tensor of shape (B, T, D) or (T, D)

        Example implementation:
            ```python
            def forward(self, batch: Observation) -> torch.Tensor | tuple[torch.Tensor, dict]:
                if self.training:
                    return self.model(batch)
                return self.predict_action_chunk(batch)
            ```
        """

    @abstractmethod
    def predict_action_chunk(self, batch: Observation) -> torch.Tensor:
        """Predict a chunk of actions from observation.

        This is the core inference method that predicts multiple future actions
        (action chunking). Subclasses must implement this method.

        Args:
            batch: Input batch of observations.

        Returns:
            Action chunk tensor of shape (B, T, D) or (T, D) where T is chunk size.
        """

    def select_action(self, batch: Observation) -> torch.Tensor:
        """Select a single action using action chunking with queue.

        This method implements the standard action chunking pattern:
        1. Check if there are queued actions from previous predictions
        2. If queue is empty, predict a new action chunk via predict_action_chunk()
        3. Queue the predicted actions and return the first one

        For policies that don't use action chunking (n_action_steps=1),
        this simply calls predict_action_chunk() and returns the action.

        Args:
            batch: Input batch of observations.

        Returns:
            Single action tensor of shape (B, D) or (D,).
        """
        # Check queue first
        queued = self._get_queued_action()
        if queued is not None:
            return queued

        # Predict new action chunk and queue
        actions = self.predict_action_chunk(batch)
        return self._queue_actions(actions)

    def reset(self) -> None:
        """Reset the policy state.

        Clears the action queue and any other stateful components.
        Called when the environment is reset to start a new episode.
        """
        self._action_queue.clear()

    def _queue_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Queue predicted actions and return the first one.

        This implements action chunking: the model predicts multiple actions,
        they are queued, and returned one at a time on subsequent calls.

        Args:
            actions: Predicted actions of shape (B, T, D) or (T, D).

        Returns:
            First action from the queue.
        """
        # Handle (B, T, D) -> split along T dimension
        if actions.dim() == 3:  # noqa: PLR2004
            # Transpose to (T, B, D), then truncate to _n_action_steps and extend queue
            self._action_queue.extend(actions.transpose(0, 1)[: self._n_action_steps])
        else:
            # Already (T, D), truncate to _n_action_steps and extend
            self._action_queue.extend(actions[: self._n_action_steps])
        return self._action_queue.popleft()

    def _get_queued_action(self) -> torch.Tensor | None:
        """Get next action from queue if available.

        Returns:
            Next queued action or None if queue is empty.
        """
        if len(self._action_queue) > 0:
            return self._action_queue.popleft()
        return None

    def evaluate_gym(self, batch: Gym, batch_idx: int, stage: str) -> dict[str, float]:
        """Evaluate policy on gym environment and log metrics using torchmetrics.

        This method uses the torchmetrics-based Rollout for proper distributed
        synchronization and state management. It runs a rollout and updates the
        appropriate metric (val or test), which will be aggregated at epoch end.

        Args:
            batch: Gym environment to evaluate
            batch_idx: Index of the batch (used as seed for reproducibility)
            stage: Either "val" or "test" for metric prefix

        Returns:
            Dictionary of per-episode metrics with stage prefix (for compatibility)
        """
        # Select the appropriate metric based on stage
        metric = self.val_rollout if stage == "val" else self.test_rollout

        # Update metric with this rollout
        metric.update(env=batch, policy=self, seed=batch_idx)

        # Get the most recent episode metrics from the metric state
        latest_metrics = {
            "sum_reward": metric.all_sum_rewards[-1].item(),  # type: ignore[index]
            "max_reward": metric.all_max_rewards[-1].item(),  # type: ignore[index]
            "episode_length": int(metric.all_episode_lengths[-1].item()),  # type: ignore[index]
        }

        # Log per-episode metrics (on_step=True for immediate feedback)
        per_episode_dict = {f"{stage}/gym/episode/{k}": v for k, v in latest_metrics.items()}
        self.log_dict(per_episode_dict, on_step=True, on_epoch=False, batch_size=1)

        # Return metrics with prefix (for backward compatibility and Lightning consumption)
        return {f"{stage}/gym/{k}": v for k, v in latest_metrics.items()}

    def validation_step(self, batch: Gym | Observation, batch_idx: int) -> dict[str, float] | torch.Tensor:
        """Validation step for the policy.

        Dispatches based on batch type:
        - ``Gym``: runs environment rollouts (gym-based evaluation).
        - ``Observation``: computes forward-pass loss (eval-loss evaluation).

        Args:
            batch: Either a Gym environment or an Observation batch.
            batch_idx: Index of the batch.

        Returns:
            Gym mode: dictionary of rollout metrics.
            Eval-loss mode: loss tensor.
        """
        if isinstance(batch, Observation):
            loss, loss_dict = self.compute_val_loss(batch)
            self.log("val/loss", loss_dict["loss"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
            self.log_action_error(batch, loss_dict.get("action_pred"))
            return loss
        return self.evaluate_gym(batch, batch_idx, stage="val")

    def log_action_error(self, batch: Observation, action_pred: torch.Tensor | float | None = None) -> None:
        """Log the mean absolute action error in dataset units, overall and per action dimension.

        Only the executed part of the chunk (the first ``n_action_steps``) is
        scored, and padded steps past the episode end are skipped. Logs
        ``val/action_error`` and ``val/action_error/<name>``, named after the
        dataset's action ``names`` when available.

        Args:
            batch: Validation batch with raw ground-truth actions.
            action_pred: Denormalized predicted chunk ``(B, T, D)``, usually
                ``compute_val_loss``'s ``"action_pred"``. Computed with
                :meth:`predict_action_chunk` when not a tensor.
        """
        target = batch.action
        if not isinstance(target, torch.Tensor) or target.dim() != 3:  # noqa: PLR2004
            return
        pred = action_pred if isinstance(action_pred, torch.Tensor) else self.predict_action_chunk(batch)
        steps = min(self._n_action_steps, pred.shape[1], target.shape[1])
        dims = target.shape[-1]
        error = (pred[:, :steps, :dims].float() - target[:, :steps].float()).abs()

        is_pad = (batch.extra or {}).get("action_is_pad")
        valid = torch.ones(error.shape[:2], device=error.device) if is_pad is None else (~is_pad[:, :steps]).float()
        num_valid = valid.sum()
        per_dim = (error * valid.unsqueeze(-1)).sum(dim=(0, 1)) / num_valid.clamp_min(1)

        names = self._action_names(dims)
        metrics = {f"val/action_error/{name}": value for name, value in zip(names, per_dim, strict=True)}
        metrics["val/action_error"] = per_dim.mean()
        # Weight epoch means by scored steps, since examples can have different amounts of padding.
        self.log_dict(metrics, on_step=False, on_epoch=True, sync_dist=True, batch_size=int(num_valid))

    def _action_names(self, dims: int) -> list[str]:
        """Per-dimension action names from the training dataset, or ``joint_<i>`` if unavailable.

        Returns:
            One name per action dimension.
        """
        try:
            names = self.trainer.datamodule.train_dataset.raw_features["action"]["names"]  # type: ignore[attr-defined]
        except (AttributeError, KeyError, TypeError, RuntimeError):
            names = None
        if isinstance(names, dict):  # older LeRobot datasets: {"motors": [...]}
            names = next(iter(names.values()), None)
        if isinstance(names, list) and len(names) == dims:
            return [str(name) for name in names]
        return [f"joint_{i}" for i in range(dims)]

    def compute_val_loss(self, batch: Observation) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        """Compute validation loss on a batch.

        Subclasses must override this to define how validation loss is computed.
        For example, diffusion/flow-matching policies should run the full
        denoising loop and compare predicted vs ground-truth actions (action
        prediction MSE), rather than reusing the stochastic training loss.

        Policies that already run inference here should also return the
        denormalized predicted chunk under ``"action_pred"``, so
        :meth:`log_action_error` reuses it instead of predicting again.

        Args:
            batch: Observation batch (must contain ground-truth actions).

        Returns:
            Tuple of (loss tensor, dict with at least a ``"loss"`` key).

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError

    def test_step(self, batch: Gym, batch_idx: int) -> dict[str, float]:
        """Test step for the policy.

        Runs gym-based testing by executing rollouts in the environment.
        The DataModule's test_dataloader returns Gym environment instances directly.

        Args:
            batch: Gym environment to evaluate
            batch_idx: Index of the batch (used as seed for reproducibility)

        Returns:
            Dictionary of metrics from the gym rollout evaluation
        """
        return self.evaluate_gym(batch, batch_idx, stage="test")

    def on_validation_epoch_end(self) -> None:
        """Compute and log aggregated validation metrics at the end of the epoch.

        This hook is called by Lightning after all validation_step calls are complete.
        For gym-based validation it computes aggregated statistics across all rollouts.
        For eval-loss validation the metrics are already logged per-step; nothing extra needed.
        """
        # Only aggregate gym metrics if rollouts were actually recorded
        if not self.val_rollout.all_sum_rewards:
            return

        # Compute aggregated metrics (automatically synced across GPUs)
        metrics = self.val_rollout.compute()

        # Log aggregated metrics (exclude n_episodes from logging)
        aggregated_dict = {f"val/gym/{k}": v for k, v in metrics.items() if k != "n_episodes"}
        self.log_dict(aggregated_dict, prog_bar=True, on_epoch=True, sync_dist=True)

        # Reset metric for next epoch
        self.val_rollout.reset()

    def on_test_epoch_end(self) -> None:
        """Compute and log aggregated test metrics at the end of the test run.

        This hook is called by Lightning after all test_step calls are complete.
        It computes aggregated statistics across all rollouts and logs them with
        proper distributed synchronization.
        """
        # Compute aggregated metrics (automatically synced across GPUs)
        metrics = self.test_rollout.compute()

        # Log aggregated metrics (exclude n_episodes from logging)
        aggregated_dict = {f"test/gym/{k}": v for k, v in metrics.items() if k != "n_episodes"}
        self.log_dict(aggregated_dict, prog_bar=True, on_epoch=True, sync_dist=True)

        # Reset metric for next test run
        self.test_rollout.reset()
