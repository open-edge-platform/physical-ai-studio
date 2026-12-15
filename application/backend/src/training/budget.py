"""Resolved training budgets, independent of their serialized representation."""

from dataclasses import dataclass
from typing import Literal

DEFAULT_MAX_EPOCHS = 5


@dataclass(frozen=True, slots=True)
class TrainingBudget:
    """A teacher budget and optional additional distillation in the same unit."""

    unit: Literal["epochs", "steps"]
    teacher_count: int
    distill_count: int | None = None

    @classmethod
    def from_limits(
        cls,
        max_epochs: int | None,
        max_steps: int | None,
        *,
        distill_epochs: int | None = None,
        distill_steps: int | None = None,
    ) -> "TrainingBudget":
        """Resolve validated flat limits, giving historical epoch limits precedence."""
        if max_epochs is None and max_steps is not None:
            return cls("steps", max_steps, distill_steps)
        return cls("epochs", max_epochs if max_epochs is not None else DEFAULT_MAX_EPOCHS, distill_epochs)

    @property
    def total(self) -> int:
        """Distillation extends the run instead of shortening the teacher phase."""
        return self.teacher_count + (self.distill_count or 0)

    @property
    def distill_start(self) -> int | None:
        """The phase boundary in the budget's unit, if distillation is enabled."""
        return self.teacher_count if self.distill_count is not None else None
