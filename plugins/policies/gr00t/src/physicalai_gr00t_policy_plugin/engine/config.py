# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Typed GR00T fine-tuning settings that map onto the native CLI."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, get_origin, get_type_hints

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

DEFAULT_BASE_MODEL = "nvidia/GR00T-N1.7-3B"


@dataclass(frozen=True)
class Gr00tTrainConfig:
    """Native GR00T N1.7 fine-tuning settings.

    Field names mirror upstream ``FinetuneConfig``; :meth:`to_argv` renders the
    exact flags that ``gr00t/experiment/launch_finetune.py`` accepts.

    Attributes:
        dataset_path: LeRobot v2.1 or v3.0 dataset with GR00T's ``meta/modality.json``.
        output_dir: Native output directory; the final checkpoint is written here.
        embodiment_tag: Upstream embodiment tag name or value, such as ``LIBERO_PANDA``.
        base_model_path: Hugging Face repository or local base checkpoint.
        backbone_source: Development-only replacement for the checkpoint's
            backbone repository. Use it only when the upstream backbone
            repository is unavailable; packages record the substitution.
        extra_args: Additional native flags appended unchanged.
    """

    _cli_excluded_fields: ClassVar[frozenset[str]] = frozenset({"backbone_source", "extra_args"})
    _schema_title: ClassVar[str] = "GR00T N1.7 fine-tuning"

    dataset_path: str
    output_dir: str
    embodiment_tag: str
    base_model_path: str = DEFAULT_BASE_MODEL
    max_steps: int = 10000
    global_batch_size: int = 64
    learning_rate: float = 1e-4
    save_steps: int = 1000
    save_total_limit: int = 5
    save_only_model: bool = False
    dataloader_num_workers: int = 2
    num_gpus: int = 1
    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True
    use_wandb: bool = False
    modality_config_path: str | None = None
    backbone_source: str | None = None
    extra_args: tuple[str, ...] = field(default_factory=tuple)

    def to_argv(self) -> list[str]:
        """Render kebab-case CLI flags for ``launch_finetune.py``.

        Returns:
            Ordered list of CLI argument tokens.
        """
        argv: list[str] = []
        for item in dataclasses.fields(self):
            if item.name in self._cli_excluded_fields:
                continue
            value = getattr(self, item.name)
            flag = "--" + item.name.replace("_", "-")
            if isinstance(value, bool):
                argv.append(flag if value else flag.replace("--", "--no-", 1))
            elif value is not None:
                argv.extend([flag, str(value)])
        argv.extend(str(token) for token in self.extra_args)
        return argv

    @classmethod
    def from_settings(
        cls,
        settings: Mapping[str, Any],
        *,
        dataset: Path,
        output_dir: Path,
    ) -> Gr00tTrainConfig:
        """Build a config from Studio settings plus Studio-owned paths.

        Returns:
            A config whose dataset and output paths come from Studio.

        Raises:
            ValueError: If *settings* contains unknown keys or ``extra_args``
                overrides Studio-owned ``--dataset-path`` or ``--output-dir``.
        """
        fields = dataclasses.fields(cls)
        known = {item.name for item in fields}
        unknown = sorted(set(settings) - known)
        if unknown:
            msg = f"Unknown GR00T settings: {', '.join(unknown)}."
            raise ValueError(msg)
        hints = get_type_hints(cls)
        values = dict(settings)
        values["dataset_path"] = str(dataset)
        values["output_dir"] = str(output_dir)
        for item in fields:
            if item.name in values and get_origin(hints.get(item.name)) is tuple:
                raw = values[item.name]
                if raw is not None and not isinstance(raw, tuple):
                    values[item.name] = tuple(raw)
        for token in values.get("extra_args") or ():
            flag = str(token).split("=", 1)[0]
            if flag in {"--dataset-path", "--output-dir", "--dataset_path", "--output_dir"}:
                msg = f"extra_args cannot override Studio-owned flag {flag!r}."
                raise ValueError(msg)
        return cls(**values)

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """Return a JSON schema describing this config's fields.

        Returns:
            JSON schema dictionary with title and ``additionalProperties: False``.
        """
        from pydantic import TypeAdapter  # ruff: ignore[import-outside-top-level]

        schema = TypeAdapter(cls).json_schema()
        schema["title"] = cls._schema_title
        schema["additionalProperties"] = False
        return schema


__all__ = ["DEFAULT_BASE_MODEL", "Gr00tTrainConfig"]
