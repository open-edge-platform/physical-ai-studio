# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Native LeRobot CLI option parsing, settings flattening, device resolution, and config schema."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pydantic_core import core_schema

from packaging.version import Version

from physicalai.engine import Environment, locked_version, resolve_accelerator, supported_versions

_SETTING_NAME_RE = re.compile(r"[a-zA-Z0-9_-]+(?:\.[a-zA-Z0-9_-]+)*")
_MAX_SETTING_DEPTH = 10
_CLI_OPTIONS = ("--policy.device", "--policy.type", "--policy.path", "--config_path")


def dataclass_json_schema(config_type: type) -> dict[str, Any]:
    """Return the JSON schema of a native LeRobot config dataclass.

    LeRobot configs have ``torch.dtype`` fields (``policy.dtype`` and the FSDP mixed-precision
    dtypes), which pydantic cannot describe. The CLI takes them as dtype names such as
    ``bfloat16``, so the schema describes them as strings.

    Returns:
        The JSON schema of *config_type*.
    """
    import torch  # ruff: ignore[import-outside-top-level]
    from pydantic import ConfigDict, TypeAdapter  # ruff: ignore[import-outside-top-level]
    from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue  # ruff: ignore[import-outside-top-level]

    class _NativeConfigSchema(GenerateJsonSchema):
        def is_instance_schema(self, schema: core_schema.IsInstanceSchema) -> JsonSchemaValue:
            if schema.get("cls") is torch.dtype:
                return {"type": "string", "description": "Torch dtype name, for example `bfloat16`."}
            return super().is_instance_schema(schema)

    had_config = "__pydantic_config__" in vars(config_type)
    previous = vars(config_type).get("__pydantic_config__")
    config_type.__pydantic_config__ = ConfigDict(arbitrary_types_allowed=True)  # type: ignore[attr-defined]
    try:
        return TypeAdapter(config_type).json_schema(schema_generator=_NativeConfigSchema)
    finally:
        if had_config:
            config_type.__pydantic_config__ = previous  # type: ignore[attr-defined]
        else:
            del config_type.__pydantic_config__  # type: ignore[attr-defined]


def settings_to_flags(settings: Mapping[str, Any]) -> list[str]:
    """Convert nested native settings to LeRobot dotted CLI flags.

    Returns:
        One native ``--field=value`` token per setting.
    """
    flattened: dict[str, object] = {}
    flatten_settings(settings, "", flattened)
    return [f"--{name}={native_value(value)}" for name, value in flattened.items()]


def flatten_settings(
    settings: Mapping[str, Any],
    prefix: str,
    output: dict[str, object],
    *,
    depth: int = 0,
) -> None:
    """Flatten nested native setting mappings into dotted keys.

    Raises:
        ValueError: If nesting exceeds ``_MAX_SETTING_DEPTH`` or a setting name is invalid.
    """
    if depth > _MAX_SETTING_DEPTH:
        msg = f"LeRobot settings exceed the maximum nesting depth of {_MAX_SETTING_DEPTH}."
        raise ValueError(msg)
    for raw_name, value in settings.items():
        if not isinstance(raw_name, str) or _SETTING_NAME_RE.fullmatch(raw_name) is None:
            msg = f"Invalid LeRobot setting name {raw_name!r}."
            raise ValueError(msg)
        name = f"{prefix}.{raw_name}" if prefix else raw_name
        if isinstance(value, Mapping):
            flatten_settings(value, name, output, depth=depth + 1)
        else:
            output[name] = value


def native_value(value: object) -> str:
    """Format a Python setting value for LeRobot's native CLI flags.

    Returns:
        Serialized string value for a ``--key=value`` CLI flag.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    return str(value)


def resolve_worker_device(device: object, *, allowed: tuple[str, ...]) -> tuple[str, str]:
    """Resolve a requested LeRobot device string to ``(device, worker_accelerator)``.

    Returns:
        Pair of ``(resolved_device, worker_accelerator)``.
    """
    if not isinstance(device, str) or not device.strip() or device.strip().lower() == "auto":
        accelerator = resolve_accelerator("auto", allowed=allowed)
        return accelerator, accelerator
    accelerator = _accelerator_for_device(device)
    return device, resolve_accelerator(accelerator, allowed=allowed)


def _accelerator_for_device(device: str) -> str:
    normalized = device.strip().lower()
    if normalized == "cpu":
        return "cpu"
    if normalized == "xpu" or normalized.startswith("xpu:"):
        return "xpu"
    if normalized == "cuda" or normalized.startswith("cuda:"):
        return "cuda"
    msg = f"Unsupported LeRobot device {device!r}; choose cpu, cuda, xpu, or auto."
    raise ValueError(msg)


def settings_device(flattened: Mapping[str, object]) -> str | None:
    """Return the configured ``policy.device`` from flattened settings, if non-empty."""
    device = flattened.get("policy.device")
    return device if isinstance(device, str) and device.strip() else None


def cli_options(arguments: Sequence[str]) -> dict[str, str]:
    """Collect the native options the engine reads, in ``--name=value`` or ``--name value`` form.

    Returns:
        The last value given for each option in :data:`_CLI_OPTIONS`.
    """
    found: dict[str, str] = {}
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        for option in _CLI_OPTIONS:
            if argument.startswith(f"{option}="):
                found[option] = argument.partition("=")[2]
                break
            if argument == option and index + 1 < len(arguments):
                index += 1
                found[option] = arguments[index]
                break
        index += 1
    return found


def device_from_cli(options: Mapping[str, str]) -> str | None:
    """Inspect parsed CLI flags or referenced local config files for a configured device.

    Returns:
        Configured device string, or ``None`` if unset.
    """
    configured_device = options.get("--policy.device")
    if configured_device is not None:
        return configured_device
    return _device_from_config(options.get("--policy.path"), policy_config=True) or _device_from_config(
        options.get("--config_path"),
    )


def _device_from_config(config_path: str | None, *, policy_config: bool = False) -> str | None:
    if config_path is None:
        return None
    path = Path(config_path).expanduser()
    if path.is_dir():
        names = ("config.json", "train_config.json") if policy_config else ("train_config.json", "config.json")
        candidates = tuple(path / name for name in names)
    elif path.is_file():
        candidates = (path,)
    else:
        return None

    for candidate in candidates:
        data = load_native_config(candidate)
        if not isinstance(data, Mapping):
            continue
        policy = data.get("policy")
        if isinstance(policy, Mapping):
            device = policy.get("device")
            if isinstance(device, str) and device.strip():
                return device
        device = data.get("device")
        if isinstance(device, str) and device.strip():
            return device
    return None


def load_native_config(path: Path) -> object:
    """Read a local LeRobot JSON or YAML config.

    Returns:
        The parsed content, or ``None`` if the file cannot be read or parsed.
    """
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # ruff: ignore[import-outside-top-level]  # LeRobot accepts YAML native configs.
        except ImportError:
            return None
        try:
            return yaml.safe_load(content)
        except yaml.YAMLError:
            return None
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return None


def host_lerobot_version(env: Environment) -> Version:
    """Verify the host LeRobot installation matches the locked worker version.

    Returns:
        The verified host :class:`packaging.version.Version`.

    Raises:
        RuntimeError: If the host package is missing, out of range, or mismatched.
    """
    if env.package is None:
        msg = f"Environment {env.name!r} has no package configured."
        raise RuntimeError(msg)
    try:
        host_version = Version(metadata.version(env.package))
    except (metadata.PackageNotFoundError, ValueError) as exc:
        msg = "LeRobot config objects require the host LeRobot package to be installed."
        raise RuntimeError(msg) from exc
    required_version = locked_version(env)
    supported = supported_versions(env)
    if supported is not None and host_version not in supported:
        msg = f"Host LeRobot version {host_version} is outside the plugin's supported range {supported}."
        raise RuntimeError(msg)
    if host_version != required_version:
        msg = (
            f"Host LeRobot version {host_version} does not match the worker lock's version "
            f"{required_version}; use native CLI arguments or install matching versions."
        )
        raise RuntimeError(msg)
    return host_version
