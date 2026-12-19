"""Discover trainable policies in the process that will execute the training job."""

from collections.abc import Callable
from importlib import metadata

from loguru import logger
from packaging.requirements import Requirement
from pydantic import BaseModel, Field

from training.policy_training_configuration import (
    BatchSize,
    EpochCount,
    LoraDefaults,
    PolicyCameraSlot,
    PolicyTrainingConfiguration,
    PolicyTrainingDefaults,
    Precision,
    StepCount,
    ValidationDefaults,
)


class ACTTrainingDefaults(PolicyTrainingDefaults):
    """Starting defaults based on the single-arm SO101 reference recipe."""

    batch_size: BatchSize = Field(
        default=8, description="The ACT reference uses batch size 8. Larger images and more cameras need more memory."
    )
    max_epochs: EpochCount | None = Field(
        default=10,
        description="Ten epochs is the starting budget for the 200-episode SO101 reference. Adjust for your dataset.",
    )
    precision: Precision = Field(default="32-true", description="The single-arm ACT reference uses FP32.")


class SmolVLATrainingDefaults(PolicyTrainingDefaults):
    """Starting defaults based on the SO100 pick-and-place reference."""

    batch_size: BatchSize = Field(
        default=64,
        description="The SO100 pick-and-place reference uses batch 64. Reduce it if GPU memory is insufficient.",
    )
    max_steps: StepCount | None = Field(
        default=20_000,
        description="The SO100 pick-and-place reference uses 20,000 optimizer updates. Validate on your robot.",
    )
    precision: Precision = Field(default="32-true", description="The single-robot reference uses FP32.")


class Pi05LoraDefaults(LoraDefaults):
    """Pi0.5 adapter settings for the native LoRA recipe."""

    rank: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Start at 32; try 16 if a small dataset overfits, or 64 for more capacity with plenty of data.",
    )
    alpha: int | None = Field(default=32, ge=1, description="Scaling numerator; null uses the rank.")


class Pi05TrainingDefaults(PolicyTrainingDefaults):
    """Provisional single-robot defaults for native Pi0.5 LoRA fine-tuning."""

    batch_size: BatchSize = Field(
        default=16,
        description="Batch 16 is a provisional native LoRA starting point. Reduce it if memory is insufficient.",
    )
    max_epochs: EpochCount | None = Field(
        default=25,
        description="Twenty-five epochs is a starting point, not a budget validated by physical rollouts.",
    )
    lora: Pi05LoraDefaults | None = Field(
        default_factory=Pi05LoraDefaults,
        description="LoRA fine-tuning. The library automatically applies a 10x learning-rate multiplier.",
    )


class MolmoAct2LoraDefaults(LoraDefaults):
    """MolmoAct2 VLM adapter settings from the native reference."""

    rank: int = Field(default=64, ge=1, le=256, description="Rank 64 matches the native MolmoAct2 baseline.")
    alpha: int | None = Field(default=16, ge=1, description="Alpha 16 matches the native MolmoAct2 baseline.")


class MolmoAct2TrainingDefaults(PolicyTrainingDefaults):
    """Starting defaults for the general checkpoint and one robot."""

    max_epochs: EpochCount | None = Field(
        default=8,
        description="Eight epochs is the single-robot reference budget on 200 SO101 episodes. Adjust for your dataset.",
    )
    lora: MolmoAct2LoraDefaults | None = Field(
        default_factory=MolmoAct2LoraDefaults,
        description="Adapt the VLM with LoRA while keeping the full action expert trainable.",
    )


class Rldx1TrainingDefaults(PolicyTrainingDefaults):
    """Starting budget for RLDX-1; not a validated single-robot recipe."""

    max_epochs: EpochCount | None = Field(
        default=5,
        description="Five epochs is a starting budget, not a validated recipe. Review validation loss for your task.",
    )


class Xr0TrainingDefaults(PolicyTrainingDefaults):
    """Starting budget for XR0; not the full SO101 reference recipe."""

    max_epochs: EpochCount | None = Field(
        default=5,
        description=(
            "Five epochs is a starting point. The SO101 reference uses 30,000 optimizer steps and "
            "gradient accumulation; these defaults do not reproduce the full recipe."
        ),
    )


POLICY_TRAINING_CONFIGURATIONS: dict[str, PolicyTrainingConfiguration] = {
    "act": PolicyTrainingConfiguration.from_defaults(ACTTrainingDefaults(num_workers=4)),
    "smolvla": PolicyTrainingConfiguration.from_defaults(SmolVLATrainingDefaults(max_epochs=None, num_workers=4)),
    "pi05": PolicyTrainingConfiguration.from_defaults(Pi05TrainingDefaults(compile_model=True)),
    "molmoact2": PolicyTrainingConfiguration.from_defaults(MolmoAct2TrainingDefaults(batch_size=16, num_workers=8)),
    "rldx1": PolicyTrainingConfiguration.from_defaults(Rldx1TrainingDefaults()),
    "xr0": PolicyTrainingConfiguration.from_defaults(Xr0TrainingDefaults(validation=ValidationDefaults(split=0.05))),
}
"""Per-policy recipe overrides; absent policies use the shared defaults."""

DEFAULT_POLICY_TRAINING_CONFIGURATION = PolicyTrainingConfiguration.from_defaults(PolicyTrainingDefaults())

POLICY_CAMERA_SLOTS: dict[str, list[PolicyCameraSlot]] = {
    "smolvla": [
        PolicyCameraSlot(
            id="camera1",
            name="Overview",
            description=(
                "The scene view: a fixed camera that sees the workspace and the robot in it. "
                "SmolVLA is pretrained with this view in its first camera slot, so mapping a wrist "
                "camera here means the policy sees something quite different from what it was trained on."
            ),
            is_required=True,
        ),
        PolicyCameraSlot(
            id="camera2",
            name="Gripper",
            description=(
                "The wrist or gripper view: a camera mounted on the arm that sees what the gripper is "
                "about to grasp. Leave it empty when the robot has no wrist camera — the slot is then skipped."
            ),
            is_required=False,
        ),
        PolicyCameraSlot(
            id="camera3",
            name="Extra",
            description=(
                "A third view — a second scene angle or a second wrist camera. Leave it empty when the "
                "setup has only two cameras."
            ),
            is_required=False,
        ),
    ],
}


def get_policy_training_configuration(policy: str) -> PolicyTrainingConfiguration:
    """Return the defaults and camera metadata without importing the policy."""
    configuration = POLICY_TRAINING_CONFIGURATIONS.get(policy, DEFAULT_POLICY_TRAINING_CONFIGURATION)
    return configuration.model_copy(update={"camera_slots": POLICY_CAMERA_SLOTS.get(policy, [])})


# Hub dependencies are lazy and configuration-dependent. Inspect each policy's
# from_pretrained/hf_hub_download/Auto* calls when changing its default repositories.
HUGGINGFACE_REQUIREMENTS = {
    "molmoact2": (("allenai/MolmoAct2", False),),
    "pi05": (("lerobot/pi05_base", True), ("google/paligemma-3b-pt-224", True)),
    "smolvla": (("lerobot/smolvla_base", False),),
    "rldx1": (("RLWRLD/RLDX-1-PT", False),),
    "xr0": (("XiaomiRobotics/Xiaomi-Robotics-0-Pretrain", False), ("Qwen/Qwen3-VL-4B-Instruct", False)),
}

# These describe the provisioned AWS image, not locally installed capabilities.
AWS_POLICY_INSTANCE_TYPES = {
    "act": "g4dn.2xlarge",
    "pi05": "g6e.2xlarge",
    "smolvla": "g4dn.2xlarge",
    "molmoact2": "g7e.8xlarge",
}
AWS_POLICY_EXPORT_BACKENDS = {
    "act": ["torch", "openvino", "onnx", "executorch"],
    "pi05": ["torch", "openvino"],
    "smolvla": ["torch", "openvino"],
    "molmoact2": ["torch", "openvino"],
}


class AvailablePolicy(BaseModel):
    id: str
    name: str
    description: str
    min_vram: int | None


class PolicyCatalog(BaseModel):
    available: list[AvailablePolicy]
    backends: dict[str, list[str]]


# Only policies whose constructors support Studio's training job are selectable.
_STUDIO_POLICIES = {
    "act": AvailablePolicy(
        id="act",
        name="ACT",
        description="Action Chunking with Transformers, lightweight and fast to train (BSD 3-Clause license)",
        min_vram=2 * 1024**3,
    ),
    "molmoact2": AvailablePolicy(
        id="molmoact2",
        name="MolmoAct2",
        description="Vision-Language-Action model with flow-matching action generation (Apache 2.0 license)",
        min_vram=80 * 1024**3,
    ),
    "pi05": AvailablePolicy(
        id="pi05",
        name="Pi0.5",
        description="Flow-matching VLA with discrete state encoding and longer context (Gemma license)",
        min_vram=40 * 1024**3,
    ),
    "rldx1": AvailablePolicy(
        id="rldx1",
        name="RLDX-1",
        description="General-purpose robot foundation model for dexterous manipulation (RLWRLD Model License v1.0)",
        min_vram=40 * 1024**3,
    ),
    "smolvla": AvailablePolicy(
        id="smolvla",
        name="SmolVLA",
        description="Small Vision-Language-Action model based on SmolVLM2-500M (Apache 2.0 license)",
        min_vram=3 * 1024**3,
    ),
    "xr0": AvailablePolicy(
        id="xr0",
        name="XR0",
        description=(
            "Vision-Language-Action model with a Qwen3-VL backbone and flow-matching action expert (Apache 2.0 license)"
        ),
        min_vram=60 * 1024**3,
    ),
}


def missing_policy_dependencies(name: str) -> list[str]:
    """Check extras without loading deferred model dependencies."""
    missing = []
    for raw in metadata.requires("physicalai-train") or []:
        requirement = Requirement(raw)
        marker = requirement.marker
        if marker is None or not marker.evaluate({"extra": name}) or marker.evaluate({"extra": ""}):
            continue
        try:
            installed_version = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            missing.append(requirement.name)
        else:
            if installed_version not in requirement.specifier:
                missing.append(f"{requirement.name}{requirement.specifier} (installed {installed_version})")
    return missing


def available_policy_classes(
    missing_dependencies: Callable[[str], list[str]] = missing_policy_dependencies,
    warning: Callable[..., None] = logger.warning,
) -> dict[str, tuple[type, list[str]]]:
    """Resolve policies and backends installed in this Python environment."""
    from physicalai.policies import get_physicalai_policy_class, list_physicalai_policies

    classes = {}
    for name in list_physicalai_policies():
        if name not in _STUDIO_POLICIES:
            continue
        if missing := missing_dependencies(name):
            warning("Policy {} is unavailable (missing optional dependencies): {}", name, ", ".join(missing))
            continue
        try:
            cls = get_physicalai_policy_class(name)
            backends = (
                [str(b) for b in cls.get_supported_export_backends()]
                if hasattr(cls, "get_supported_export_backends")
                else []
            )
            classes[name] = (cls, backends)
        except ImportError as exc:
            warning("Policy {} is unavailable: {}", name, exc)
    return classes


def policy_catalog(classes: dict[str, tuple[type, list[str]]]) -> PolicyCatalog:
    """Describe the policies and backends of this process."""
    return PolicyCatalog(
        available=[_STUDIO_POLICIES[name] for name in classes],
        backends={name: backends for name, (_, backends) in classes.items()},
    )


def declared_policy_catalog(backends: dict[str, list[str]]) -> PolicyCatalog:
    """Describe an image's declared capabilities without importing local policies."""
    return PolicyCatalog(
        available=[
            _STUDIO_POLICIES.get(name)
            or AvailablePolicy(id=name, name=name, description="Policy declared by the trainer", min_vram=None)
            for name in backends
        ],
        backends=backends,
    )


def is_local_policy_available(policy: str) -> bool:
    """Check scheduling eligibility without importing policy implementations or contacting trainers.

    Execution verifies constructors and capabilities separately. Never use the
    local inventory to gate remote training or reads of saved jobs and models.
    """
    try:
        from physicalai.policies import list_physicalai_policies

        if policy not in list_physicalai_policies() or policy not in _STUDIO_POLICIES:
            return False
        return not missing_policy_dependencies(policy)
    except (ImportError, ValueError, metadata.PackageNotFoundError):
        return False
