from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_serializer, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from schemas.aws_auth import AwsAuthenticationIssue
from schemas.base_job import BaseJob, JobType
from schemas.dataset_import_job import DatasetImportJobPayload
from schemas.hardware import DeviceType
from schemas.model_export import VariantId, VariantOperation
from schemas.remote_trainer import ModalGpu
from training.job import PEFT_POLICIES, SNAPFLOW_POLICIES

ModalCallId = Annotated[str, Field(pattern=r"^fc-[a-zA-Z0-9]+$", max_length=128)]
RemoteJobId = UUID | ModalCallId


class HttpJobReference(BaseModel):
    """An HTTP trainer job, whether accessed directly or through SSH."""

    type: Literal["http"] = "http"
    id: UUID


class AwsJobReference(BaseModel):
    """An AWS Batch job."""

    type: Literal["aws_batch"] = "aws_batch"
    id: UUID


class ModalJobReference(BaseModel):
    """A Modal function call."""

    type: Literal["modal"] = "modal"
    id: ModalCallId


RemoteJobReference = Annotated[HttpJobReference | AwsJobReference | ModalJobReference, Field(discriminator="type")]
_REMOTE_JOB_REFERENCE_ADAPTER: TypeAdapter[RemoteJobReference] = TypeAdapter(RemoteJobReference)


def remote_job_reference(job_id: object, url: object) -> RemoteJobReference:
    """Restore provider identity from the pinned URL for legacy scalar IDs."""
    if isinstance(job_id, dict):
        return _REMOTE_JOB_REFERENCE_ADAPTER.validate_python(job_id)
    pinned_url = url if isinstance(url, str) else ""
    if pinned_url.startswith("modal://") or (not pinned_url and str(job_id).startswith("fc-")):
        return ModalJobReference(id=str(job_id))
    parsed = UUID(str(job_id))
    return AwsJobReference(id=parsed) if pinned_url.startswith("aws-batch://") else HttpJobReference(id=parsed)


class ModalTrainingOptions(BaseModel):
    """Optional per-job overrides for the deployed Modal function."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["modal"]
    gpu: ModalGpu | None = None


RemoteTrainingOptions = Annotated[ModalTrainingOptions, Field(discriminator="type")]


class ExportBackend(StrEnum):
    """Export formats a policy can produce.

    Mirrors ``physicalai.export.backends.ExportBackend``; kept local so the
    schemas package stays free of a runtime ``physicalai`` import (see
    test_export_backend_matches_library for the parity check).
    """

    ONNX = "onnx"
    OPENVINO = "openvino"
    TORCH = "torch"
    EXECUTORCH = "executorch"


class TrainingPrecision(StrEnum):
    """Supported training precision modes.

    Values align with Lightning's precision strings and can be passed
    directly to ``Trainer(precision=...)``.
    """

    FP32 = "32-true"
    BF16_MIXED = "bf16-mixed"
    BF16_TRUE = "bf16-true"


class TrainingTarget(StrEnum):
    """Where a training job executes."""

    LOCAL = "local"
    REMOTE = "remote"


class JobList(BaseModel):
    jobs: list["Job"]


class TrainingDevice(BaseModel):
    """Device specification for training."""

    type: DeviceType = Field(..., description="Device type, e.g. 'cpu', 'xpu', 'cuda'")
    index: int | None = Field(default=None, ge=0, description="Device index (null for CPU/NPU)")
    all_devices: bool = Field(
        default=False,
        description=(
            "Train on every CUDA device of a remote trainer with DDP. Requires type 'cuda' and no index; "
            "batch size then applies per device."
        ),
    )
    indices: list[int] | None = Field(
        default=None,
        min_length=2,
        description=(
            "Train on these CUDA devices of a remote trainer (two or more indices) with DDP. Requires type 'cuda', "
            "no index, and not all_devices; batch size then applies per device."
        ),
    )

    @property
    def is_multi_device(self) -> bool:
        """Whether the job trains with DDP on several devices (``all_devices`` or ``indices``)."""
        return self.all_devices or self.indices is not None

    @model_validator(mode="after")
    def validate_index_for_device_type(self) -> "TrainingDevice":
        """Ensure index is consistent with the device type.

        Indexed types (cuda, xpu) default to index 0 when omitted.
        Non-indexed types (cpu, npu) ignore a supplied index with a warning.
        ``all_devices`` and ``indices`` require CUDA and no index; ``indices``
        must be distinct, non-negative, and is stored sorted.
        """
        device_type_str = str(self.type).lower()
        if self.is_multi_device:
            option = "all_devices" if self.all_devices else "indices"
            if self.all_devices and self.indices is not None:
                raise ValueError("all_devices and indices are alternatives; set only one")
            if device_type_str != "cuda":
                raise ValueError(f"{option} requires device type 'cuda', got {device_type_str!r}")
            if self.index is not None:
                raise ValueError(f"{option} trains on several devices; it cannot be combined with an index")
            if self.indices is not None:
                if any(index < 0 for index in self.indices):
                    raise ValueError(f"indices must be zero-based device indices, got {self.indices}")
                if len(set(self.indices)) != len(self.indices):
                    raise ValueError(f"indices must not repeat a device, got {self.indices}")
                self.indices = sorted(self.indices)
            return self
        indexed_types = {"cuda", "xpu"}
        non_indexed_types = {"cpu", "npu"}

        if device_type_str in non_indexed_types:
            if self.index is not None:
                logger.warning(
                    "Device type '{}' does not support an index. Got index={}. Disregarding index.",
                    self.type,
                    self.index,
                )
                self.index = None
        elif device_type_str in indexed_types and self.index is None:
            logger.warning(
                "Device type '{}' requires an index (e.g., 'cuda:0', 'xpu:0'). Using default index 0.",
                device_type_str,
            )
            self.index = 0
        return self


_DEFAULT_MAX_EPOCHS = 5
_DEFAULT_SNAPFLOW_DISTILL_EPOCHS = 3


class TrainJobPayloadBase(BaseModel):
    """Saved training configuration, independent of the currently installed policies.

    Extra fields survive branch changes and missing plugins. Request-only
    capability checks and normalization live in `TrainJobRequestPayloadBase`.
    """

    model_config = ConfigDict(extra="allow")

    project_id: UUID
    dataset_id: UUID
    policy: str
    model_name: str
    max_epochs: int | None = Field(
        default=_DEFAULT_MAX_EPOCHS,
        ge=1,
        le=10_000,
        description="Number of training epochs (preferred over max_steps when both are provided)",
    )
    max_steps: int | None = Field(
        default=None,
        ge=1,
        le=100_000,
        description="Number of training steps (legacy; ignored when max_epochs is provided)",
    )
    batch_size: int = Field(default=8, ge=1, le=256, description="Training batch size")

    num_workers: int | Literal["auto"] = Field(default="auto", description="DataLoader workers ('auto' or 0-16)")
    auto_scale_batch_size: bool = Field(
        default=False,
        description="Run batch-size finder before training (power scaling)",
    )
    base_model_id: UUID | None = Field(default=None, description="Model ID to resume training from")
    val_split: float = Field(
        default=0.1,
        ge=0.0,
        lt=1.0,
        description="Fraction of episodes to hold out for eval-loss validation (0 = disabled)",
    )
    device: TrainingDevice | None = Field(default=None, description="Target training device (auto-detected if null)")
    precision: TrainingPrecision = Field(
        default=TrainingPrecision.BF16_MIXED,
        description="Training precision ('32-true', 'bf16-mixed')",
    )
    compile_model: bool = Field(default=False, description="Enable torch.compile for supported policies")
    image_key_reorder_map: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "Camera name -> camera slot index, for a policy pretrained on a fixed camera order (SmolVLA). "
            "Keys are bare camera names ('gripper'), not dataset feature keys: the policy sees its images "
            "as 'images.<name>'. A LeRobot 'observation.' prefix is accepted and stripped. Empty keeps the "
            "dataset's own camera order. When set it must cover every camera the dataset has, since the "
            "policy matches it against the batch's image keys."
        ),
    )
    num_cameras: int = Field(
        default=0,
        ge=0,
        le=8,
        description=(
            "Camera slots the policy reads. Slots not filled by 'image_key_reorder_map' are trained on "
            "masked empty images. 0 keeps only the dataset's cameras."
        ),
    )
    export_backends: list[ExportBackend] | None = Field(
        default=None,
        description=(
            "Export formats to produce after training. Null exports every format the policy supports; "
            "formats the policy does not support are ignored."
        ),
    )
    augment_images: bool = Field(
        default=False,
        description="Apply the default image augmentation pipeline to training images",
    )
    lora_enabled: bool = Field(
        default=False,
        description=(
            "Fine-tune with LoRA/DoRA instead of full fine-tuning: freezes the base model and trains "
            f"small low-rank adapters, using much less memory. Only available for {sorted(PEFT_POLICIES)}."
        ),
    )
    lora_rank: int = Field(
        default=32,
        ge=1,
        le=256,
        description="LoRA rank (dimension of the low-rank decomposition). Ignored unless lora_enabled.",
    )
    lora_alpha: int | None = Field(
        default=None,
        ge=1,
        description=(
            "LoRA scaling numerator (scaling = lora_alpha / lora_rank). None defaults to lora_rank "
            "(scaling = 1.0). Ignored unless lora_enabled."
        ),
    )
    lora_dropout: float = Field(
        default=0.05,
        ge=0.0,
        lt=1.0,
        description="Dropout probability applied to LoRA adapter inputs. Ignored unless lora_enabled.",
    )
    lora_use_dora: bool = Field(
        default=False,
        description=(
            "Use DoRA (Weight-Decomposed Low-Rank Adaptation) instead of plain LoRA; typically improves "
            "quality at low ranks at the cost of slightly more compute/memory. Ignored unless lora_enabled."
        ),
    )
    snapflow_enabled: bool = Field(
        default=False,
        description=(
            "Enable SnapFlow self-distillation, producing a policy that generates an action chunk "
            "in a single denoising step. This results in much faster inference but can reduce accuracy. "
            f"Only available for flow-matching policies (e.g. {sorted(SNAPFLOW_POLICIES)})."
        ),
    )
    snapflow_distill_epochs: int = Field(
        default=_DEFAULT_SNAPFLOW_DISTILL_EPOCHS,
        ge=1,
        le=10_000,
        description=(
            "How many additional epochs to spend distilling, appended after the "
            "max_epochs teacher run. Ignored when snapflow_enabled is false."
        ),
    )

    @property
    def snapflow_start_epoch(self) -> int | None:
        """Epoch at which distillation begins, or None when it is disabled.

        Zero-based, matching ``SnapFlowPhaseCallback(start_epoch=...)``: with
        ``max_epochs=8`` and ``snapflow_distill_epochs=3``, epochs 0-7 train
        with flow matching and epochs 8-10 distill (11 epochs total).
        ``snapflow_distill_epochs`` is additive on top of ``max_epochs``, not
        carved out of it, so raising the teacher budget never shortens
        distillation (and vice versa).

        Returns:
            The phase boundary, or None for an ordinary flow-matching run.
        """
        if not self.snapflow_enabled:
            return None
        return self.max_epochs or _DEFAULT_MAX_EPOCHS

    @property
    def total_epochs(self) -> int:
        """Total training epochs, including the SnapFlow distillation phase.

        This is what should be handed to the trainer's epoch budget: the
        teacher phase always runs the full ``max_epochs``, and distillation
        (when enabled) extends the run rather than eating into it.

        Returns:
            ``max_epochs`` when SnapFlow is disabled, otherwise
            ``max_epochs + snapflow_distill_epochs``.
        """
        max_epochs = self.max_epochs or _DEFAULT_MAX_EPOCHS
        if not self.snapflow_enabled:
            return max_epochs
        return max_epochs + self.snapflow_distill_epochs

    # Set by the worker for every target (not just remote ones): a snapshot is
    # taken up front so a job's model has stable provenance, and a remote/SSH
    # run additionally needs its remote job id to reattach after a restart.
    remote_job_id: RemoteJobReference | None = Field(
        default=None, description="Remote trainer job id, set when a remote run is in flight (for restart reattach)"
    )
    snapshot_id: UUID | None = Field(
        default=None, description="Dataset snapshot id retained while a remote run is in flight (for model provenance)"
    )

    @field_serializer("project_id")
    def serialize_project_id(self, project_id: UUID, _info: Any) -> str:
        return str(project_id)

    @field_serializer("dataset_id")
    def serialize_dataset_id(self, dataset_id: UUID, _info: Any) -> str:
        return str(dataset_id)

    @field_serializer("base_model_id")
    def serialize_base_model_id(self, base_model_id: UUID | None, _info: Any) -> str | None:
        return str(base_model_id) if base_model_id else None

    @field_serializer("snapshot_id")
    def serialize_snapshot_id(self, snapshot_id: UUID | None, _info: Any) -> str | None:
        return str(snapshot_id) if snapshot_id else None

    @model_validator(mode="before")
    @classmethod
    def restore_remote_job_reference(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("remote_job_id"), (str, UUID)):
            reference = remote_job_reference(value["remote_job_id"], value.get("remote_trainer_url"))
            return {**value, "remote_job_id": reference}
        return value


class LocalTrainJobPayload(TrainJobPayloadBase):
    """Trains in the Studio process on a local device."""

    training_target: Literal[TrainingTarget.LOCAL] = TrainingTarget.LOCAL

    @model_validator(mode="after")
    def reject_multi_device(self) -> "LocalTrainJobPayload":
        """Multi-device training needs a launcher Studio's own process does not provide."""
        if self.device is not None and self.device.is_multi_device:
            raise ValueError("Training on several GPUs is only available on a remote trainer")
        return self


class RemoteTrainJobPayload(TrainJobPayloadBase):
    """Offloads to a directly-configured remote trainer.

    `base_model_id` resume is rejected by `RemoteTrainingTargetHandler.prepare`
    (not here): the trainer protocol has no way to upload a base checkpoint,
    and that check raises a domain-specific `RemoteResumeUnsupportedError`
    rather than a generic schema validation error.
    """

    training_target: Literal[TrainingTarget.REMOTE] = TrainingTarget.REMOTE
    remote_trainer_id: UUID = Field(..., description="Configured remote trainer selected for a remote run")
    backend_options: RemoteTrainingOptions | None = None

    @model_validator(mode="before")
    @classmethod
    def restore_legacy_backend_options(cls, value: Any) -> Any:
        if not isinstance(value, dict) or "modal_gpu" not in value:
            return value
        result = dict(value)
        gpu = result.pop("modal_gpu")
        if gpu is not None:
            if result.get("backend_options") is not None:
                raise ValueError("Specify backend_options or modal_gpu, not both")
            result["backend_options"] = {"type": "modal", "gpu": gpu}
        return result

    remote_trainer_url: str | None = Field(
        default=None,
        description="Resolved remote trainer URL pinned when the job is submitted for restart recovery",
    )
    remote_trainer_name: str | None = Field(
        default=None,
        description="Resolved remote trainer name pinned when the job is submitted, for display in job logs",
    )
    authentication_issue: SkipJsonSchema[AwsAuthenticationIssue | None] = None
    cancel_requested: bool | None = None


TrainJobPayload = Annotated[
    LocalTrainJobPayload | RemoteTrainJobPayload,
    Field(discriminator="training_target"),
]

# Used to (de)serialize a persisted/request payload dict into the right
# variant, since `TrainJobPayload` is a type alias (not a class) and has no
# `model_validate`/`model_dump` of its own.
TrainJobPayloadAdapter: TypeAdapter[LocalTrainJobPayload | RemoteTrainJobPayload] = TypeAdapter(TrainJobPayload)


class TrainJobRequestPayloadBase(TrainJobPayloadBase):
    """Validate new training requests without revalidating historical capabilities."""

    model_config = ConfigDict(extra="forbid")
    max_epochs: int | None = Field(
        default=None,
        ge=1,
        le=10_000,
        description="Number of training epochs (preferred over max_steps when both are provided)",
    )

    @field_validator("image_key_reorder_map")
    @classmethod
    def strip_observation_prefix(cls, value: dict[str, int]) -> dict[str, int]:
        """Accept dataset feature keys where policy image keys are expected."""
        return {key.removeprefix("observation."): slot for key, slot in value.items()}

    @model_validator(mode="after")
    def resolve_training_limit(self) -> "TrainJobRequestPayloadBase":
        """Resolve defaults for new requests; keep saved limits untouched on reads."""
        if self.max_epochs is not None:
            self.max_steps = None
        else:
            self.max_epochs = _DEFAULT_MAX_EPOCHS
        return self

    @model_validator(mode="after")
    def validate_lora(self) -> "TrainJobRequestPayloadBase":
        """Reject unsupported LoRA and DoRA requests."""
        if self.lora_use_dora and not self.lora_enabled:
            raise ValueError("lora_use_dora requires lora_enabled; DoRA is a variant of LoRA, not a standalone mode.")
        if self.lora_enabled and self.policy.lower() not in PEFT_POLICIES:
            raise ValueError(
                f"LoRA/DoRA fine-tuning is not available for policy {self.policy!r}; "
                f"it requires one of {sorted(PEFT_POLICIES)}."
            )
        return self

    @model_validator(mode="after")
    def validate_snapflow(self) -> "TrainJobRequestPayloadBase":
        """Reject distillation requests for policies without a SnapFlow implementation."""
        if self.snapflow_enabled and self.policy.lower() not in SNAPFLOW_POLICIES:
            raise ValueError(
                f"SnapFlow distillation is not available for policy {self.policy!r}; "
                f"it requires a flow-matching policy ({sorted(SNAPFLOW_POLICIES)})."
            )
        return self


class LocalTrainJobRequest(LocalTrainJobPayload, TrainJobRequestPayloadBase):
    """Strict request for a new local training job."""


class RemoteTrainJobRequest(RemoteTrainJobPayload, TrainJobRequestPayloadBase):
    """Strict request for a new remote training job."""


TrainJobRequest = Annotated[LocalTrainJobRequest | RemoteTrainJobRequest, Field(discriminator="training_target")]
TrainJobRequestAdapter: TypeAdapter[LocalTrainJobRequest | RemoteTrainJobRequest] = TypeAdapter(TrainJobRequest)


class TrainJob(BaseJob):
    type: Literal[JobType.TRAINING] = JobType.TRAINING  # type: ignore[valid-type]
    payload: TrainJobPayload


class DatasetImportJob(BaseJob):
    type: Literal[JobType.DATASET_IMPORT] = JobType.DATASET_IMPORT  # type: ignore[valid-type]
    payload: DatasetImportJobPayload


class ModelExportJobPayload(BaseModel):
    """Create an export package without changing model identity."""

    model_config = ConfigDict(extra="forbid")

    model_id: UUID
    operation: VariantOperation = "export"
    backend: ExportBackend
    cancellation_requested: bool = Field(
        default=False, description="Persisted interruption request, checked atomically during model publication"
    )

    @property
    def target_variant(self) -> VariantId:
        return "int8" if self.operation == "int8_sym" else "original"

    @model_validator(mode="after")
    def validate_backend(self) -> "ModelExportJobPayload":
        if self.operation == "int8_sym" and self.backend != ExportBackend.OPENVINO:
            raise ValueError("INT8 compression requires the OpenVINO backend")
        return self


class ModelExportJob(BaseJob):
    type: Literal[JobType.MODEL_EXPORT] = JobType.MODEL_EXPORT  # type: ignore[valid-type]
    payload: ModelExportJobPayload


JobPayload = LocalTrainJobPayload | RemoteTrainJobPayload | DatasetImportJobPayload | ModelExportJobPayload

Job = Annotated[
    TrainJob | DatasetImportJob | ModelExportJob,
    Field(discriminator="type"),
]

JobList.model_rebuild()
