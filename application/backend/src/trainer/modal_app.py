# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deploy with `modal deploy application/modal/train.py` from the repository root."""

import os
from pathlib import Path
from uuid import UUID

import modal

# Deploy-time settings. They are baked into the image environment below so this module
# evaluates identically inside the container; otherwise e.g. the optional secret is
# present at deploy time but absent remotely, and Modal rejects the dependency mismatch.
_deploy_env = {
    "PHYSICALAI_MODAL_APP": os.environ.get("PHYSICALAI_MODAL_APP", "physicalai-trainer"),
    "PHYSICALAI_MODAL_VOLUME": os.environ.get("PHYSICALAI_MODAL_VOLUME", "physicalai-training"),
    "PHYSICALAI_MODAL_SECRET": os.environ.get("PHYSICALAI_MODAL_SECRET", ""),
}

app = modal.App(_deploy_env["PHYSICALAI_MODAL_APP"])
volume = modal.Volume.from_name(_deploy_env["PHYSICALAI_MODAL_VOLUME"], create_if_missing=True)
image = modal.Image.from_registry(
    os.environ.get("PHYSICALAI_MODAL_IMAGE", "ghcr.io/open-edge-platform/physicalai-trainer-cuda:main"),
    # The trainer image strips pip; Modal needs it to install its container runtime.
    setup_dockerfile_commands=["RUN python -m ensurepip --default-pip"],
).env(_deploy_env)
secret_name = _deploy_env["PHYSICALAI_MODAL_SECRET"]


@app.function(
    image=image,
    gpu=os.environ.get("PHYSICALAI_MODAL_GPU", "A10G"),
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    retries=0,
    volumes={"/training-jobs": volume},
    secrets=[modal.Secret.from_name(secret_name)] if secret_name else [],
)
def train(job_id: str) -> int:
    """Run the existing batch worker; expose only UUID-named job directories."""
    import shutil

    from trainer.batch import BatchSettings, LocalDirJobStorage, run
    from trainer.batch.status import BatchJobStatus
    from trainer.batch.storage import STOP_AND_KEEP_KEY
    from trainer.settings import get_settings

    job_id = str(UUID(job_id))
    volume.reload()
    root = Path("/training-jobs") / "jobs" / job_id
    settings = BatchSettings(PHYSICALAI_BATCH_BUCKET="modal", PHYSICALAI_BATCH_JOB_PREFIX=f"jobs/{job_id}")

    class VolumeJobStorage(LocalDirJobStorage):
        def keep_checkpoints_requested(self) -> bool:
            # Read the committed Volume directly, without reloading the mounted dataset.
            try:
                next(iter(volume.read_file(f"jobs/{job_id}/{STOP_AND_KEEP_KEY}")), None)
            except (FileNotFoundError, modal.exception.NotFoundError):
                return False
            return True

        def put_status(self, status: BatchJobStatus) -> None:
            super().put_status(status)
            # Commit metrics and artifacts before publishing their corresponding status.
            volume.commit()

    try:
        return run(VolumeJobStorage(root, settings), settings)
    finally:
        volume.commit()
        local = get_settings()
        for path in (local.models_dir / job_id, local.storage_dir / "cache" / job_id):
            shutil.rmtree(path, ignore_errors=True)
        (local.archives_dir / f"{job_id}.zip").unlink(missing_ok=True)
