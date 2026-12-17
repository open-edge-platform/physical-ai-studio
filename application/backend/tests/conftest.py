# ruff: noqa: E402

import os
import shutil
import tempfile
from contextlib import nullcontext

os.environ.setdefault("AWS_ENABLED", "true")

# Isolate the test session from the developer's real Studio storage/database.
#
# `db/engine.py` builds its SQLAlchemy engines from `settings.get_settings()` at
# *module import time*, and the first test module imported anywhere in the
# session (directly or transitively via `main.app`) freezes that choice for
# the rest of the process. Setting STORAGE_DIR here - before any other import
# in this file, and before pytest imports any test module - guarantees every
# test in the session (including real-DB integration tests) reads and writes
# under an isolated temp directory instead of the user's `~/.local/share`
# (or platform equivalent) Studio installation. `setdefault` still lets CI or
# a developer point STORAGE_DIR at a specific location explicitly.
_TEST_STORAGE_DIR = os.environ.get("STORAGE_DIR")
_STORAGE_DIR_CREATED = _TEST_STORAGE_DIR is None
if _STORAGE_DIR_CREATED:
    _TEST_STORAGE_DIR = tempfile.mkdtemp(prefix="physicalai-backend-tests-")
    os.environ["STORAGE_DIR"] = _TEST_STORAGE_DIR

from unittest.mock import MagicMock

import numpy as np
import pytest
from physicalai.runtime.callbacks.gpu_stats import GpuStatsSample

from robots.catalog.registry import RobotCatalogRegistry
from robots.robot_client_factory import RobotClientFactory
from schemas.dataset import Dataset
from schemas.environment import EnvironmentWithRelations
from schemas.model import Model


@pytest.fixture(autouse=True)
def no_rerun_viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep runtime tests from opening a native viewer on the developer's desktop."""
    monkeypatch.setattr("rerun.spawn", lambda **_kwargs: None)
    monkeypatch.setattr("runtime_session.rerun._background_server", lambda _port, **_kwargs: nullcontext())
    monkeypatch.setattr("rerun.RecordingStream.connect_grpc", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("physicalai.runtime.callbacks.system_monitor.collect_gpu_stats", GpuStatsSample)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Remove test storage when this conftest created it."""
    if _STORAGE_DIR_CREATED:
        assert _TEST_STORAGE_DIR is not None
        shutil.rmtree(_TEST_STORAGE_DIR, ignore_errors=True)


@pytest.fixture
def mock_robot_client_factory():
    factory = MagicMock(spec=RobotClientFactory)
    factory.catalog_registry = MagicMock(spec=RobotCatalogRegistry)
    factory.catalog_registry.get_definition.return_value = None
    return factory


@pytest.fixture
def test_environment():
    return EnvironmentWithRelations.model_validate(
        {
            "id": "7656679b-25fe-4af5-a19d-73e7df16f384",
            "name": "Home Setup",
            "robots": [
                {
                    "robot": {
                        "id": "c3f3f886-8813-4b3b-ba48-165cdaa39995",
                        "name": "Khaos",
                        "type": "SO101_Follower",
                        "payload": {
                            "connection_string": "",
                            "serial_number": "5AA9017083",
                        },
                    },
                    "tele_operator": {"type": "none"},
                }
            ],
            "cameras": [
                {
                    "id": "3ed60255-04ae-407b-8e2c-c3281847a4e0",
                    "driver": "usb_camera",
                    "name": "grabber",
                    "fingerprint": {"path": "/dev/video0:0"},
                    "hardware_name": None,
                    "payload": {"width": 640, "height": 480, "fps": 30},
                },
                {
                    "id": "4629e172-2aa7-4fde-86b1-e19eb1d210ff",
                    "driver": "usb_camera",
                    "name": "front",
                    "fingerprint": {"path": "/dev/video6:6"},
                    "hardware_name": None,
                    "payload": {"width": 640, "height": 480, "fps": 30},
                },
            ],
        }
    )


@pytest.fixture
def test_actions():
    return {
        "shoulder_pan.pos": -11.076923076923077,
        "shoulder_lift.pos": 56.043956043956044,
        "elbow_flex.pos": -10.197802197802197,
        "wrist_flex.pos": 69.45054945054945,
        "wrist_roll.pos": -24.791208791208792,
        "gripper.pos": 12.364425162689804,
    }


@pytest.fixture
def test_observation():
    return {
        "shoulder_pan.pos": -11.076923076923077,
        "shoulder_lift.pos": 56.043956043956044,
        "elbow_flex.pos": -10.197802197802197,
        "wrist_flex.pos": 69.45054945054945,
        "wrist_roll.pos": -24.791208791208792,
        "gripper.pos": 12.364425162689804,
        "3ed60255-04ae-407b-8e2c-c3281847a4e0": np.zeros([480, 640, 3], dtype=np.uint8),
        "4629e172-2aa7-4fde-86b1-e19eb1d210ff": np.zeros([480, 640, 3], dtype=np.uint8),
    }


@pytest.fixture
def test_model():
    return Model.model_validate(
        {
            "name": "foo",
            "policy": "act",
            "path": "/dev/null",
            "project_id": "35b48dc9-31df-40be-b295-08ae1d5378b1",
            "dataset_id": "93cffdc2-db6d-47bf-ac0c-4e5a727cbf0d",
            "properties": {},
            "snapshot_id": "f5e2cb67-3df2-4f16-bdfd-8b0782dd9e02",
        }
    )


@pytest.fixture
def test_dataset():
    return Dataset.model_validate(
        {
            "name": "Collect blocks",
            "default_task": "Collect blocks",
            "project_id": "35b48dc9-31df-40be-b295-08ae1d5378b1",
            "environment_id": "7656679b-25fe-4af5-a19d-73e7df16f384",
        }
    )


# Loaded after this module, so after STORAGE_DIR is set above.
pytest_plugins = ["tests.runtime_session.fixtures"]
