import errno
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient
from serial.serialutil import SerialException

from api.dependencies import get_robot_manager_service
from main import app
from schemas import SerialPortInfo


class _StubRobotManager:
    def __init__(self, robots: list[SerialPortInfo]):
        self.robots = robots
        self.find_robots = AsyncMock()


class TestHardwareApi:
    @pytest.mark.parametrize("robot_type", ["SO101_Follower", "SO101_Leader"])
    @pytest.mark.parametrize(
        "error",
        [SerialException(errno.EACCES, "Permission denied"), PermissionError(errno.EACCES, "Permission denied")],
    )
    def test_identify_so101_reports_serial_permissions(self, robot_type: str, error: Exception):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyACM1", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager
        try:
            with patch("physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually", side_effect=error):
                response = TestClient(app, raise_server_exceptions=False).post(
                    f"/api/robots/catalog/{robot_type}/identify",
                    json={"connection_string": "/dev/ttyACM1", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()
        assert response.status_code == 403
        assert response.json()["error_code"] == "serial_permission_denied"

    def test_identify_missing_serial_device_is_not_a_permission_error(self):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyACM1", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager
        try:
            with patch(
                "physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually",
                side_effect=SerialException(errno.ENOENT, "No such device"),
            ):
                response = TestClient(app, raise_server_exceptions=False).post(
                    "/api/robots/catalog/SO101_Follower/identify",
                    json={"connection_string": "/dev/ttyACM1", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()
        assert response.status_code == 400
        assert response.json()["error_code"] == "serial_connection_error"

    def test_serial_devices_returns_devices_without_serial_numbers(self):
        robot_manager = _StubRobotManager(
            [
                SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number="ABC123"),
                SerialPortInfo(connection_string="/dev/ttyUSB1", serial_number=None),
            ]
        )
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager

        try:
            client = TestClient(app)
            response = client.get("/api/robots/catalog/SO101_Follower/discover")
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200, response.text
        assert response.json() == [
            {"connection_string": "/dev/ttyUSB0", "serial_number": "ABC123"},
            {"connection_string": "/dev/ttyUSB1", "serial_number": None},
        ]
        robot_manager.find_robots.assert_awaited_once()

    def test_identify_so101_uses_robot_manager_dependency(self):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager

        try:
            client = TestClient(app)
            with patch(
                "physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually", new_callable=Mock
            ) as identify:
                response = client.post(
                    "/api/robots/catalog/SO101_Follower/identify",
                    json={"connection_string": "/dev/ttyUSB0", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200, response.text
        identify.assert_called_once()
        (connection_string,) = identify.call_args.args
        assert connection_string == "/dev/ttyUSB0"

    def test_identify_so101_maps_plugin_overload_error(self):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager

        try:
            client = TestClient(app, raise_server_exceptions=False)
            with patch(
                "physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually",
                side_effect=RuntimeError(
                    "Robot identify failed: gripper stopped responding during motion. "
                    "The servo may have tripped overload protection. Power-cycle the robot and try again."
                ),
            ):
                response = client.post(
                    "/api/robots/catalog/SO101_Follower/identify",
                    json={"connection_string": "/dev/ttyUSB0", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 400, response.text
        assert response.json()["error_code"] == "robot_identify_error"

    @pytest.mark.parametrize("robot_type", ["SO101_Follower", "SO101_Leader"])
    @pytest.mark.parametrize(
        "message",
        [
            "Servo 'wrist_roll' (ID 5) did not respond",
            "Servo 'wrist_roll' (ID 5) did not respond on /dev/ttyUSB0. Comm result: -6",
            "Servo 'gripper' (ID 6) data not available in sync read",
        ],
    )
    def test_identify_so101_explains_factory_reset_motor_setup(self, robot_type: str, message: str):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager
        try:
            with patch(
                "physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually",
                side_effect=ConnectionError(message),
            ):
                response = TestClient(app, raise_server_exceptions=False).post(
                    f"/api/robots/catalog/{robot_type}/identify",
                    json={"connection_string": "/dev/ttyUSB0", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 400
        assert response.json()["error_code"] == "robot_identify_error"
        assert "factory reset" in response.json()["message"]
        assert "Setup Motors" in response.json()["message"]
        assert "Power-cycle" not in response.json()["message"]

    @pytest.mark.parametrize("robot_type", ["SO101_Follower", "SO101_Leader"])
    @pytest.mark.parametrize(
        "message",
        [
            "Failed to open serial port /dev/ttyUSB0",
            "Failed to set baudrate 1000000 on /dev/ttyUSB0",
            "Sync read failed with comm result -6",
            "Failed to add servo 6 to sync read group",
            "Serial port is already in use",
            "Robot is not connected. Call connect() first.",
            "Unrecognized connection failure",
            "Failed to open port: Servo 'wrist_roll' (ID 5) did not respond",
        ],
    )
    def test_identify_so101_preserves_port_and_transport_errors(self, robot_type: str, message: str):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager
        try:
            with patch(
                "physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually",
                side_effect=ConnectionError(message),
            ):
                response = TestClient(app, raise_server_exceptions=False).post(
                    f"/api/robots/catalog/{robot_type}/identify",
                    json={"connection_string": "/dev/ttyUSB0", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 400
        assert response.json()["error_code"] == "serial_connection_error"
        assert response.json()["message"] == "Could not connect to the robot on the requested serial port."
        assert "factory reset" not in response.json()["message"]
        assert "gripper" not in response.json()["message"]

    @pytest.mark.parametrize("message", ["Could not open port", "Servo 'wrist_roll' (ID 5) did not respond"])
    def test_identify_so101_keeps_wrapped_permission_mapping(self, message: str):
        error = ConnectionError(message)
        error.__cause__ = SerialException(errno.EACCES, "Permission denied")
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager
        try:
            with patch("physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually", side_effect=error):
                response = TestClient(app, raise_server_exceptions=False).post(
                    "/api/robots/catalog/SO101_Follower/identify",
                    json={"connection_string": "/dev/ttyUSB0", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 403
        assert response.json()["error_code"] == "serial_permission_denied"
        assert "factory reset" not in response.json()["message"]

    def test_identify_so101_preserves_unrelated_runtime_errors(self):
        robot_manager = _StubRobotManager([SerialPortInfo(connection_string="/dev/ttyUSB0", serial_number=None)])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager

        try:
            client = TestClient(app, raise_server_exceptions=False)
            with patch(
                "physicalai_so101_plugin.studio_catalog.identify_so101_robot_visually",
                side_effect=RuntimeError("unexpected driver failure"),
            ):
                response = client.post(
                    "/api/robots/catalog/SO101_Follower/identify",
                    json={"connection_string": "/dev/ttyUSB0", "serial_number": ""},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 500, response.text

    def test_identify_trossen_calls_trossen_identifier(self):
        robot_manager = _StubRobotManager([])
        app.dependency_overrides[get_robot_manager_service] = lambda: robot_manager

        try:
            client = TestClient(app)
            with patch(
                "physicalai_trossen_plugin.studio_catalog.identify_trossen_robot_visually", new_callable=AsyncMock
            ) as identify:
                response = client.post(
                    "/api/robots/catalog/Trossen_WidowXAI_Follower/identify",
                    json={"connection_string": "192.168.1.100"},
                )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200, response.text
        identify.assert_awaited_once()
        (robot_arg,) = identify.await_args.args
        assert robot_arg.connection_string == "192.168.1.100"
