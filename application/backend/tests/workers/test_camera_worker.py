import asyncio
import uuid
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from runtime_session.store import ACTION, STATE, FeatureSpec, Store
from schemas.runtime_session import StartEpisodeCommand
from workers.camera_worker import CameraWorker, camera_image_spec
from workers.dataset_worker import Recorder
from workers.model_worker import Inference, InferRequest


def _make_config(width=640, height=480, fps=30):
    from schemas.project_camera import CameraAdapter

    return CameraAdapter.validate_python(
        {
            "driver": "usb_camera",
            "name": "test_cam",
            "fingerprint": {"path": "/dev/video0"},
            "hardware_name": None,
            "payload": {"width": width, "height": height, "fps": fps},
        }
    )


def _make_frame(height: int = 480, width: int = 640, value: int = 0, timestamp: float = 1.0):
    mock_frame = MagicMock()
    mock_frame.data = np.full((height, width, 3), value, dtype=np.uint8)
    mock_frame.timestamp = timestamp
    return mock_frame


@pytest.fixture
def store():
    store = Store.create(FeatureSpec((), {"cam": camera_image_spec(_make_config())}), uuid.uuid4().hex)
    yield store
    store.unlink()


def _enter_and_leave(worker: CameraWorker, check=lambda camera: None) -> None:
    async def run() -> None:
        async with worker.lifecycle() as camera:
            check(camera)

    asyncio.run(run())


class TestCameraWorker:
    def test_lifecycle_builds_and_connects_the_camera(self, store):
        config = _make_config()
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            mock_cam = mock_build.return_value
            mock_cam.is_connected = True
            worker = CameraWorker(config, store, "cam")
            mock_build.assert_not_called()

            def check(camera) -> None:
                assert camera is mock_cam
                mock_cam.connect.assert_called_once()
                mock_cam.disconnect.assert_not_called()

            _enter_and_leave(worker, check)
            mock_build.assert_called_once_with(config=config, validate_on_connect=False, overwrite_settings=True)
            mock_cam.disconnect.assert_called_once()

    def test_a_locked_camera_keeps_its_settings(self, store):
        config = _make_config()
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            _enter_and_leave(CameraWorker(config, store, "cam", is_locked=True))
            mock_build.assert_called_once_with(config=config, validate_on_connect=False, overwrite_settings=False)

    def test_lifecycle_skips_disconnect_if_not_connected(self, store):
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            mock_build.return_value.is_connected = False
            _enter_and_leave(CameraWorker(_make_config(), store, "cam"))
            mock_build.return_value.disconnect.assert_not_called()

    def test_run_loop_writes_frames_into_the_store_until_stopped(self, store):
        worker = CameraWorker(_make_config(), store, "cam")
        frames = [_make_frame(value=1, timestamp=1.0), _make_frame(240, 320, value=2, timestamp=2.0)]

        def read_latest():
            if len(frames) == 1:
                worker.request_stop()
            return frames.pop(0)

        camera = MagicMock()
        camera.read_latest.side_effect = read_latest
        asyncio.run(worker.run_loop(camera))

        sample = store.read_observation("cam")
        assert sample.timestamp == 2.0
        # A frame at another resolution is resized to the slot.
        assert sample.value.shape == (480, 640, 3)
        assert np.all(sample.value == 2)


def _fast_worker(store, **kwargs) -> CameraWorker:
    """A worker that gives up on a silent camera, and retries, within milliseconds."""
    worker = CameraWorker(_make_config(), store, "cam", **kwargs)
    worker.stale_after_s = 0.05
    worker.reconnect_interval_s = 0.01
    return worker


def _frozen_camera() -> MagicMock:
    """A camera whose publisher has exited: ``read_latest`` keeps returning its last frame."""
    camera = MagicMock()
    camera.read_latest.return_value = _make_frame(value=1, timestamp=1.0)
    camera.is_connected = True
    return camera


def _camera_that_stops(worker: CameraWorker, frame) -> MagicMock:
    """A camera that delivers ``frame`` once, then stops the worker."""
    camera = MagicMock()
    camera.is_connected = True

    def read_latest():
        worker.request_stop()
        return frame

    camera.read_latest.side_effect = read_latest
    return camera


class TestCameraReconnect:
    def test_a_camera_that_stops_sending_frames_is_reopened(self, store):
        worker = _fast_worker(store)
        old = _frozen_camera()
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            new = _camera_that_stops(worker, _make_frame(value=7, timestamp=5.0))
            mock_build.return_value = new
            asyncio.run(worker.run_loop(old))

        old.disconnect.assert_called_once()
        new.connect.assert_called_once()
        sample = store.read_observation("cam")
        assert sample.timestamp == 5.0
        assert np.all(sample.value == 7)

    def test_recording_and_inference_cannot_consume_a_reconnecting_camera(self, store):
        worker = _fast_worker(store)
        for key in (STATE, ACTION):
            store.write(key, [], timestamp=1.0)
        mutation, model = MagicMock(), MagicMock()
        model.predict_action_chunk.return_value = np.zeros((1, 1))
        recorder = Recorder(mutation, store, publish=MagicMock())
        recorder.start(StartEpisodeCommand(request_id="start", task="pick"))
        inference = Inference(model, store, {"images.cam": "cam"})

        def reopen(**_kwargs):
            assert store.read_observation("cam") is None
            recorder.record_frame()
            mutation.add_frame.assert_not_called()
            assert not recorder.status().is_recording
            mutation.discard_buffer.assert_called_once()
            assert "Episode discarded" in recorder.publish.call_args.args[0].error
            with pytest.raises(RuntimeError, match="has no frame yet"):
                inference.infer(InferRequest(state=[]))
            model.predict_action_chunk.assert_not_called()
            return _camera_that_stops(worker, _make_frame(value=7, timestamp=5.0))

        with patch("workers.camera_worker.build_shared_camera", side_effect=reopen):
            asyncio.run(worker.run_loop(_frozen_camera()))

        recorder.record_frame()
        mutation.add_frame.assert_not_called()  # Recovery must not resume the discarded episode.
        recorder.start(StartEpisodeCommand(request_id="restart", task="pick"))
        recorder.record_frame()
        inference.infer(InferRequest(state=[]))
        mutation.add_frame.assert_called_once()
        model.predict_action_chunk.assert_called_once()
        assert np.all(mutation.add_frame.call_args.args[0]["cam"] == 7)
        assert np.all(model.predict_action_chunk.call_args.args[0]["images.cam"] == 7)

    def test_a_read_failure_invalidates_the_last_frame(self, store):
        worker = _fast_worker(store)
        store.write_observation("cam", _make_frame().data, timestamp=1.0)
        camera = MagicMock()
        camera.read_latest.side_effect = RuntimeError("camera unplugged")
        with pytest.raises(RuntimeError, match="camera unplugged"):
            asyncio.run(worker.run_loop(camera))
        assert store.read_observation("cam") is None

    def test_reopening_keeps_trying_until_the_camera_is_back(self, store):
        from physicalai.capture.errors import CaptureError

        worker = _fast_worker(store)
        absent = MagicMock()
        absent.connect.side_effect = CaptureError("No camera found")
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            back = _camera_that_stops(worker, _make_frame(value=9, timestamp=6.0))
            mock_build.side_effect = [absent, absent, back]
            asyncio.run(worker.run_loop(_frozen_camera()))

        assert mock_build.call_count == 3
        assert store.read_observation("cam").timestamp == 6.0

    def test_a_stop_while_reopening_ends_the_loop(self, store):
        from physicalai.capture.errors import CaptureError

        worker = _fast_worker(store)

        def build(**_kwargs):
            worker.request_stop()
            absent = MagicMock()
            absent.connect.side_effect = CaptureError("No camera found")
            return absent

        with patch("workers.camera_worker.build_shared_camera", side_effect=build):
            asyncio.run(worker.run_loop(_frozen_camera()))

        assert worker.should_stop()

    def test_reconnecting_is_reported_and_then_running_again(self, store):
        worker = _fast_worker(store, component="environment/cam")
        worker._bus = MagicMock()
        with (
            patch("workers.camera_worker.build_shared_camera") as mock_build,
            patch("workers.camera_worker.publish_status") as mock_status,
        ):
            mock_build.return_value = _camera_that_stops(worker, _make_frame(timestamp=5.0))
            asyncio.run(worker.run_loop(_frozen_camera()))

        states = [call.args[2] for call in mock_status.call_args_list]
        assert states == ["starting", "running"]
        assert "reconnecting" in mock_status.call_args_list[0].args[3]

    def test_lifecycle_releases_the_reopened_camera(self, store):
        worker = _fast_worker(store)
        old = _frozen_camera()
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            new = _camera_that_stops(worker, _make_frame(timestamp=5.0))
            mock_build.side_effect = [old, new]

            async def run() -> None:
                async with worker.lifecycle() as camera:
                    await worker.run_loop(camera)

            asyncio.run(run())

        old.disconnect.assert_called_once()
        new.disconnect.assert_called_once()


def _realsense_config(output_type: str = "both", width: int = 1280, height: int = 720):
    from schemas.project_camera import CameraAdapter

    return CameraAdapter.validate_python(
        {
            "driver": "realsense",
            "name": "top",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": {"width": width, "height": height, "fps": 30, "output_type": output_type},
        }
    )


def _depth_frame(height: int = 720, width: int = 1280, value: int = 1000) -> MagicMock:
    frame = MagicMock()
    frame.data = np.full((height, width), value, dtype=np.uint16)
    return frame


@pytest.fixture
def depth_store():
    from workers.camera_worker import camera_image_specs

    store = Store.create(FeatureSpec((), camera_image_specs("top", _realsense_config())), uuid.uuid4().hex)
    yield store
    store.unlink()


class TestDepthCamera:
    @pytest.mark.parametrize(
        ("output_type", "keys"), [("color", ["top"]), ("depth", ["top_depth"]), ("both", ["top", "top_depth"])]
    )
    def test_the_recorded_streams_decide_the_store_slots(self, output_type, keys):
        from workers.camera_worker import camera_image_specs

        specs = camera_image_specs("top", _realsense_config(output_type))

        assert sorted(specs) == keys
        if "top_depth" in specs:
            # Aligned to the 1280x720 color image, recorded at most 640 px wide.
            assert specs["top_depth"].shape == (360, 640, 1)
            assert specs["top_depth"].is_depth

    def test_color_and_depth_from_one_capture_are_written_with_one_timestamp(self, depth_store):
        worker = CameraWorker(_realsense_config(), depth_store, "top")
        depth = _depth_frame()
        depth.data[0, 0] = 0  # no reading
        depth.data[0, 1] = 4321
        camera = MagicMock()

        def read_latest_rgbd():
            worker.request_stop()
            return _make_frame(720, 1280, value=5, timestamp=3.0), depth

        camera.read_latest_rgbd.side_effect = read_latest_rgbd
        asyncio.run(worker.run_loop(camera))

        color, stored = depth_store.read_observation("top"), depth_store.read_observation("top_depth")
        assert color.timestamp == stored.timestamp == 3.0
        assert stored.value.dtype == np.uint16
        assert stored.value.shape == (360, 640, 1)
        # Downsampled without blending distances: every value is one the camera measured.
        assert set(np.unique(stored.value)) <= {0, 1000, 4321}
        assert stored.value[0, 0, 0] == 0

    def test_aligned_depth_at_slot_size_passes_through_without_resize(self, depth_store):
        worker = CameraWorker(_realsense_config(), depth_store, "top")
        depth = _depth_frame(height=360, width=640, value=2500)
        depth.data[0, 0] = 0
        camera = MagicMock()

        def read_latest_rgbd():
            worker.request_stop()
            return _make_frame(720, 1280, value=5, timestamp=4.0), depth

        camera.read_latest_rgbd.side_effect = read_latest_rgbd
        asyncio.run(worker.run_loop(camera))

        stored = depth_store.read_observation("top_depth")
        assert stored.timestamp == 4.0
        assert stored.value.shape == (360, 640, 1)
        assert stored.value[0, 0, 0] == 0
        assert stored.value[1, 1, 0] == 2500

    def test_depth_fit_matches_nearest_neighbor_for_integer_and_non_integer_scales(self, depth_store):
        import cv2

        worker = CameraWorker(_realsense_config(), depth_store, "top")
        rng = np.random.default_rng(0)
        hd = rng.integers(0, 5000, size=(720, 1280), dtype=np.uint16)
        assert np.array_equal(worker._fit(hd, (640, 360)), cv2.resize(hd, (640, 360), interpolation=cv2.INTER_NEAREST))
        # Non-integer ratio falls back to cv2.INTER_NEAREST without interpolating values.
        odd = rng.integers(0, 5000, size=(480, 848), dtype=np.uint16)
        assert np.array_equal(
            worker._fit(odd, (640, 360)), cv2.resize(odd, (640, 360), interpolation=cv2.INTER_NEAREST)
        )

    def test_a_camera_that_stops_sending_depth_fails(self, depth_store):
        from workers.camera_worker import DepthUnavailableError

        worker = CameraWorker(_realsense_config(), depth_store, "top")
        camera = MagicMock()
        camera.read_latest_rgbd.return_value = (_make_frame(720, 1280), None)

        with pytest.raises(DepthUnavailableError, match="stopped sending depth"):
            asyncio.run(worker.run_loop(camera))
        assert depth_store.read_observation("top") is None
        assert depth_store.read_observation("top_depth") is None


class TestOpenDepthCamera:
    def test_opening_waits_on_one_subscription_for_the_first_depth_frame(self, depth_store):
        worker = CameraWorker(_realsense_config(), depth_store, "top")
        worker.depth_poll_s = 0.0
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            camera = mock_build.return_value
            # The publisher is reconfigured to depth while the worker stays subscribed.
            camera.read_latest_rgbd.side_effect = [
                (_make_frame(), None),
                (_make_frame(), None),
                (_make_frame(), _depth_frame()),
            ]

            assert worker._open() is camera

        mock_build.assert_called_once()
        camera.connect.assert_called_once()
        camera.disconnect.assert_not_called()

    def test_opening_gives_up_without_depth(self, depth_store):
        from workers.camera_worker import DepthUnavailableError

        worker = CameraWorker(_realsense_config(), depth_store, "top", is_locked=True)
        worker.depth_wait_s, worker.depth_poll_s = 0.05, 0.0
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            mock_build.return_value.read_latest_rgbd.return_value = (_make_frame(), None)
            with pytest.raises(DepthUnavailableError, match="streaming without depth"):
                worker._open()

        mock_build.assert_called_once()
        mock_build.return_value.disconnect.assert_called_once()

    def test_a_stop_ends_the_wait(self, depth_store):
        worker = CameraWorker(_realsense_config(), depth_store, "top")
        worker.depth_poll_s = 0.0
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            camera = mock_build.return_value

            def no_depth_yet():
                worker.request_stop()
                return _make_frame(), None

            camera.read_latest_rgbd.side_effect = no_depth_yet
            assert worker._open() is camera

        camera.read_latest_rgbd.assert_called_once()

    def test_a_color_only_camera_does_not_wait_for_depth(self, store):
        worker = CameraWorker(_make_config(), store, "cam")
        with patch("workers.camera_worker.build_shared_camera") as mock_build:
            worker._open()

        mock_build.return_value.read_latest_rgbd.assert_not_called()
