"""Camera recipes preserve explicitly requested RealSense depth streaming."""

from unittest.mock import patch

import pytest

from schemas.project_camera import CameraAdapter
from utils.camera_factory import build_camera_config, build_shared_camera


@pytest.mark.parametrize("output_type,enable_depth", [(None, False), ("color", False), ("depth", True), ("both", True)])
def test_realsense_depth_streaming_follows_requested_output(output_type: str | None, enable_depth: bool) -> None:
    payload: dict[str, int | str] = {"width": 640, "height": 480, "fps": 30}
    if output_type is not None:
        payload["output_type"] = output_type
    camera = CameraAdapter.validate_python(
        {
            "driver": "realsense",
            "name": "wrist",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": payload,
        }
    )

    recipe = build_camera_config(camera)
    assert recipe.class_path == "physicalai.capture.RealSenseCamera"
    assert recipe.init_args == {
        "serial_number": "test-serial",
        "width": 640,
        "height": 480,
        "fps": 30,
        "enable_depth": enable_depth,
        **(
            {
                "depth_width": 640,
                "depth_height": 480,
                "aligned_depth_width": 640,
                "aligned_depth_height": 480,
            }
            if enable_depth
            else {}
        ),
    }

    with patch("utils.camera_factory.SharedCamera") as shared:
        build_shared_camera(camera)
    assert shared.call_args.kwargs["camera"] == recipe


def test_uvc_recipe_does_not_receive_a_depth_option() -> None:
    camera = CameraAdapter.validate_python(
        {
            "driver": "usb_camera",
            "name": "front",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": {"width": 640, "height": 480, "fps": 30},
        }
    )
    assert "enable_depth" not in build_camera_config(camera).init_args


@pytest.mark.parametrize(
    ("color", "fps", "depth"),
    [
        # 4:3 has one depth mode.
        ((640, 480), 30, (640, 480)),
        ((640, 480), 60, (640, 480)),
        # 16:9: the smallest mode as wide as the recorded depth (the color width, at most 640 px).
        ((1280, 720), 30, (640, 360)),
        ((1920, 1080), 30, (640, 360)),
        ((960, 540), 30, (640, 360)),
        ((1280, 720), 60, (640, 360)),
        ((640, 360), 30, (640, 360)),
        ((424, 240), 90, (424, 240)),
        ((480, 270), 30, (480, 270)),
        # No depth mode with this aspect ratio: the largest mode at that frame rate.
        ((1280, 800), 30, (1280, 720)),
        ((1280, 800), 90, (848, 480)),
    ],
)
def test_realsense_depth_uses_a_mode_the_depth_sensor_has(
    color: tuple[int, int], fps: int, depth: tuple[int, int]
) -> None:
    camera = CameraAdapter.validate_python(
        {
            "driver": "realsense",
            "name": "top",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": {"width": color[0], "height": color[1], "fps": fps, "output_type": "both"},
        }
    )

    init_args = build_camera_config(camera).init_args

    assert (init_args["depth_width"], init_args["depth_height"]) == depth


def test_realsense_depth_falls_back_to_the_largest_mode_at_an_unsupported_frame_rate() -> None:
    from schemas.project_camera import realsense_depth_resolution

    assert realsense_depth_resolution(1280, 720, 25) == (1280, 720)


@pytest.mark.parametrize(
    ("color", "depth"),
    [((640, 480), (640, 480)), ((1280, 720), (640, 360)), ((1920, 1080), (640, 360)), ((424, 240), (424, 240))],
)
def test_depth_is_recorded_at_most_640_px_wide(color: tuple[int, int], depth: tuple[int, int]) -> None:
    from runtime_session.store import ImageSpec
    from workers.camera_worker import depth_image_spec

    spec = depth_image_spec(ImageSpec(height=color[1], width=color[0]))

    assert (spec.width, spec.height) == depth
    assert spec.is_depth

    camera = CameraAdapter.validate_python(
        {
            "driver": "realsense",
            "name": "top",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": {"width": color[0], "height": color[1], "fps": 30, "output_type": "both"},
        }
    )
    init_args = build_camera_config(camera).init_args
    assert (init_args["aligned_depth_width"], init_args["aligned_depth_height"]) == depth
