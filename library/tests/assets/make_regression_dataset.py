# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Write the fixed LeRobot v3 dataset that the regression suite trains on.

Four episodes of 20 frames at 10 FPS: a 4-D state, one 32x32 RGB camera stored as PNG images in
parquet (no video, so no codec enters the data path), and a 2-D action that is a smooth function
of the state, so a few optimizer steps lower the loss. Everything derives from one NumPy seed.

Usage, from ``library/``: ``uv run python tests/assets/make_regression_dataset.py [OUTPUT_DIR]``.
The committed copy lives in ``tests/assets/regression_dataset``; ``tests/regression`` checks that
this script still reproduces it.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ID = "physicalai/regression"
DEFAULT_OUTPUT = Path(__file__).with_name("regression_dataset")
EPISODES = 4
FRAMES = 20
FPS = 10
IMAGE_SIZE = 32
SEED = 20260512
TASK = "move the dot to the target"

FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (4,), "names": ["x", "y", "vx", "vy"]},
    "observation.images.top": {
        "dtype": "image",
        "shape": (IMAGE_SIZE, IMAGE_SIZE, 3),
        "names": ["height", "width", "channels"],
    },
    "action": {"dtype": "float32", "shape": (2,), "names": ["ax", "ay"]},
}


def _episode(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return states, actions and camera frames of one episode."""
    start = rng.uniform(-0.8, 0.8, size=2)
    target = rng.uniform(-0.8, 0.8, size=2)
    position = start.copy()
    velocity = np.zeros(2)
    states, actions, images = [], [], []
    grid = np.linspace(-1.0, 1.0, IMAGE_SIZE)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    for _ in range(FRAMES):
        action = np.clip(0.5 * (target - position) - 0.2 * velocity, -1.0, 1.0)
        states.append(np.concatenate([position, velocity]))
        actions.append(action)
        dot = np.exp(-((xx - position[0]) ** 2 + (yy - position[1]) ** 2) / 0.02)
        goal = np.exp(-((xx - target[0]) ** 2 + (yy - target[1]) ** 2) / 0.02)
        image = np.stack([dot, goal, 0.25 * np.ones_like(dot)], axis=-1)
        images.append(np.round(255 * np.clip(image, 0.0, 1.0)).astype(np.uint8))
        velocity = 0.8 * velocity + 0.2 * action
        position = np.clip(position + 0.1 * velocity, -1.0, 1.0)
    return np.asarray(states, np.float32), np.asarray(actions, np.float32), np.asarray(images)


def make(output_dir: Path) -> Path:
    """Write the dataset to *output_dir*, replacing what is there.

    Returns:
        The dataset root.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: PLC0415  # Keep --help free of heavy imports.

    if output_dir.exists():
        shutil.rmtree(output_dir)
    dataset = LeRobotDataset.create(
        REPO_ID,
        fps=FPS,
        features=FEATURES,
        root=output_dir,
        robot_type="toy_dot",
        use_videos=False,
    )
    rng = np.random.default_rng(SEED)
    for _ in range(EPISODES):
        states, actions, images = _episode(rng)
        for state, action, image in zip(states, actions, images, strict=True):
            dataset.add_frame({
                "observation.state": state,
                "observation.images.top": image,
                "action": action,
                "task": TASK,
            })
        dataset.save_episode()
    dataset.finalize()
    return output_dir


if __name__ == "__main__":
    print(make(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT))
