"""Smoke-test the default MuJoCo RGB-D dataset path without Qwen or PyTorch."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.mujoco_esa_datagen import BLOCKS, generate_dataset


def main() -> None:
    scene = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:6] = data.qpos[:6]
    data.ctrl[6:] = [0.055, -0.055]
    for _ in range(250):
        mujoco.mj_step(model, data)
    assert data.qpos[6] > 0.045 and data.qpos[7] < -0.045

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "dataset"
        generate_dataset(root, num_episodes=2, width=160, height=120, seed=11)
        episodes = sorted((root / "episodes").iterdir())
        assert len(episodes) == 2
        for episode in episodes:
            depth = np.load(episode / "depth.npy")
            objects = json.loads((episode / "objects.json").read_text(encoding="utf-8"))
            camera = json.loads((episode / "camera.json").read_text(encoding="utf-8"))
            assert depth.shape == (120, 160)
            assert len(objects) == len(BLOCKS)
            assert camera["simulator"] == "mujoco"
            assert all(obj["coordinate_frame"] == "robot_base" for obj in objects)
            assert all(obj["geometry_confidence"] > 0.0 for obj in objects)
        print("MUJOCO RGB-D PIPELINE SMOKE TEST OK")


if __name__ == "__main__":
    main()
