"""Render a lightweight MuJoCo manipulator observing colored blocks on a table.

Run from Project/:
    .venv-mujoco/Scripts/python sim/mujoco_colored_blocks_demo.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw


VIEWS = {
    "front": dict(lookat=(0.0, 0.0, 0.66), distance=2.25, azimuth=135, elevation=-21),
    "robot_side": dict(lookat=(-0.02, 0.0, 0.70), distance=1.95, azimuth=222, elevation=-18),
    "table_side": dict(lookat=(0.05, 0.02, 0.61), distance=1.85, azimuth=52, elevation=-16),
    "overhead": dict(lookat=(0.03, 0.02, 0.50), distance=2.05, azimuth=90, elevation=-62),
}


def render_views(scene_path: Path, output_dir: Path, width: int, height: int) -> list[Path]:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    # Hold the arm at the observation pose while blocks settle on the table.
    data.ctrl[:] = data.qpos[: model.nu]
    for _ in range(350):
        mujoco.mj_step(model, data)

    output_dir.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height=height, width=width)
    paths: list[Path] = []
    rendered: list[tuple[str, Image.Image]] = []
    try:
        for name, view in VIEWS.items():
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = view["lookat"]
            camera.distance = view["distance"]
            camera.azimuth = view["azimuth"]
            camera.elevation = view["elevation"]
            renderer.update_scene(data, camera=camera)
            image = Image.fromarray(renderer.render())
            path = output_dir / f"mujoco_colored_blocks_{name}.png"
            image.save(path)
            paths.append(path)
            rendered.append((name, image))
    finally:
        renderer.close()

    montage = Image.new("RGB", (width * 2, height * 2), (20, 24, 30))
    draw = ImageDraw.Draw(montage)
    for index, (name, image) in enumerate(rendered):
        x = (index % 2) * width
        y = (index // 2) * height
        montage.paste(image, (x, y))
        draw.rectangle((x + 12, y + 12, x + 150, y + 45), fill=(10, 12, 16))
        draw.text((x + 23, y + 20), name.replace("_", " "), fill=(245, 245, 245))
    montage_path = output_dir / "mujoco_colored_blocks_montage.png"
    montage.save(montage_path)
    paths.append(montage_path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/mujoco_colored_blocks"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    scene = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    for path in render_views(scene, args.output, args.width, args.height):
        print(path.resolve())


if __name__ == "__main__":
    main()
