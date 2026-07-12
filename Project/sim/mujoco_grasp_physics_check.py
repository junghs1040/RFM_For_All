"""End-to-end physics check: reach, contact, friction grasp, and lift one block."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.mujoco_colored_blocks_demo import VIEWS
from sim.mujoco_reachability import check_side_grasp_reachability, solve_tcp_ik


def _step_with_gravity_compensation(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_forward(model, data)
    data.qfrc_applied[:6] = data.qfrc_bias[:6]
    mujoco.mj_step(model, data)


def _move_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    goal: np.ndarray,
    trajectory_steps: int,
    hold_steps: int = 400,
) -> None:
    start = data.qpos[:6].copy()
    for index in range(trajectory_steps):
        t = (index + 1) / trajectory_steps
        smooth = t * t * (3.0 - 2.0 * t)
        data.ctrl[:6] = start + (goal - start) * smooth
        _step_with_gravity_compensation(model, data)
    for _ in range(hold_steps):
        data.ctrl[:6] = goal
        _step_with_gravity_compensation(model, data)


def run_check(output: Path) -> dict[str, float]:
    scene = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.ctrl[:6] = data.qpos[:6]
    data.ctrl[6:] = [0.0, 0.0]
    for _ in range(300):
        _step_with_gravity_compensation(model, data)

    block_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_block")
    initial_position = data.xpos[block_id].copy()
    reachability = check_side_grasp_reachability(model, data, initial_position)
    if not reachability.reachable or reachability.grasp is None:
        raise AssertionError(f"red block is not reachable: {reachability.reason}")

    _move_arm(model, data, reachability.pregrasp.qpos, 1500)
    _move_arm(model, data, reachability.grasp.qpos, 1000)

    # Close until both high-friction pads establish contact. Force-limited actuators
    # stop naturally against the block instead of forcing the fingers through it.
    data.ctrl[6:] = [0.060, -0.060]
    for _ in range(1000):
        _step_with_gravity_compensation(model, data)
    left_touch, right_touch = map(float, data.sensordata[:2])
    if left_touch < 1.0 or right_touch < 1.0:
        raise AssertionError(f"bilateral contact failed: {left_touch:.3f}/{right_touch:.3f} N")

    lift_target = data.xpos[block_id].copy() + np.array([0.0, 0.0, 0.15])
    lift_ik = solve_tcp_ik(
        model,
        data,
        lift_target,
        np.eye(3),
        initial_arm_qpos=data.qpos[:6],
    )
    if not lift_ik.reachable:
        raise AssertionError(f"lift pose IK failed: {lift_ik.reason}")
    _move_arm(model, data, lift_ik.qpos, 1200)

    lifted_position = data.xpos[block_id].copy()
    lift_height = float(lifted_position[2] - initial_position[2])
    if lift_height < 0.08:
        raise AssertionError(f"friction grasp did not lift the block: dz={lift_height:.4f} m")

    view = VIEWS["front"]
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = view["lookat"]
    camera.distance = view["distance"]
    camera.azimuth = view["azimuth"]
    camera.elevation = view["elevation"]
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        renderer.update_scene(data, camera=camera)
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(renderer.render()).save(output)
    finally:
        renderer.close()

    result = {
        "pregrasp_position_error_m": reachability.pregrasp.position_error_m,
        "grasp_position_error_m": reachability.grasp.position_error_m,
        "left_touch_n": left_touch,
        "right_touch_n": right_touch,
        "lift_height_m": lift_height,
    }
    print("MUJOCO GRASP PHYSICS CHECK OK", result)
    print(output.resolve())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mujoco_grasp_check.png")
    )
    args = parser.parse_args()
    run_check(args.output)


if __name__ == "__main__":
    main()
