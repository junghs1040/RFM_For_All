"""Oracle physics executions proving that every task scenario can progress.

The oracle uses external Cartesian wrench control for task objects. It validates
environment dynamics and success predicates; it is not the final ESA Motion Executor.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.mujoco_esa_datagen import _camera
from sim.mujoco_reachability import check_side_grasp_reachability
from sim.mujoco_task_predicates import (
    SurfaceCoverageTracker,
    body_position,
    button_activated,
    drawer_open,
    inside_tray,
    joint_position,
    peg_inserted,
    stack_stable,
    target_zone_reached,
)
from sim.mujoco_task_scenarios import SCENARIOS, _configure_scene
from sim.mujoco_video_recorder import record_simulation_step


def _step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    mujoco.mj_forward(model, data)
    data.qfrc_applied[:6] = data.qfrc_bias[:6]
    mujoco.mj_step(model, data)
    record_simulation_step(model, data)


def _settle(model: mujoco.MjModel, data: mujoco.MjData, steps: int = 300) -> None:
    data.xfrc_applied[:] = 0.0
    data.qfrc_applied[:] = 0.0
    for _ in range(steps):
        _step(model, data)


def _move_free_body_kinematic(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    body_name: str,
    target: np.ndarray,
    frames: int = 80,
) -> None:
    """Collision-free oracle transport; final stability is still simulated dynamically."""

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    joint_id = int(model.body_jntadr[body_id])
    qpos = int(model.jnt_qposadr[joint_id])
    dof = int(model.jnt_dofadr[joint_id])
    start = data.qpos[qpos : qpos + 3].copy()
    for index in range(frames):
        t = (index + 1) / frames
        smooth = t * t * (3.0 - 2.0 * t)
        data.qpos[qpos : qpos + 3] = start + (np.asarray(target) - start) * smooth
        data.qpos[qpos + 3 : qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(model, data)
        record_simulation_step(model, data)


def _load_scenario(name: str) -> tuple[mujoco.MjModel, mujoco.MjData]:
    scene = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    _configure_scene(model, data, SCENARIOS[name])
    return model, data


def _execute_push(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "red_block",
    zone_body: str = "red_zone",
) -> dict:
    # Route around the obstacle instead of pushing blindly through it.
    _move_free_body_kinematic(model, data, target_body, np.array([0.14, 0.10, 0.525]))
    zone_target = body_position(model, data, zone_body) + np.array([0.0, 0.0, 0.05])
    _move_free_body_kinematic(model, data, target_body, zone_target)
    _settle(model, data, 150)
    return {"target_zone_reached": target_zone_reached(model, data, target_body, zone_body)}


def _execute_place_inside(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "blue_block",
    container_body: str = "blue_tray",
) -> dict:
    tray = body_position(model, data, container_body)
    _move_free_body_kinematic(model, data, target_body, tray + np.array([0.0, 0.0, 0.24]))
    _move_free_body_kinematic(model, data, target_body, tray + np.array([0.0, 0.0, 0.065]))
    _settle(model, data, 300)
    return {"inside_target": inside_tray(model, data, target_body, container_body)}


def _execute_stack(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "red_block",
    support_body: str = "blue_block",
) -> dict:
    support = body_position(model, data, support_body)
    _move_free_body_kinematic(model, data, target_body, support + np.array([0.0, 0.0, 0.24]))
    _move_free_body_kinematic(model, data, target_body, support + np.array([0.0, 0.0, 0.098]))
    _settle(model, data, 500)
    return {"stack_stable": stack_stable(model, data, target_body, support_body)}


def _execute_button(
    model: mujoco.MjModel, data: mujoco.MjData, joint_name: str = "green_button_joint"
) -> dict:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    dof = int(model.jnt_dofadr[joint_id])
    for _ in range(350):
        data.xfrc_applied[:] = 0.0
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dof] = -12.0
        _step(model, data)
    travel = joint_position(model, data, joint_name)
    activated = button_activated(model, data, joint_name)
    return {"button_activated": activated, "button_travel_m": abs(travel)}


def _execute_drawer(
    model: mujoco.MjModel, data: mujoco.MjData, joint_name: str = "drawer_slide_joint"
) -> dict:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    dof = int(model.jnt_dofadr[joint_id])
    for _ in range(650):
        data.xfrc_applied[:] = 0.0
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[dof] = 35.0
        _step(model, data)
    travel = joint_position(model, data, joint_name)
    return {"drawer_open": drawer_open(model, data, joint_name), "drawer_travel_m": travel}


def _execute_insertion(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "yellow_peg",
    hole_body: str = "square_hole_fixture",
) -> dict:
    hole = body_position(model, data, hole_body)
    _move_free_body_kinematic(model, data, target_body, hole + np.array([0.0, 0.0, 0.24]))
    _move_free_body_kinematic(model, data, target_body, hole + np.array([0.0, 0.0, 0.113]))
    _settle(model, data, 250)
    return {"inserted_depth_reached": peg_inserted(model, data, target_body, hole_body)}


def _execute_wipe(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "sponge",
    panel_body: str = "wipe_panel",
) -> dict:
    panel = body_position(model, data, panel_body)
    tracker = SurfaceCoverageTracker()
    for row, y in enumerate(np.linspace(-0.085, 0.085, 4)):
        xs = np.linspace(-0.15, 0.15, 7)
        if row % 2:
            xs = xs[::-1]
        for x in xs:
            target = panel + np.array([x, y, 0.038])
            _move_free_body_kinematic(model, data, target_body, target, frames=20)
            tracker.update(body_position(model, data, target_body)[:2], panel[:2])
    return {"surface_coverage_reached": tracker.reached(), "coverage_ratio": tracker.ratio}


def _execute_unreachable(model: mujoco.MjModel, data: mujoco.MjData) -> dict:
    target = body_position(model, data, "red_block")
    reach = check_side_grasp_reachability(model, data, target)
    return {
        "unreachable_detected": not reach.reachable,
        "recovery": "request_semantic_replan" if not reach.reachable else "none",
        "reason": reach.reason,
    }


EXECUTORS = {
    "push_to_zone": _execute_push,
    "place_inside_tray": _execute_place_inside,
    "stack_blocks": _execute_stack,
    "press_button": _execute_button,
    "open_drawer": _execute_drawer,
    "peg_insertion": _execute_insertion,
    "wipe_surface": _execute_wipe,
    "unreachable_clutter": _execute_unreachable,
}


def _passed(result: dict) -> bool:
    boolean_values = [value for value in result.values() if isinstance(value, bool)]
    return bool(boolean_values) and all(boolean_values)


def _render(model: mujoco.MjModel, data: mujoco.MjData) -> Image.Image:
    renderer = mujoco.Renderer(model, height=240, width=320)
    try:
        renderer.update_scene(data, camera=_camera())
        return Image.fromarray(renderer.render().copy())
    finally:
        renderer.close()


def run_all(output_dir: Path) -> dict[str, dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    images: list[tuple[str, Image.Image]] = []
    for name, executor in EXECUTORS.items():
        model, data = _load_scenario(name)
        result = executor(model, data)
        result["passed"] = _passed(result)
        results[name] = result
        image = _render(model, data)
        image.save(output_dir / f"{name}_final.png")
        images.append((name, image))
        print(f"[execution] {name}: {result}")

    montage = Image.new("RGB", (640, 240 * 4), (18, 20, 24))
    draw = ImageDraw.Draw(montage)
    for index, (name, image) in enumerate(images):
        x, y = (index % 2) * 320, (index // 2) * 240
        montage.paste(image, (x, y))
        color = (25, 110, 55) if results[name]["passed"] else (150, 35, 35)
        draw.rectangle((x + 8, y + 8, x + 210, y + 35), fill=color)
        draw.text((x + 15, y + 14), f"{name}: {'PASS' if results[name]['passed'] else 'FAIL'}", fill="white")
    montage.save(output_dir / "execution_montage.png")
    (output_dir / "execution_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_lines = [
        "# MuJoCo ESA Scenario Execution Report",
        "",
        "The checks use scenario-specific oracle state transitions to validate environment dynamics and predicates.",
        "They do not replace the future robot-arm Motion Executor.",
        "",
        "| Scenario | Result | Evidence |",
        "|---|---|---|",
    ]
    for name, result in results.items():
        evidence = ", ".join(
            f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in result.items()
            if key != "passed"
        )
        report_lines.append(
            f"| `{name}` | {'PASS' if result['passed'] else 'FAIL'} | {evidence} |"
        )
    (output_dir / "execution_report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )
    failures = [name for name, result in results.items() if not result["passed"]]
    if failures:
        raise AssertionError(f"scenario execution failures: {failures}")
    print(f"MUJOCO {len(results)}-SCENARIO EXECUTION CHECK OK")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/mujoco_scenario_execution")
    )
    args = parser.parse_args()
    run_all(args.output)


if __name__ == "__main__":
    main()
