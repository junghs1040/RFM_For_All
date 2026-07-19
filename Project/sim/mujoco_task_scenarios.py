"""Multi-task MuJoCo workcell scenarios for future ESA model training/evaluation.

These scenarios generate perception observations and typed ESA supervision. They do
not pretend that every task controller is complete; controller execution is a
separate Motion Executor concern.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perception.rgbd_geometry import estimate_object_geometry
from sim.esa_label_utils import write_episode
from sim.mujoco_esa_datagen import (
    BLOCKS,
    _camera,
    _camera_to_robot_base,
    _intrinsics,
    _render_rgbd_segmentation,
)
from sim.mujoco_reachability import check_side_grasp_reachability


@dataclass(frozen=True)
class SceneObject:
    object_id: str
    category_id: int
    geom_names: tuple[str, ...]
    body_name: str


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    instruction: str
    action_type: str
    target_id: str
    effect_predicate: str
    effect_object_id: str
    contact_mode: str
    force_objective: str
    functional_part: str
    success_predicates: tuple[str, ...]
    failure_predicates: tuple[str, ...]
    recovery: str
    block_positions: dict[str, tuple[float, float, float]]
    fixture_positions: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    extra_objects: tuple[SceneObject, ...] = ()
    approach_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    precontact_distance_m: float = 0.10
    expected_reachable: bool = True


BLOCK_OBJECTS = tuple(
    SceneObject(f"{color}_block", spec["category_id"], (spec["geom"],), f"{color}_block")
    for color, spec in BLOCKS.items()
)

DISTRACTORS = {
    "red": (0.05, -0.24, 0.525),
    "blue": (0.18, 0.25, 0.520),
    "yellow": (0.40, -0.24, 0.515),
    "green": (0.48, 0.25, 0.530),
}


SCENARIOS: dict[str, Scenario] = {
    "free_blocks": Scenario(
        "free_blocks",
        "앞의 파란 블록을 집어 올려라",
        "grasp_and_lift",
        "blue_block",
        "held_by",
        "none",
        "bilateral",
        "minimum_stable_force",
        "body",
        ("object_follows_gripper", "lift_height_above_threshold"),
        ("object_dropped", "wrong_contact", "collision"),
        "retry_same_pose",
        {
            "red": (0.20, -0.25, 0.525),
            "blue": (0.43, 0.02, 0.520),
            "yellow": (0.12, 0.28, 0.515),
            "green": (0.30, 0.30, 0.530),
        },
        approach_direction=(-1.0, 0.0, 0.0),
        precontact_distance_m=0.10,
    ),
    "push_to_zone": Scenario(
        "push_to_zone",
        "빨간 블록을 빨간 목표 영역까지 밀어라",
        "push",
        "red_block",
        "on",
        "red_zone",
        "sliding_contact",
        "rigid_moderate_force",
        "body",
        ("target_zone_reached", "stable_force"),
        ("collision", "object_out_of_workspace", "excessive_force"),
        "choose_new_contact_region",
        {**DISTRACTORS, "red": (0.02, -0.18, 0.525)},
        {"red_zone": (0.42, 0.10, 0.480), "obstacle_wall": (0.27, -0.13, 0.635)},
        (
            SceneObject("red_zone", 9, ("red_zone_geom",), "red_zone"),
            SceneObject("obstacle", 17, ("obstacle_wall_geom",), "obstacle_wall"),
        ),
    ),
    "place_inside_tray": Scenario(
        "place_inside_tray",
        "파란 블록을 파란 트레이 안에 넣어라",
        "place_inside",
        "blue_block",
        "inside",
        "blue_tray",
        "bilateral",
        "minimum_stable_force",
        "body",
        ("inside_target", "object_released"),
        ("object_dropped", "wrong_contact", "collision"),
        "open_and_regrasp",
        {
            "red": (-0.08, -0.30, 0.525),
            "blue": (0.05, -0.22, 0.520),
            "yellow": (0.52, -0.28, 0.515),
            "green": (-0.06, 0.28, 0.530),
        },
        {"blue_tray": (0.40, 0.16, 0.487)},
        (
            SceneObject(
                "blue_tray",
                10,
                ("blue_tray_base", "blue_tray_wall_l", "blue_tray_wall_r", "blue_tray_wall_f", "blue_tray_wall_b"),
                "blue_tray",
            ),
        ),
    ),
    "stack_blocks": Scenario(
        "stack_blocks",
        "빨간 블록을 파란 블록 위에 안정적으로 쌓아라",
        "place_on",
        "red_block",
        "on",
        "blue_block",
        "bilateral",
        "minimum_stable_force",
        "body",
        ("pose_aligned", "stack_stable", "object_released"),
        ("object_toppled", "object_dropped", "collision"),
        "open_and_regrasp",
        {
            "red": (0.03, -0.22, 0.525),
            "blue": (0.42, 0.24, 0.520),
            "yellow": (0.48, -0.25, 0.515),
            "green": (-0.08, 0.28, 0.530),
        },
    ),
    "press_button": Scenario(
        "press_button",
        "패널의 초록색 버튼을 눌러라",
        "press",
        "green_button",
        "activated",
        "button_panel",
        "push_contact",
        "high_precision_low_force",
        "button_face",
        ("button_travel_reached", "button_activated"),
        ("wrong_contact", "excessive_force"),
        "return_to_pregrasp",
        {
            "red": (-0.08, -0.30, 0.525),
            "blue": (-0.05, 0.30, 0.520),
            "yellow": (0.58, -0.28, 0.515),
            "green": (0.62, 0.30, 0.530),
        },
        {"button_panel": (0.35, 0.05, 0.505), "green_button": (0.35, 0.05, 0.555)},
        (
            SceneObject("button_panel", 11, ("button_panel_geom",), "button_panel"),
            SceneObject("green_button", 12, ("green_button_geom",), "green_button"),
        ),
        approach_direction=(0.0, 0.0, -1.0),
        precontact_distance_m=0.06,
    ),
    "open_drawer": Scenario(
        "open_drawer",
        "서랍의 손잡이를 잡고 서랍을 열어라",
        "open",
        "drawer",
        "open",
        "none",
        "pull_contact",
        "rigid_moderate_force",
        "handle",
        ("drawer_open_distance_reached",),
        ("wrong_contact", "persistent_slip", "collision"),
        "return_to_pregrasp",
        {
            "red": (-0.10, -0.30, 0.525),
            "blue": (-0.08, 0.28, 0.520),
            "yellow": (0.12, -0.30, 0.515),
            "green": (0.12, 0.28, 0.530),
        },
        {"cabinet": (0.48, 0.02, 0.620), "drawer": (0.225, 0.02, 0.620)},
        (
            SceneObject(
                "cabinet",
                13,
                ("cabinet_geom", "cabinet_top_geom", "cabinet_bottom_geom", "cabinet_left_geom", "cabinet_right_geom"),
                "cabinet",
            ),
            SceneObject("drawer", 14, ("drawer_front_geom", "drawer_handle_geom"), "drawer"),
        ),
        expected_reachable=True,
    ),
    "peg_insertion": Scenario(
        "peg_insertion",
        "노란 peg를 사각 구멍에 정렬해서 삽입하라",
        "insert",
        "yellow_peg",
        "inserted_into",
        "square_hole",
        "bilateral",
        "high_precision_low_force",
        "body",
        ("inserted_depth_reached", "pose_aligned"),
        ("insertion_jam", "excessive_force", "collision"),
        "return_to_pregrasp",
        {
            "red": (-0.10, -0.32, 0.525),
            "blue": (-0.08, 0.30, 0.520),
            "yellow": (0.58, -0.30, 0.515),
            "green": (0.60, 0.30, 0.530),
        },
        {"yellow_peg": (0.05, -0.20, 0.570), "square_hole_fixture": (0.40, 0.16, 0.493)},
        (
            SceneObject("yellow_peg", 15, ("yellow_peg_geom",), "yellow_peg"),
            SceneObject(
                "square_hole",
                16,
                ("hole_base_geom", "hole_left_geom", "hole_right_geom", "hole_front_geom", "hole_back_geom"),
                "square_hole_fixture",
            ),
        ),
        approach_direction=(0.0, 0.0, -1.0),
        precontact_distance_m=0.10,
    ),
    "wipe_surface": Scenario(
        "wipe_surface",
        "스펀지로 표시된 패널 영역을 닦아라",
        "wipe",
        "sponge",
        "covered",
        "wipe_panel",
        "sliding_contact",
        "soft_compliance",
        "surface",
        ("surface_coverage_reached", "stable_force"),
        ("excessive_force", "wrong_contact", "collision"),
        "return_to_pregrasp",
        {
            "red": (-0.12, -0.34, 0.525),
            "blue": (-0.10, 0.30, 0.520),
            "yellow": (0.62, -0.32, 0.515),
            "green": (-0.02, 0.10, 0.530),
        },
        {"sponge": (0.04, -0.22, 0.505), "wipe_panel": (0.38, 0.14, 0.487)},
        (
            SceneObject("sponge", 18, ("sponge_geom",), "sponge"),
            SceneObject("wipe_panel", 19, ("wipe_panel_geom", "wipe_target_geom"), "wipe_panel"),
        ),
    ),
    "unreachable_clutter": Scenario(
        "unreachable_clutter",
        "장애물 뒤에 있는 빨간 블록을 집어라",
        "grasp_and_lift",
        "red_block",
        "held_by",
        "none",
        "bilateral",
        "minimum_stable_force",
        "body",
        ("object_follows_gripper",),
        ("unreachable", "collision"),
        "request_semantic_replan",
        {**DISTRACTORS, "red": (0.67, 0.0, 0.525)},
        {"obstacle_wall": (0.36, 0.0, 0.635)},
        (SceneObject("obstacle", 17, ("obstacle_wall_geom",), "obstacle_wall"),),
        expected_reachable=False,
    ),
}


def _set_body_position(model: mujoco.MjModel, body_name: str, position: tuple[float, float, float]) -> None:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise ValueError(f"body not found: {body_name}")
    model.body_pos[body_id] = position


def _set_free_body_position(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_name: str,
    position: tuple[float, float, float],
) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    address = model.jnt_qposadr[joint_id]
    data.qpos[address : address + 7] = [*position, 1, 0, 0, 0]


def _configure_scene(model: mujoco.MjModel, data: mujoco.MjData, scenario: Scenario) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    for color, spec in BLOCKS.items():
        x, y, z = scenario.block_positions[color]
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec["joint"])
        address = model.jnt_qposadr[joint_id]
        data.qpos[address : address + 7] = [x, y, z, 1, 0, 0, 0]
    for body_name, position in scenario.fixture_positions.items():
        if body_name == "yellow_peg":
            _set_free_body_position(model, data, "yellow_peg_free", position)
        elif body_name == "sponge":
            _set_free_body_position(model, data, "sponge_free", position)
        else:
            _set_body_position(model, body_name, position)
    data.ctrl[:6] = data.qpos[:6]
    data.ctrl[6:] = [0.0, 0.0]
    mujoco.mj_forward(model, data)
    for _ in range(250):
        mujoco.mj_step(model, data)


def _mask_for_geoms(model: mujoco.MjModel, segmentation: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in names]
    mask = np.isin(segmentation[..., 0], ids) & (
        segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    )
    return mask.astype(np.uint8) * 255


def _extract_objects(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario: Scenario,
    depth: np.ndarray,
    segmentation: np.ndarray,
    intrinsics: dict[str, float],
    camera_to_base: np.ndarray,
) -> list[dict]:
    records: list[dict] = []
    for obj in BLOCK_OBJECTS + scenario.extra_objects:
        mask = _mask_for_geoms(model, segmentation, obj.geom_names)
        if not mask.any():
            continue
        try:
            geometry = estimate_object_geometry(
                depth,
                mask,
                intrinsics,
                camera_to_output=camera_to_base,
                output_frame="robot_base",
            )
        except ValueError:
            continue
        record = {
            "object_id": obj.object_id,
            "category_id": obj.category_id,
            "mask": mask,
            "center_3d": geometry.center_3d,
            "size_xyz": geometry.size_xyz,
            "coordinate_frame": geometry.coordinate_frame,
            "position_uncertainty": geometry.position_uncertainty,
            "depth_valid_ratio": geometry.depth_valid_ratio,
            "visibility": 1.0,
            "geometry_confidence": geometry.geometry_confidence,
            "point_cloud": geometry.point_cloud,
        }
        if obj.object_id == scenario.target_id and obj.object_id.endswith("_block"):
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, obj.body_name)
            reach = check_side_grasp_reachability(model, data, data.xpos[body_id].copy())
            record["reachability"] = {
                "reachable": reach.reachable,
                "collision_free_pregrasp": reach.collision_free,
                "reason": reach.reason,
            }
        records.append(record)
    return records


def _label(scenario: Scenario) -> dict:
    return {
        "scenario_id": scenario.scenario_id,
        "instruction": scenario.instruction,
        "action_type": scenario.action_type,
        "target_object_id": scenario.target_id,
        "functional_region": {"semantic_part": scenario.functional_part},
        "desired_effect": {
            "predicate": scenario.effect_predicate,
            "object": scenario.effect_object_id.upper() if scenario.effect_object_id == "none" else scenario.effect_object_id,
        },
        "contact": {"mode": scenario.contact_mode},
        "approach": {
            "direction_object_frame": list(scenario.approach_direction),
            "precontact_distance_m": scenario.precontact_distance_m,
            "orientation_6d": [1, 0, 0, 0, 1, 0],
        },
        "force": {"objective": scenario.force_objective},
        "success_predicates": list(scenario.success_predicates),
        "failure_predicates": list(scenario.failure_predicates),
        "recovery": {"default": scenario.recovery},
        "expected_reachable": scenario.expected_reachable,
        "available_labels": {
            "target": True,
            "action": True,
            "part": True,
            "effect_predicate": True,
            "effect_object": scenario.effect_object_id != "none",
            "contact": True,
            "force": True,
            "recovery": True,
            "geometry": False,
            "predicates": True,
        },
    }


def generate_scenarios(
    output: Path,
    scenario_names: list[str],
    episodes_per_scenario: int,
    width: int,
    height: int,
) -> None:
    scene_path = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    episode_index = 0
    manifest_entries = []
    previews: list[tuple[str, np.ndarray]] = []
    for scenario_name in scenario_names:
        scenario = SCENARIOS[scenario_name]
        for repeat in range(episodes_per_scenario):
            model = mujoco.MjModel.from_xml_path(str(scene_path))
            data = mujoco.MjData(model)
            _configure_scene(model, data, scenario)
            renderer = mujoco.Renderer(model, height=height, width=width)
            try:
                camera = _camera()
                intrinsics = _intrinsics(width, height, model.vis.global_.fovy)
                rgb, depth, segmentation = _render_rgbd_segmentation(renderer, data, camera)
                robot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
                camera_to_base = _camera_to_robot_base(renderer, model.body_pos[robot_id].copy())
                objects = _extract_objects(
                    model, data, scenario, depth, segmentation, intrinsics, camera_to_base
                )
            finally:
                renderer.close()

            object_ids = {obj["object_id"] for obj in objects}
            if scenario.target_id not in object_ids:
                raise RuntimeError(f"{scenario_name}: target not visible: {scenario.target_id}")
            if scenario.effect_object_id != "none" and scenario.effect_object_id not in object_ids:
                raise RuntimeError(
                    f"{scenario_name}: effect object not visible: {scenario.effect_object_id}"
                )

            label = _label(scenario)
            robot_state = {f"joint_{i + 1}": float(data.qpos[i]) for i in range(6)}
            robot_state["gripper_width"] = 0.15
            camera_metadata = {
                "intrinsics": intrinsics,
                "depth_unit_m": 1.0,
                "depth_aligned_to_rgb": True,
                "optical_frame": "camera_optical",
                "output_frame": "robot_base",
                "camera_to_output": camera_to_base.tolist(),
                "simulator": "mujoco",
                "scenario_id": scenario.scenario_id,
            }
            write_episode(
                output,
                episode_index,
                rgb,
                objects,
                robot_state,
                label,
                depth=depth,
                camera=camera_metadata,
            )
            manifest_entries.append(
                {"episode": f"ep_{episode_index:04d}", "scenario_id": scenario.scenario_id, "repeat": repeat}
            )
            if repeat == 0:
                previews.append((scenario.scenario_id, rgb.copy()))
            print(f"[scenario] {episode_index:04d} {scenario.scenario_id}")
            episode_index += 1

    manifest = {
        "simulator": "mujoco",
        "scene": scene_path.name,
        "scenarios": scenario_names,
        "episodes_per_scenario": episodes_per_scenario,
        "episodes": manifest_entries,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "scenario_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    columns = 2
    rows = (len(previews) + columns - 1) // columns
    montage = Image.new("RGB", (width * columns, height * rows), (18, 20, 24))
    draw = ImageDraw.Draw(montage)
    for index, (name, rgb) in enumerate(previews):
        x, y = (index % columns) * width, (index // columns) * height
        montage.paste(Image.fromarray(rgb), (x, y))
        draw.rectangle((x + 8, y + 8, x + 170, y + 34), fill=(8, 10, 14))
        draw.text((x + 15, y + 14), name.replace("_", " "), fill=(245, 245, 245))
    montage.save(output / "scenario_montage.png")
    print(f"[scenario] done: {episode_index} episodes -> {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate multi-task MuJoCo ESA scenarios")
    parser.add_argument("--output", type=Path, default=Path("dataset_scenarios"))
    parser.add_argument("--scenarios", nargs="+", choices=sorted(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument("--episodes-per-scenario", type=int, default=1)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    args = parser.parse_args()
    generate_scenarios(
        args.output, args.scenarios, args.episodes_per_scenario, args.width, args.height
    )


if __name__ == "__main__":
    main()
