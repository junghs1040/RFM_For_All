"""Default lightweight ESA RGB-D dataset generator based on MuJoCo.

It renders RGB, metric depth and geom-instance segmentation, estimates object
geometry from those sensor outputs (not simulator object poses), and writes the
same episode format consumed by ``data/esa_dataset.py``.

Run from Project/:
    .venv-mujoco/Scripts/python sim/mujoco_esa_datagen.py --num-episodes 20
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perception.rgbd_geometry import estimate_object_geometry
from sim.esa_label_utils import force_strategy_from_material, write_episode
from sim.mujoco_reachability import ReachabilityResult, check_side_grasp_reachability


BLOCKS = {
    "red": {"geom": "red_block_geom", "joint": "red_block_free", "category_id": 5, "half_size": (0.050, 0.040, 0.050), "ko": "빨간"},
    "blue": {"geom": "blue_block_geom", "joint": "blue_block_free", "category_id": 6, "half_size": (0.045, 0.045, 0.045), "ko": "파란"},
    "yellow": {"geom": "yellow_block_geom", "joint": "yellow_block_free", "category_id": 7, "half_size": (0.040, 0.035, 0.040), "ko": "노란"},
    "green": {"geom": "green_block_geom", "joint": "green_block_free", "category_id": 8, "half_size": (0.055, 0.040, 0.055), "ko": "초록"},
}


def _camera() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (0.02, 0.0, 0.66)
    camera.distance = 2.05
    camera.azimuth = 135.0
    camera.elevation = -22.0
    return camera


def _intrinsics(width: int, height: int, fovy_degrees: float) -> dict[str, float]:
    fy = 0.5 * height / math.tan(math.radians(fovy_degrees) * 0.5)
    return {"fx": fy, "fy": fy, "cx": (width - 1) * 0.5, "cy": (height - 1) * 0.5}


def _camera_to_robot_base(renderer: mujoco.Renderer, robot_base_world: np.ndarray) -> np.ndarray:
    """Read the actual rendered GL camera and return optical -> robot-base transform."""

    gl_camera = renderer.scene.camera[0]
    position = np.asarray(gl_camera.pos, dtype=np.float64)
    forward = np.asarray(gl_camera.forward, dtype=np.float64)
    up = np.asarray(gl_camera.up, dtype=np.float64)
    forward /= np.linalg.norm(forward)
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)

    # Optical convention expected by rgbd_geometry: +x right, +y down, +z forward.
    rotation_world_optical = np.column_stack([right, -up, forward])
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation_world_optical
    transform[:3, 3] = position - robot_base_world
    return transform


def _render_rgbd_segmentation(
    renderer: mujoco.Renderer, data: mujoco.MjData, camera: mujoco.MjvCamera
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    renderer.disable_depth_rendering()
    renderer.disable_segmentation_rendering()
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render().copy()

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=camera)
    depth = renderer.render().copy()
    renderer.disable_depth_rendering()

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=camera)
    segmentation = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    return rgb, depth, segmentation


def _sample_positions(rng: np.random.Generator) -> dict[str, tuple[float, float]]:
    positions: dict[str, tuple[float, float]] = {}
    for color, spec in BLOCKS.items():
        for _ in range(200):
            candidate = (float(rng.uniform(0.02, 0.48)), float(rng.uniform(-0.32, 0.32)))
            if all(
                np.linalg.norm(np.asarray(candidate) - np.asarray(other))
                > np.linalg.norm(spec["half_size"][:2])
                + np.linalg.norm(BLOCKS[other_color]["half_size"][:2])
                + 0.045
                for other_color, other in positions.items()
            ):
                positions[color] = candidate
                break
        else:
            raise RuntimeError("could not sample non-overlapping block positions")
    return positions


def _reset_scene(
    model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator
) -> dict[str, ReachabilityResult]:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    positions = _sample_positions(rng)
    for color, (x, y) in positions.items():
        spec = BLOCKS[color]
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, spec["joint"])
        qpos_address = model.jnt_qposadr[joint_id]
        data.qpos[qpos_address : qpos_address + 7] = [x, y, 0.475 + spec["half_size"][2], 1, 0, 0, 0]
    data.ctrl[:] = data.qpos[: model.nu]
    mujoco.mj_forward(model, data)
    for _ in range(300):
        mujoco.mj_step(model, data)

    reachability: dict[str, ReachabilityResult] = {}
    for color in BLOCKS:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{color}_block")
        reachability[color] = check_side_grasp_reachability(
            model, data, data.xpos[body_id].copy()
        )
    return reachability


def _extract_objects(
    model: mujoco.MjModel,
    depth: np.ndarray,
    segmentation: np.ndarray,
    intrinsics: dict[str, float],
    camera_to_base: np.ndarray,
    reachability: dict[str, ReachabilityResult],
) -> list[dict]:
    objects: list[dict] = []
    for color, spec in BLOCKS.items():
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, spec["geom"])
        mask_bool = (segmentation[..., 0] == geom_id) & (
            segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        )
        mask = mask_bool.astype(np.uint8) * 255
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
        objects.append(
            {
                "object_id": f"{color}_block",
                "category_id": spec["category_id"],
                "mask": mask,
                "center_3d": geometry.center_3d,
                "size_xyz": geometry.size_xyz,
                "coordinate_frame": geometry.coordinate_frame,
                "position_uncertainty": geometry.position_uncertainty,
                "depth_valid_ratio": geometry.depth_valid_ratio,
                "visibility": 1.0,
                "geometry_confidence": geometry.geometry_confidence,
                "point_cloud": geometry.point_cloud,
                "reachability": {
                    "reachable": reachability[color].reachable,
                    "collision_free_pregrasp": reachability[color].collision_free,
                    "pregrasp_qpos": reachability[color].pregrasp.qpos.tolist(),
                    "grasp_qpos": (
                        reachability[color].grasp.qpos.tolist()
                        if reachability[color].grasp is not None
                        else None
                    ),
                    "position_error_m": (
                        reachability[color].grasp.position_error_m
                        if reachability[color].grasp is not None
                        else reachability[color].pregrasp.position_error_m
                    ),
                    "reason": reachability[color].reason,
                },
            }
        )
    return objects


def _esa_label(target_color: str) -> dict:
    spec = BLOCKS[target_color]
    target_id = f"{target_color}_block"
    return {
        "instruction": f"테이블 위의 {spec['ko']} 블록을 집어라",
        "action_type": "grasp_and_lift",
        "target_object_id": target_id,
        "functional_region": {"semantic_part": "body"},
        "desired_effect": {"predicate": "held_by", "object": "gripper_1"},
        "contact": {"mode": "bilateral"},
        "approach": {
            "direction_object_frame": [1.0, 0.0, 0.0],
            "precontact_distance_m": 0.14,
            "orientation_6d": [1, 0, 0, 0, 1, 0],
        },
        "force": {"objective": force_strategy_from_material(spec["category_id"])},
        "success_predicates": ["object_follows_gripper", "lift_height_above_threshold"],
        "failure_predicates": ["object_dropped", "wrong_contact"],
        "recovery": {"default": "open_and_regrasp"},
        "available_labels": {
            "target": True,
            "action": True,
            "part": True,
            "effect_predicate": True,
            "effect_object": False,
            "contact": True,
            "force": True,
            "recovery": True,
            "geometry": False,
            "predicates": True,
        },
    }


def generate_dataset(
    output: Path, num_episodes: int, width: int, height: int, seed: int
) -> None:
    scene = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)
    camera = _camera()
    intrinsics = _intrinsics(width, height, model.vis.global_.fovy)
    robot_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
    robot_base_world = model.body_pos[robot_body_id].copy()
    rng = np.random.default_rng(seed)

    try:
        generated = 0
        attempts = 0
        while generated < num_episodes:
            attempts += 1
            if attempts > num_episodes * 5:
                raise RuntimeError("too many invisible/invalid RGB-D scenes")
            target_color = list(BLOCKS)[generated % len(BLOCKS)]
            reachability = _reset_scene(model, data, rng)
            # The commanded target must have a collision-free pregrasp and grasp IK.
            # Distractors retain their reachability metadata but need not all be reachable.
            if not reachability[target_color].reachable:
                continue
            rgb, depth, segmentation = _render_rgbd_segmentation(renderer, data, camera)
            camera_to_base = _camera_to_robot_base(renderer, robot_base_world)
            objects = _extract_objects(
                model, depth, segmentation, intrinsics, camera_to_base, reachability
            )
            if len(objects) != len(BLOCKS) or f"{target_color}_block" not in {
                obj["object_id"] for obj in objects
            }:
                continue

            label = _esa_label(target_color)
            camera_metadata = {
                "intrinsics": intrinsics,
                "depth_unit_m": 1.0,
                "depth_aligned_to_rgb": True,
                "optical_frame": "camera_optical",
                "output_frame": "robot_base",
                "camera_to_output": camera_to_base.tolist(),
                "simulator": "mujoco",
            }
            robot_state = {f"joint_{i + 1}": float(data.qpos[i]) for i in range(6)}
            robot_state["gripper_width"] = 0.13
            write_episode(
                output,
                generated,
                rgb,
                objects,
                robot_state,
                label,
                depth=depth,
                camera=camera_metadata,
            )
            print(f"[mujoco] episode {generated:04d}: target={target_color}_block")
            generated += 1
    finally:
        renderer.close()

    manifest = {
        "simulator": "mujoco",
        "scene": scene.name,
        "num_episodes": num_episodes,
        "resolution": [width, height],
        "seed": seed,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[mujoco] done: {num_episodes} episodes -> {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MuJoCo RGB-D ESA dataset generator")
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    generate_dataset(args.output, args.num_episodes, args.width, args.height, args.seed)


if __name__ == "__main__":
    main()
