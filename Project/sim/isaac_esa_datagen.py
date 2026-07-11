"""Isaac Lab(Isaac Sim 5.0) 기반 ESA perception/grounding 데이터 생성.

Document 03.2.md 경로 D(Simulation) + Stage A(Perception/Grounding) 구현이다.
문서 24절 Stage A: "instruction + image -> target pointer / functional part"는
robot trajectory 없이도 학습 가능하다. 그래서 이 스크립트의 MVP는 pick 정책 없이,
매 에피소드마다 물체 위치를 무작위화(env.reset)한 정적 씬에서:

  - RGB-D + instance segmentation 카메라 관측
  - 대상 물체(scene["object"])의 mask / center_3d / size   ← 시뮬레이터 ground truth, gold 품질
  - 자동 ESA label (target pointer, action_type, approach 휴리스틱, success predicate)

를 만들어 data/esa_dataset.py가 읽는 디스크 포맷으로 저장한다.

⚠️ approach.direction_object_frame은 정적 버전에서는 top-down 휴리스틱이므로 label 품질이 낮다.
   실제 궤적 기반 approach(문서 Stage C)는 pick 정책을 붙인 뒤 esa_label_utils의
   approach_direction_from_trajectory로 대체한다. 그때까지 available_labels.geometry=false로 둔다.

실행 (env_isaaclab 활성화):
    python sim/isaac_esa_datagen.py --num-episodes 50 --output ./dataset --headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Isaac Lab ESA perception/grounding datagen")
    parser.add_argument("--task", type=str, default="Isaac-Lift-Cube-Franka-v0")
    parser.add_argument("--num-episodes", type=int, default=20)
    parser.add_argument("--output", type=str, default="./dataset")
    parser.add_argument("--camera-width", type=int, default=224)
    parser.add_argument("--camera-height", type=int, default=224)
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--render-warmup", type=int, default=8, help="카메라 읽기 직전 sim.render() 반복 (RGB 수렴용)")
    parser.add_argument("--object-class", type=str, default="cube")
    parser.add_argument("--instruction", type=str, default="집을 수 있는 물체를 집어라")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    # --- AppLauncher 최우선 (enable_cameras 필수) ---
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=True)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import numpy as np
    import torch

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    from sim.esa_camera_cfg import add_esa_camera, camera_intrinsics_from_sensor, tag_scene_semantics
    from sim.esa_label_utils import write_episode

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"[datagen] parse env cfg: {args.task}")
    env_cfg = parse_env_cfg(args.task, num_envs=1)
    add_esa_camera(env_cfg, width=args.camera_width, height=args.camera_height)
    tag_scene_semantics(env_cfg, object_class=args.object_class)

    print("[datagen] creating env ...")
    env = gym.make(args.task, cfg=env_cfg)
    device = env.unwrapped.device

    output_root = Path(args.output)
    zero_action = torch.zeros(env.action_space.shape, device=device)

    generated = 0
    while generated < args.num_episodes:
        env.reset()
        # 물체가 무작위 위치에 안착하도록 몇 스텝 정지 동작으로 안정화
        for _ in range(args.settle_steps):
            env.step(zero_action)

        # RGB(RTX/DLSS 시간적 누적)는 물리 스텝만으로는 검게 나올 수 있어,
        # 카메라를 읽기 직전에 렌더 패스를 명시적으로 여러 번 돌려 수렴시킨다.
        # (segmentation/depth는 물리 스텝으로 이미 채워지지만 RGB는 이 warmup이 필요.)
        for _ in range(args.render_warmup):
            env.unwrapped.sim.render()

        frame = _read_camera_frame(env)
        intrinsics = camera_intrinsics_from_sensor(env.unwrapped.scene["esa_camera"])

        objects = _extract_objects(env, frame, args.object_class)
        if not objects:
            # 물체가 카메라에 안 보이면(가림/화면 밖) 이 에피소드는 건너뛴다.
            print(f"[datagen] ep skipped (target not visible)")
            continue

        robot_state = _read_robot_state(env)
        esa_label = _build_esa_label(objects, args.object_class, args.instruction)

        write_episode(
            output_root=output_root,
            episode_idx=generated,
            rgb=frame["rgb"],
            objects=objects,
            robot_state=robot_state,
            esa_label=esa_label,
        )
        print(f"[datagen] saved episode {generated} (target={objects[0]['object_id']})")
        generated += 1

    env.close()
    simulation_app.close()
    print(f"[datagen] done. {generated} episodes -> {output_root}")


# ---------------------------------------------------------------------------
# 구현부 (smoke_test_isaac_camera.py에서 검증된 API 사용)
# ---------------------------------------------------------------------------


def _read_camera_frame(env) -> dict:
    import numpy as np

    camera = env.unwrapped.scene["esa_camera"]
    output = camera.data.output
    info = camera.data.info[0]["instance_segmentation_fast"]

    rgb = output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
    depth = output["distance_to_image_plane"][0].cpu().numpy().squeeze(-1).astype(np.float32)
    seg = output["instance_segmentation_fast"][0].cpu().numpy().squeeze(-1).astype(np.int32)

    # idToLabels: {id(int or str): prim_path or class name}. key 타입이 str일 수 있어 정규화.
    id_to_labels = {int(k): v for k, v in info["idToLabels"].items()}

    return {"rgb": rgb, "depth": depth, "seg": seg, "id_to_labels": id_to_labels}


def _extract_objects(env, frame: dict, object_class: str) -> list[dict]:
    """instance segmentation + depth + sim ground-truth pose로 object record를 만든다.

    target 물체는 idToLabels에서 라벨이 "/Object"로 끝나는(=scene.object) instance id로 식별한다.
    center_3d는 시뮬레이터 ground truth(root_pos_w)를 robot base 기준으로 변환해 사용한다
    (depth 재투영보다 정확). size는 depth mask의 3D extent로 근사한다.
    """

    import numpy as np

    from sim.esa_label_utils import depth_to_point_cloud

    seg = frame["seg"]
    depth = frame["depth"]
    id_to_labels = frame["id_to_labels"]
    intrinsics = camera_intrinsics_from_sensor(env.unwrapped.scene["esa_camera"])

    # 대상 물체 instance id 찾기 (라벨이 "/Object"로 끝남)
    target_seg_id = None
    for seg_id, label in id_to_labels.items():
        if str(label).rstrip("/").endswith("/Object"):
            target_seg_id = seg_id
            break
    if target_seg_id is None or target_seg_id not in np.unique(seg):
        return []

    mask = (seg == target_seg_id).astype(np.uint8) * 255
    if mask.sum() == 0:
        return []

    # size 근사: mask 영역 point cloud의 axis-aligned extent
    pts = depth_to_point_cloud(depth, mask, intrinsics)
    if pts.shape[0] < 5:
        return []
    size_xyz = (pts.max(axis=0) - pts.min(axis=0)).tolist()

    # center_3d: 시뮬레이터 ground truth (robot base 기준)
    scene = env.unwrapped.scene
    obj_pos_w = scene["object"].data.root_pos_w[0].cpu().numpy()
    robot_base_w = scene["robot"].data.root_pos_w[0].cpu().numpy()
    center_3d = (obj_pos_w - robot_base_w).tolist()

    # configs/dataset.yaml category_vocabulary: 1=apple, 2=basket, 3=cup, 4=block.
    # cube는 block(단단함)이므로 4 -> force_strategy_from_material이 rigid_moderate_force를 준다.
    category_map = {"apple": 1, "basket": 2, "cup": 3, "block": 4, "cube": 4}
    category_id = category_map.get(object_class, 4)

    return [
        {
            "object_id": f"{object_class}_1",
            "category_id": category_id,
            "mask": mask,
            "center_3d": center_3d,
            "size_xyz": size_xyz,
        }
    ]


def _read_robot_state(env) -> dict:
    """configs/dataset.yaml의 robot_state_fields 순서에 맞는 dict 반환.

    Franka는 7 arm joint + 2 finger. 여기서는 앞 6개 arm joint + gripper_width로 압축한다
    (toy/데이터셋 스키마와 동일한 7개 필드).
    """

    scene = env.unwrapped.scene
    joint_pos = scene["robot"].data.joint_pos[0].cpu().numpy()

    # 마지막 2개 finger joint의 합을 gripper_width로 사용
    gripper_width = float(joint_pos[-2] + joint_pos[-1]) if joint_pos.shape[0] >= 2 else 0.0

    state = {f"joint_{i + 1}": float(joint_pos[i]) for i in range(min(6, joint_pos.shape[0]))}
    # 관절이 6개 미만이면 0으로 패딩 (스키마 필드 수 유지)
    for i in range(joint_pos.shape[0], 6):
        state[f"joint_{i + 1}"] = 0.0
    state["gripper_width"] = gripper_width
    return state


def _build_esa_label(objects: list[dict], object_class: str, instruction: str) -> dict:
    """자동 추출 가능한 필드로 esa_label.json dict를 조립한다 (03.2.md 16절).

    정적 grounding 데이터이므로:
      - target/action/effect/contact: gold (물체가 무엇이고 grasp 대상임은 확실)
      - approach: top-down 휴리스틱 -> available_labels.geometry=false (품질 낮음 명시)
      - success predicate: grasp_and_lift의 표준 조건
      - force: cube(단단함) prior
    """

    from sim.esa_label_utils import force_strategy_from_material

    target_id = objects[0]["object_id"]
    return {
        "instruction": instruction,
        "action_type": "grasp_and_lift",
        "target_object_id": target_id,
        "functional_region": {"semantic_part": "top_surface"},
        "desired_effect": {"predicate": "held_by", "object": "gripper_1"},
        "contact": {"mode": "bilateral"},
        "approach": {
            "direction_object_frame": [0.0, 0.0, -1.0],  # top-down 휴리스틱
            "precontact_distance_m": 0.08,
            "orientation_6d": [1, 0, 0, 0, 1, 0],
        },
        "force": {"objective": force_strategy_from_material(objects[0]["category_id"])},
        "success_predicates": ["object_follows_gripper", "lift_height_above_threshold"],
        "failure_predicates": ["object_dropped"],
        "recovery": {"default": "open_and_regrasp"},
        "available_labels": {
            "target": True,
            "action": True,
            "part": True,
            "effect_predicate": True,
            "effect_object": False,  # gripper_1은 scene object가 아님
            "contact": True,
            "force": True,
            "recovery": True,
            "geometry": False,  # top-down 휴리스틱이라 학습에서 제외 (정책 붙이면 True로)
            "predicates": True,
        },
    }


# 모듈 상단에서 참조하는 헬퍼를 함수 내부 import로 쓰기 위해 재노출
from sim.esa_camera_cfg import camera_intrinsics_from_sensor  # noqa: E402


if __name__ == "__main__":
    main()
