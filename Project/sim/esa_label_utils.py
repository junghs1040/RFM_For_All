"""ESA label 자동 추출 유틸 (Document 03.2.md 16절).

시뮬레이터에 의존하지 않는 순수 함수만 모아둔다. 따라서 Isaac Sim 없이도
tests/test_label_utils.py로 단위 테스트할 수 있다. isaac_esa_datagen.py의
시뮬레이터 루프가 이 함수들을 호출한다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image


def approach_direction_from_trajectory(
    ee_positions: list[np.ndarray], contact_window: int = 10
) -> list[float]:
    """접촉 직전 end-effector 궤적으로 접근 방향 단위벡터를 계산한다 (03.2.md 16.3절).

        a = (p_contact - p_pre) / ||p_contact - p_pre||

    ee_positions: 시간순 3D 위치 리스트. 마지막 위치를 p_contact,
    contact_window step 이전을 p_pre로 본다.
    """

    if len(ee_positions) < 2:
        return [-1.0, 0.0, 0.0]  # 기본값: 수평 -x 접근

    p_contact = np.asarray(ee_positions[-1], dtype=np.float64)
    pre_idx = max(0, len(ee_positions) - 1 - contact_window)
    p_pre = np.asarray(ee_positions[pre_idx], dtype=np.float64)

    delta = p_contact - p_pre
    norm = np.linalg.norm(delta)
    if norm < 1e-6:
        return [-1.0, 0.0, 0.0]
    return (delta / norm).tolist()


def contact_mode_from_gripper(env=None, both_fingers_touching: bool = True) -> str:
    """gripper 접촉 상태에서 contact mode를 유도한다 (03.2.md 16.6절).

    MVP에서는 양쪽 손가락 동시 접촉 -> bilateral 로 단순화.
    실제로는 env의 contact sensor / fingertip force를 읽어 판정한다.
    반환값은 esa/ontology.py ContactMode의 소문자 name.
    """

    return "bilateral" if both_fingers_touching else "non_contact"


def force_strategy_from_material(category_id: int) -> str:
    """object category prior 기반 weak force label (03.2.md 16.8절).

    ⚠️ 문서 경고대로, 이미지/category만으로 정확한 force '값'을 만들면 안 된다.
    여기서는 전략 class만 반환하고, 실제 수치는 sensor data가 있을 때만 학습한다.
    """

    fragile_categories = {1, 3}  # apple, cup 등 (configs/dataset.yaml category_vocabulary 참고)
    return "minimum_stable_force" if category_id in fragile_categories else "rigid_moderate_force"


def depth_to_point_cloud(
    depth: np.ndarray, mask: np.ndarray, intrinsics: dict
) -> np.ndarray:
    """object mask 영역의 depth를 카메라 좌표계 3D 점들로 변환한다 (03.2.md 4 Geometry).

        X_c = (u - cx) * Z / fx
        Y_c = (v - cy) * Z / fy
        Z_c = depth

    intrinsics: {"fx", "fy", "cx", "cy"}. 반환: [M, 3] (카메라 좌표).
    """

    # Backward-compatible wrapper. New code should use perception.rgbd_geometry,
    # which also reports valid-depth ratio and supports calibrated transforms.
    from perception.rgbd_geometry import depth_to_point_cloud as _depth_to_point_cloud

    points, _ = _depth_to_point_cloud(depth, mask, intrinsics)
    return points


def write_episode(
    output_root: str | Path,
    episode_idx: int,
    rgb: np.ndarray,
    objects: list[dict],
    robot_state: dict,
    esa_label: dict,
    *,
    depth: np.ndarray | None = None,
    camera: dict | None = None,
) -> Path:
    """data/esa_dataset.py가 읽는 디스크 포맷으로 한 에피소드를 저장한다.

    objects[i]["mask"]는 np.uint8 [H, W] (0/255)로 들어온다고 가정하고 PNG로 떨군다.
    objects.json에는 mask_path만 남긴다.
    """

    output_root = Path(output_root)
    ep_dir = output_root / "episodes" / f"ep_{episode_idx:04d}"
    (ep_dir / "masks").mkdir(parents=True, exist_ok=True)

    Image.fromarray(rgb).save(ep_dir / "rgb.png")
    if depth is not None:
        depth = np.asarray(depth, dtype=np.float32)
        if depth.shape != rgb.shape[:2]:
            raise ValueError(f"depth shape {depth.shape} must match RGB shape {rgb.shape[:2]}")
        np.save(ep_dir / "depth.npy", depth)
    if camera is not None:
        (ep_dir / "camera.json").write_text(
            json.dumps(camera, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (ep_dir / "instruction.txt").write_text(
        esa_label.get("instruction", "target object를 집어라"), encoding="utf-8"
    )

    objects_json = []
    for obj in objects:
        mask_path = f"masks/{obj['object_id']}.png"
        Image.fromarray(obj["mask"]).save(ep_dir / mask_path)
        object_json = {
                "object_id": obj["object_id"],
                "category_id": obj["category_id"],
                "mask_path": mask_path,
                "center_3d": list(obj["center_3d"]),
                "size_xyz": list(obj["size_xyz"]),
                "coordinate_frame": obj.get("coordinate_frame", "robot_base"),
                "position_uncertainty": float(obj.get("position_uncertainty", 0.0)),
                "depth_valid_ratio": float(obj.get("depth_valid_ratio", 1.0)),
                "visibility": float(obj.get("visibility", 1.0)),
                "geometry_confidence": float(obj.get("geometry_confidence", 1.0)),
            }
        if obj.get("point_cloud") is not None:
            point_cloud_path = f"point_clouds/{obj['object_id']}.npy"
            (ep_dir / "point_clouds").mkdir(exist_ok=True)
            np.save(ep_dir / point_cloud_path, np.asarray(obj["point_cloud"], dtype=np.float32))
            object_json["point_cloud_path"] = point_cloud_path
        if obj.get("reachability") is not None:
            object_json["reachability"] = obj["reachability"]
        objects_json.append(object_json)

    with open(ep_dir / "objects.json", "w", encoding="utf-8") as f:
        json.dump(objects_json, f, ensure_ascii=False, indent=2)
    with open(ep_dir / "robot_state.json", "w", encoding="utf-8") as f:
        json.dump(robot_state, f, ensure_ascii=False, indent=2)
    with open(ep_dir / "esa_label.json", "w", encoding="utf-8") as f:
        json.dump(esa_label, f, ensure_ascii=False, indent=2)

    return ep_dir
