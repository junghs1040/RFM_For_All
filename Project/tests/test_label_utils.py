"""sim/esa_label_utils.py 단위 테스트 (Isaac Sim 불필요).

특히 write_episode -> EsaEpisodeDataset 라운드트립을 검증해서,
데이터 생성 스크립트가 만든 디스크 포맷을 학습 로더가 실제로 읽을 수 있음을 보장한다.
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from data.esa_dataset import EsaEpisodeDataset
from scripts.make_toy_dataset import ROBOT_STATE_FIELDS
from sim.esa_label_utils import (
    approach_direction_from_trajectory,
    contact_mode_from_gripper,
    depth_to_point_cloud,
    force_strategy_from_material,
    write_episode,
)


def test_approach_direction_is_unit_vector():
    positions = [np.array([0.5, 0.0, 0.9]), np.array([0.45, 0.0, 0.8]), np.array([0.4, 0.0, 0.7])]
    direction = approach_direction_from_trajectory(positions, contact_window=2)
    assert len(direction) == 3
    assert abs(np.linalg.norm(direction) - 1.0) < 1e-6


def test_approach_direction_handles_degenerate_input():
    assert approach_direction_from_trajectory([]) == [-1.0, 0.0, 0.0]
    same = [np.array([0.4, 0.0, 0.7]), np.array([0.4, 0.0, 0.7])]
    assert approach_direction_from_trajectory(same) == [-1.0, 0.0, 0.0]


def test_contact_mode_mapping():
    assert contact_mode_from_gripper(both_fingers_touching=True) == "bilateral"
    assert contact_mode_from_gripper(both_fingers_touching=False) == "non_contact"


def test_force_strategy_prior():
    assert force_strategy_from_material(1) == "minimum_stable_force"  # apple (fragile)
    assert force_strategy_from_material(4) == "rigid_moderate_force"  # block


def test_depth_to_point_cloud_center_pixel():
    depth = np.zeros((10, 10), dtype=np.float32)
    depth[5, 5] = 2.0
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[5, 5] = 255
    intrinsics = {"fx": 100.0, "fy": 100.0, "cx": 5.0, "cy": 5.0}

    pts = depth_to_point_cloud(depth, mask, intrinsics)
    assert pts.shape == (1, 3)
    # 주점(cx,cy)에 정확히 있는 픽셀이므로 X_c=Y_c=0, Z_c=2.0
    assert np.allclose(pts[0], [0.0, 0.0, 2.0])


def test_write_episode_roundtrip_with_dataset():
    with tempfile.TemporaryDirectory() as tmp:
        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 255

        objects = [
            {
                "object_id": "apple_1",
                "category_id": 1,
                "mask": mask,
                "center_3d": (0.4, -0.1, 0.7),
                "size_xyz": (0.07, 0.07, 0.07),
            }
        ]
        robot_state = {k: 0.1 for k in ROBOT_STATE_FIELDS}
        esa_label = {
            "action_type": "grasp_and_lift",
            "target_object_id": "apple_1",
            "functional_region": {"semantic_part": "lateral_surface"},
            "desired_effect": {"predicate": "held_by", "object": "gripper_1"},
            "contact": {"mode": "bilateral"},
            "approach": {
                "direction_object_frame": [-1.0, 0.0, 0.0],
                "precontact_distance_m": 0.08,
                "orientation_6d": [1, 0, 0, 0, 1, 0],
            },
            "force": {"objective": "minimum_stable_force"},
            "success_predicates": ["object_follows_gripper"],
            "recovery": {"default": "increase_force"},
        }

        depth = np.ones((32, 32), dtype=np.float32)
        camera = {
            "intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 16.0, "cy": 16.0},
            "camera_to_output": np.eye(4).tolist(),
            "output_frame": "robot_base",
        }
        objects[0].update(
            {
                "coordinate_frame": "robot_base",
                "position_uncertainty": 0.004,
                "depth_valid_ratio": 0.95,
                "geometry_confidence": 0.9,
                "point_cloud": np.array([[0.4, -0.1, 0.7]], dtype=np.float32),
            }
        )

        write_episode(tmp, 0, rgb, objects, robot_state, esa_label, depth=depth, camera=camera)

        dataset = EsaEpisodeDataset(tmp, ROBOT_STATE_FIELDS)
        assert len(dataset) == 1
        sample = dataset[0]
        assert sample.episode_id == "ep_0000"
        assert len(sample.objects) == 1
        assert sample.objects[0].object_id == "apple_1"
        assert sample.objects[0].mask.shape == (32, 32)
        assert sample.objects[0].coordinate_frame == "robot_base"
        assert sample.objects[0].geometry_confidence == 0.9
        assert sample.objects[0].point_cloud.shape == (1, 3)
        assert sample.depth.shape == (32, 32)
        assert sample.camera["output_frame"] == "robot_base"
        assert sample.esa_label["target_object_id"] == "apple_1"
        assert sample.robot_state.shape == (len(ROBOT_STATE_FIELDS),)
