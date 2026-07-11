"""아주 작은 toy ESA 데이터셋을 디스크에 생성한다 (파이프라인 검증/개발용).

실제 Isaac Lab이나 로봇 없이도 esa_dataset.py / collate.py / training_step.py가
디스크 포맷을 올바르게 읽고 batch를 조립하는지 확인하기 위한 용도다.
사과 파지(grasp_and_lift) task를 흉내 낸 raw RGB + 사각형 mask + 손으로 채운 ESA label을 만든다.

실행:
    python scripts/make_toy_dataset.py --root /path/to/toy_dataset --num-episodes 8
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROBOT_STATE_FIELDS = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper_width",
]


def _make_rgb(size: int = 224) -> Image.Image:
    img = Image.new("RGB", (size, size), color=(180, 180, 180))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 140, 90, 200], fill=(150, 20, 20))  # apple_1 (red)
    draw.rectangle([120, 140, 190, 200], fill=(30, 140, 30))  # apple_2 (green)
    draw.rectangle([90, 20, 190, 90], fill=(90, 60, 30))  # basket_1
    return img


def _make_mask(size: int, box: tuple[int, int, int, int]) -> Image.Image:
    mask = Image.new("L", (size, size), color=0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(box, fill=255)
    return mask


def generate_toy_dataset(root: str | Path, num_episodes: int = 8, size: int = 224) -> Path:
    root = Path(root)
    episodes_dir = root / "episodes"
    episodes_dir.mkdir(parents=True, exist_ok=True)

    instructions = [
        "앞에 있는 빨간 사과를 집어라",
        "초록 사과를 바구니에 넣어라",
        "빨간 사과를 옆으로 밀어라",
    ]

    for i in range(num_episodes):
        ep_id = f"ep_{i:04d}"
        ep_dir = episodes_dir / ep_id
        (ep_dir / "masks").mkdir(parents=True, exist_ok=True)

        img = _make_rgb(size)
        img.save(ep_dir / "rgb.png")

        instruction = random.choice(instructions)
        (ep_dir / "instruction.txt").write_text(instruction, encoding="utf-8")

        robot_state = {
            "joint_1": random.uniform(-1, 1),
            "joint_2": random.uniform(-1, 1),
            "joint_3": random.uniform(-1, 1),
            "joint_4": random.uniform(-1, 1),
            "joint_5": random.uniform(-1, 1),
            "joint_6": random.uniform(-1, 1),
            "gripper_width": random.uniform(0.0, 0.08),
        }
        with open(ep_dir / "robot_state.json", "w", encoding="utf-8") as f:
            json.dump(robot_state, f, ensure_ascii=False, indent=2)

        boxes = {
            "apple_1": (20, 140, 90, 200),
            "apple_2": (120, 140, 190, 200),
            "basket_1": (90, 20, 190, 90),
        }
        objects = []
        for object_id, (name, box) in zip(["apple_1", "apple_2", "basket_1"], boxes.items()):
            mask_img = _make_mask(size, box)
            mask_path = f"masks/{object_id}.png"
            mask_img.save(ep_dir / mask_path)
            cx = (box[0] + box[2]) / 2 / size
            cy = (box[1] + box[3]) / 2 / size
            objects.append(
                {
                    "object_id": object_id,
                    "category_id": 1 if "apple" in object_id else 2,
                    "mask_path": mask_path,
                    "center_3d": [cx, cy, 0.7],
                    "size_xyz": [0.07, 0.07, 0.07],
                }
            )
        with open(ep_dir / "objects.json", "w", encoding="utf-8") as f:
            json.dump(objects, f, ensure_ascii=False, indent=2)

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
            "success_predicates": ["object_follows_gripper", "bilateral_contact"],
            "failure_predicates": ["persistent_slip"],
            "recovery": {"default": "increase_force"},
            "available_labels": {
                "target": True,
                "action": True,
                "part": True,
                "effect_predicate": True,
                "effect_object": False,  # gripper_1은 scene object가 아니라서 pointer 대상에서 제외하는 예시
                "contact": True,
                "force": True,
                "recovery": True,
                "geometry": True,
                "predicates": True,
            },
        }
        with open(ep_dir / "esa_label.json", "w", encoding="utf-8") as f:
            json.dump(esa_label, f, ensure_ascii=False, indent=2)

    print(f"generated {num_episodes} toy episodes at {episodes_dir}")
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--num-episodes", type=int, default=8)
    args = parser.parse_args()
    generate_toy_dataset(args.root, args.num_episodes)
