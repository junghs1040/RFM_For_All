"""ESA 학습용 episode dataset.

Document 03.2.md 11~13절의 sidecar 구조를 MVP 수준으로 단순화한 디스크 포맷:

    dataset_root/
      episodes/
        ep_0001/
          rgb.png
          instruction.txt
          robot_state.json      # {"joint_1": .., ..., "gripper_width": 0.04} (robot_state_fields의 각 key가 scalar)
          objects.json          # [{"object_id", "category_id", "mask_path", "center_3d", "size_xyz"}, ...]
          masks/
            apple_1.png         # 0/255 binary mask, rgb.png와 동일 해상도
          esa_label.json        # 정답 (compile_esa가 만드는 필드의 index/일부 float)

전체 필드가 없는 sample(공개 데이터셋 등, 03.2.md 19절)도 다룰 수 있도록
esa_label.json의 "available_labels" 딕셔너리로 어떤 필드에 label이 있는지 표시한다.
이 dataset은 "raw" 표현만 반환하고, VLM feature는 CachedFeatureDataset(feature_cache.py)이
덧붙인다 -- frozen backbone + feature caching 전략(03.2.md 9.1절)을 그대로 따르기 위함이다.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from models.object_encoder import ObjectRecord


@dataclass
class RawEsaSample:
    episode_id: str
    image: Image.Image
    instruction: str
    robot_state: torch.Tensor
    objects: list[ObjectRecord]
    esa_label: dict
    depth: np.ndarray | None = None
    camera: dict | None = None


ALL_LABEL_FIELDS = [
    "target",
    "action",
    "part",
    "effect_predicate",
    "effect_object",
    "contact",
    "force",
    "recovery",
    "geometry",
    "predicates",
]


class EsaEpisodeDataset(Dataset):
    """디스크의 episodes/ 디렉토리를 읽는 가장 기본적인 Dataset.

    robot_state의 field 순서는 configs/dataset.yaml의 robot_state_fields를 따른다.
    """

    def __init__(self, dataset_root: str | Path, robot_state_fields: list[str]):
        self.root = Path(dataset_root)
        self.episodes_dir = self.root / "episodes"
        if not self.episodes_dir.exists():
            raise FileNotFoundError(f"{self.episodes_dir} 가 없습니다.")

        self.episode_ids = sorted(p.name for p in self.episodes_dir.iterdir() if p.is_dir())
        self.robot_state_fields = robot_state_fields

    def __len__(self) -> int:
        return len(self.episode_ids)

    def _load_objects(self, ep_dir: Path) -> list[ObjectRecord]:
        with open(ep_dir / "objects.json", encoding="utf-8") as f:
            raw_objects = json.load(f)

        objects = []
        for obj in raw_objects:
            mask_path = ep_dir / obj["mask_path"]
            mask_img = Image.open(mask_path).convert("L")
            mask = torch.from_numpy((np.asarray(mask_img) > 127).astype(np.float32))

            point_cloud = None
            if obj.get("point_cloud_path"):
                point_cloud_path = (ep_dir / obj["point_cloud_path"]).resolve()
                if ep_dir.resolve() not in point_cloud_path.parents:
                    raise ValueError(f"point_cloud_path escapes episode directory: {point_cloud_path}")
                point_cloud = torch.from_numpy(np.load(point_cloud_path).astype(np.float32))

            objects.append(
                ObjectRecord(
                    object_id=obj["object_id"],
                    category_id=obj["category_id"],
                    mask=mask,
                    center_3d=tuple(obj["center_3d"]),
                    size_xyz=tuple(obj["size_xyz"]),
                    coordinate_frame=obj.get("coordinate_frame", "robot_base"),
                    position_uncertainty=float(obj.get("position_uncertainty", 0.0)),
                    depth_valid_ratio=float(obj.get("depth_valid_ratio", 1.0)),
                    visibility=float(obj.get("visibility", 1.0)),
                    geometry_confidence=float(obj.get("geometry_confidence", 1.0)),
                    point_cloud=point_cloud,
                )
            )
        return objects

    def __getitem__(self, index: int) -> RawEsaSample:
        episode_id = self.episode_ids[index]
        ep_dir = self.episodes_dir / episode_id

        image = Image.open(ep_dir / "rgb.png").convert("RGB")
        instruction = (ep_dir / "instruction.txt").read_text(encoding="utf-8").strip()

        with open(ep_dir / "robot_state.json", encoding="utf-8") as f:
            robot_state_raw = json.load(f)
        robot_state = torch.tensor(
            [float(robot_state_raw[k]) for k in self.robot_state_fields], dtype=torch.float32
        )

        objects = self._load_objects(ep_dir)

        with open(ep_dir / "esa_label.json", encoding="utf-8") as f:
            esa_label = json.load(f)

        depth_path = ep_dir / "depth.npy"
        depth = np.load(depth_path).astype(np.float32) if depth_path.exists() else None
        camera_path = ep_dir / "camera.json"
        camera = json.loads(camera_path.read_text(encoding="utf-8")) if camera_path.exists() else None

        return RawEsaSample(
            episode_id=episode_id,
            image=image,
            instruction=instruction,
            robot_state=robot_state,
            objects=objects,
            esa_label=esa_label,
            depth=depth,
            camera=camera,
        )


class CachedEsaDataset(Dataset):
    """EsaEpisodeDataset(원본 메타) + feature_cache(VLM hidden state)를 합쳐서 반환.

    scripts/cache_vlm_features.py로 캐시를 먼저 만든 뒤 학습(train_esa.py)에서 사용한다.
    __getitem__의 반환값은 data/collate.py의 esa_raw_collate_fn이 기대하는 dict 형태다.
    """

    def __init__(
        self,
        dataset_root: str | Path,
        robot_state_fields: list[str],
        cache_dir: str | Path,
        min_pixels: int,
        max_pixels: int,
    ) -> None:
        self.episode_dataset = EsaEpisodeDataset(dataset_root, robot_state_fields)
        self.cache_dir = Path(cache_dir)
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels

    def __len__(self) -> int:
        return len(self.episode_dataset)

    def __getitem__(self, index: int) -> dict:
        from data.feature_cache import load_cached_features

        sample = self.episode_dataset[index]
        cached = load_cached_features(
            self.cache_dir, sample.episode_id, self.min_pixels, self.max_pixels
        )
        return {
            "episode_id": sample.episode_id,
            "hidden_states": cached["hidden_states"],
            "image_token_mask": cached["image_token_mask"],
            "image_grid_hw": cached["image_grid_hw"],
            "objects": sample.objects,
            "robot_state": sample.robot_state,
            "esa_label": sample.esa_label,
        }
