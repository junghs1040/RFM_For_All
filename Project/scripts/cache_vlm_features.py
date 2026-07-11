"""Qwen2.5-VL-3B로 dataset의 모든 episode를 한 번씩 forward해서 hidden state를 캐싱한다.

Document 03.2.md 9.1절의 "Frozen VLM + Feature Cache" 전략.
RTX 3070 8GB에서 이 스크립트를 1회 실행해두면, train_esa.py는 Qwen 모델을
아예 메모리에 올리지 않고 ESA decoder만 반복 학습할 수 있다.

실행:
    python scripts/cache_vlm_features.py --config configs/dataset.yaml --model-config configs/model.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from data.esa_dataset import EsaEpisodeDataset
from data.feature_cache import build_feature_cache
from models.qwen_backbone import QwenVLBackbone


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/dataset.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        dataset_cfg = yaml.safe_load(f)
    with open(args.model_config, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    dataset = EsaEpisodeDataset(dataset_cfg["dataset_root"], dataset_cfg["robot_state_fields"])
    print(f"{len(dataset)} episodes found in {dataset_cfg['dataset_root']}")

    backbone_cfg = model_cfg["backbone"]
    backbone = QwenVLBackbone(
        model_id=backbone_cfg["model_id"],
        load_in_4bit=backbone_cfg["load_in_4bit"],
        min_pixels=backbone_cfg["min_pixels"],
        max_pixels=backbone_cfg["max_pixels"],
        hidden_layer=backbone_cfg["hidden_layer"],
    )

    build_feature_cache(
        dataset, backbone, dataset_cfg["cache_dir"], overwrite=args.overwrite
    )
    print("done.")


if __name__ == "__main__":
    main()
