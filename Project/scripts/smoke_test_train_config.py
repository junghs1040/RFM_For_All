"""configs/*.yaml -> CachedEsaDataset -> DataLoader -> run_training_step 전체 배선 검증.

smoke_test_pipeline.py는 esa_raw_collate_fn/모델 구성을 직접 하드코딩해서 테스트했지만,
이 스크립트는 실제 운영 스크립트(train_esa.py)가 쓰는 것과 동일한 경로
(configs/*.yaml -> CachedEsaDataset -> feature_cache 포맷)를 그대로 사용해서
설정 파일 키 이름 불일치 같은 배선 문제를 잡아낸다.

Qwen 모델은 다운로드하지 않고, feature_cache.cache_key()와 동일한 파일명 규칙으로
가짜 .pt 캐시를 직접 만들어 넣는다.

실행:
    python scripts/smoke_test_train_config.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from data.esa_dataset import EsaEpisodeDataset
from data.feature_cache import cache_key
from esa.ontology import DEFAULT_PART_VOCABULARY
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.object_encoder import ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder
from models.training_step import run_training_step
from scripts.make_toy_dataset import ROBOT_STATE_FIELDS, generate_toy_dataset
from scripts.train_esa import build_dataloader

GRID_H, GRID_W = 4, 4
N_TEXT_TOKENS = 6


def main() -> None:
    with open("configs/model.yaml", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    with open("configs/train.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    train_cfg["batch_size"] = 4
    train_cfg["num_workers"] = 0

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        dataset_root = generate_toy_dataset(tmp / "dataset", num_episodes=8)
        cache_dir = tmp / "feature_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        vlm_dim = model_cfg["vlm_hidden_dim"]
        min_px = model_cfg["backbone"]["min_pixels"]
        max_px = model_cfg["backbone"]["max_pixels"]

        episode_dataset = EsaEpisodeDataset(dataset_root, ROBOT_STATE_FIELDS)
        for i in range(len(episode_dataset)):
            sample = episode_dataset[i]
            n_vision = GRID_H * GRID_W
            n_total = n_vision + N_TEXT_TOKENS
            image_token_mask = torch.zeros(n_total, dtype=torch.bool)
            image_token_mask[:n_vision] = True
            torch.save(
                {
                    "episode_id": sample.episode_id,
                    "hidden_states": torch.randn(n_total, vlm_dim),
                    "attention_mask": torch.ones(n_total, dtype=torch.long),
                    "image_token_mask": image_token_mask,
                    "image_grid_hw": [(GRID_H, GRID_W)],
                },
                cache_dir / f"{cache_key(sample.episode_id, min_px, max_px)}.pt",
            )

        dataset_cfg = {
            "dataset_root": str(dataset_root),
            "cache_dir": str(cache_dir),
            "robot_state_fields": ROBOT_STATE_FIELDS,
        }

        loader = build_dataloader(dataset_cfg, model_cfg, train_cfg)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        object_cfg = model_cfg["object_encoder"]
        robot_cfg = model_cfg["robot_encoder"]
        decoder_cfg_raw = model_cfg["esa_decoder"]

        object_encoder = ObjectTokenEncoder(
            vlm_patch_dim=vlm_dim,
            hidden_dim=object_cfg["hidden_dim"],
            num_categories=object_cfg["num_categories"],
            category_embed_dim=object_cfg["category_embed_dim"],
        ).to(device)
        robot_encoder = RobotStateEncoder(
            state_dim=len(ROBOT_STATE_FIELDS), hidden_dim=robot_cfg["hidden_dim"]
        ).to(device)
        decoder_cfg = ESADecoderConfig(
            vlm_dim=vlm_dim,
            object_dim=object_cfg["hidden_dim"],
            robot_dim=robot_cfg["hidden_dim"],
            hidden_dim=decoder_cfg_raw["hidden_dim"],
            num_layers=decoder_cfg_raw["num_layers"],
            num_heads=decoder_cfg_raw["num_heads"],
            dropout=decoder_cfg_raw["dropout"],
            num_parts=len(DEFAULT_PART_VOCABULARY),
        )
        decoder = ESADecoder(decoder_cfg).to(device)

        batch = next(iter(loader))
        _, _, loss, logs = run_training_step(
            batch, object_encoder, robot_encoder, decoder, DEFAULT_PART_VOCABULARY, device
        )
        loss.backward()
        print("logs:", logs)
        print("\nTRAIN CONFIG WIRING OK")


if __name__ == "__main__":
    main()
