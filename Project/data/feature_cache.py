"""Frozen VLM feature caching (Document 03.2.md 9.1절).

RTX 3070(8GB)에서 매 학습 step마다 Qwen2.5-VL-3B forward를 다시 돌리는 것은 낭비다.
이미지+명령은 학습 중 바뀌지 않으므로, 한 번만 backbone을 통과시켜 hidden state를
디스크에 저장해두고 ESA decoder는 이 캐시만 반복해서 읽는다.

주의(문서에도 명시된 트레이드오프):
- 카메라 augmentation을 매 epoch 다르게 주고 싶다면 이 캐시 전략과는 안 맞는다.
  augmentation이 필요하면 일부 batch는 원본 이미지로 on-the-fly encode하거나,
  augmentation 종류별로 여러 번 캐싱해야 한다.
- backbone을 교체하거나 min_pixels/max_pixels를 바꾸면 캐시를 반드시 다시 만들어야 한다.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from data.esa_dataset import EsaEpisodeDataset
from models.qwen_backbone import QwenVLBackbone


def cache_key(episode_id: str, min_pixels: int, max_pixels: int) -> str:
    raw = f"{episode_id}|{min_pixels}|{max_pixels}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def build_feature_cache(
    dataset: EsaEpisodeDataset,
    backbone: QwenVLBackbone,
    cache_dir: str | Path,
    overwrite: bool = False,
) -> None:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    for i in range(len(dataset)):
        sample = dataset[i]
        key = cache_key(sample.episode_id, backbone.min_pixels, backbone.max_pixels)
        out_path = cache_dir / f"{key}.pt"

        if out_path.exists() and not overwrite:
            continue

        features = backbone.encode(sample.image, sample.instruction)
        # encode()는 processor 관례상 배치 차원(1)을 갖고 있으므로, 캐시에는
        # sample 단위(2D/1D) 텐서로 squeeze해서 저장한다 -- 이후 모든 소비자
        # (collate.py, training_step.py)는 "sample 하나 = 배치 없는 텐서"를 가정한다.
        torch.save(
            {
                "episode_id": sample.episode_id,
                "hidden_states": features.hidden_states[0].cpu(),
                "attention_mask": (
                    features.attention_mask[0].cpu() if features.attention_mask is not None else None
                ),
                "image_token_mask": features.image_token_mask[0].cpu(),
                "image_grid_hw": features.image_grid_hw,
            },
            out_path,
        )
        print(f"[{i + 1}/{len(dataset)}] cached {sample.episode_id} -> {out_path.name}")


def load_cached_features(
    cache_dir: str | Path, episode_id: str, min_pixels: int, max_pixels: int
) -> dict:
    cache_dir = Path(cache_dir)
    key = cache_key(episode_id, min_pixels, max_pixels)
    path = cache_dir / f"{key}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 가 없습니다. scripts/cache_vlm_features.py를 먼저 실행하세요."
        )
    return torch.load(path, map_location="cpu")
