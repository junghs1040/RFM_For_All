"""Dataset -> collate -> ESA decoder -> loss 전체 파이프라인 smoke test.

Qwen2.5-VL을 다운로드하지 않기 위해, VLM hidden state 자리에는 무작위 텐서를 사용한다
(실제 backbone 연동은 scripts/cache_vlm_features.py + scripts/train_esa.py에서 검증).
이 스크립트는:
  1) toy dataset을 생성하고
  2) EsaEpisodeDataset으로 실제 디스크 포맷(rgb/mask/json)을 읽고
  3) 가짜 VLM feature를 붙여서 batch를 만들고
  4) ESADecoder를 몇 step 학습시켜 loss가 실제로 내려가는지까지 확인한다.

실행:
    python scripts/smoke_test_pipeline.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader

from data.collate import BatchedRawInputs, esa_raw_collate_fn
from data.esa_dataset import EsaEpisodeDataset
from esa.ontology import DEFAULT_PART_VOCABULARY
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.object_encoder import ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder
from models.training_step import run_training_step
from scripts.make_toy_dataset import ROBOT_STATE_FIELDS, generate_toy_dataset

FAKE_VLM_DIM = 256  # 실제 Qwen2.5-VL-3B의 2048보다 작게 잡아 smoke test를 빠르게 한다
GRID_H, GRID_W = 4, 4
N_TEXT_TOKENS = 6


def fake_encode(seed: int) -> dict:
    """실제 QwenVLBackbone.encode()가 반환할 법한 shape의 무작위 텐서를 만든다."""

    g = torch.Generator().manual_seed(seed)
    n_vision = GRID_H * GRID_W
    n_total = n_vision + N_TEXT_TOKENS
    hidden_states = torch.randn(n_total, FAKE_VLM_DIM, generator=g)
    image_token_mask = torch.zeros(n_total, dtype=torch.bool)
    image_token_mask[:n_vision] = True  # 앞쪽 n_vision개를 vision patch라고 가정
    return {
        "hidden_states": hidden_states,
        "image_token_mask": image_token_mask,
        "image_grid_hw": [(GRID_H, GRID_W)],
    }


def build_fake_cached_sample(raw_sample, seed: int) -> dict:
    fake = fake_encode(seed)
    return {
        "episode_id": raw_sample.episode_id,
        "hidden_states": fake["hidden_states"],
        "image_token_mask": fake["image_token_mask"],
        "image_grid_hw": fake["image_grid_hw"],
        "objects": raw_sample.objects,
        "robot_state": raw_sample.robot_state,
        "esa_label": raw_sample.esa_label,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    with tempfile.TemporaryDirectory() as tmp:
        dataset_root = generate_toy_dataset(tmp, num_episodes=8)
        episode_dataset = EsaEpisodeDataset(dataset_root, ROBOT_STATE_FIELDS)

        cached_samples = [
            build_fake_cached_sample(episode_dataset[i], seed=i) for i in range(len(episode_dataset))
        ]

        loader = DataLoader(cached_samples, batch_size=4, shuffle=True, collate_fn=esa_raw_collate_fn)

        hidden_dim = 64
        object_encoder = ObjectTokenEncoder(vlm_patch_dim=FAKE_VLM_DIM, hidden_dim=hidden_dim).to(device)
        robot_encoder = RobotStateEncoder(
            state_dim=len(ROBOT_STATE_FIELDS), hidden_dim=hidden_dim
        ).to(device)
        cfg = ESADecoderConfig(
            vlm_dim=FAKE_VLM_DIM,
            object_dim=hidden_dim,
            robot_dim=hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=4,
            num_parts=len(DEFAULT_PART_VOCABULARY),
        )
        decoder = ESADecoder(cfg).to(device)

        params = (
            list(object_encoder.parameters())
            + list(robot_encoder.parameters())
            + list(decoder.parameters())
        )
        optimizer = torch.optim.AdamW(params, lr=1e-3)

        print("\n[training loop - toy overfit check]")
        losses = []
        for step in range(15):
            for batch in loader:
                batch: BatchedRawInputs
                optimizer.zero_grad()
                _, _, loss, logs = run_training_step(
                    batch, object_encoder, robot_encoder, decoder, DEFAULT_PART_VOCABULARY, device
                )
                loss.backward()
                optimizer.step()
                losses.append(logs["total"])
            print(f"step {step:02d}  loss={losses[-1]:.4f}")

        assert losses[-1] < losses[0], "loss가 줄어들지 않았습니다 (파이프라인 버그 가능성)"
        print(f"\nloss {losses[0]:.4f} -> {losses[-1]:.4f} (감소 확인됨)")
        print("\nPIPELINE SMOKE TEST OK")


if __name__ == "__main__":
    main()
