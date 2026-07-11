"""ESA Decoder 학습 스크립트 (frozen Qwen2.5-VL-3B feature cache 기반).

사전 조건:
    python scripts/cache_vlm_features.py 를 먼저 실행해서 feature_cache/를 채워둘 것.

이 스크립트는 Qwen 모델을 전혀 로드하지 않는다 (VRAM 절약) -- 캐시된 hidden state만 읽어서
ObjectTokenEncoder / RobotStateEncoder / ESADecoder만 학습한다 (03.2.md 1단계: Backbone 완전 고정).

실행:
    python scripts/train_esa.py --dataset-config configs/dataset.yaml \
        --model-config configs/model.yaml --train-config configs/train.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from torch.utils.data import DataLoader

from data.collate import esa_raw_collate_fn
from data.esa_dataset import CachedEsaDataset
from esa.ontology import DEFAULT_PART_VOCABULARY
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.object_encoder import ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder
from models.training_step import run_training_step


def build_dataloader(dataset_cfg: dict, model_cfg: dict, train_cfg: dict) -> DataLoader:
    dataset = CachedEsaDataset(
        dataset_root=dataset_cfg["dataset_root"],
        robot_state_fields=dataset_cfg["robot_state_fields"],
        cache_dir=dataset_cfg["cache_dir"],
        min_pixels=model_cfg["backbone"]["min_pixels"],
        max_pixels=model_cfg["backbone"]["max_pixels"],
    )
    return DataLoader(
        dataset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        collate_fn=esa_raw_collate_fn,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-config", type=str, default="configs/dataset.yaml")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml")
    parser.add_argument("--train-config", type=str, default="configs/train.yaml")
    args = parser.parse_args()

    with open(args.dataset_config, encoding="utf-8") as f:
        dataset_cfg = yaml.safe_load(f)
    with open(args.model_config, encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)
    with open(args.train_config, encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    loader = build_dataloader(dataset_cfg, model_cfg, train_cfg)

    # VLM hidden dim은 실제 backbone config에서 가져와야 하지만, 캐시만 쓰는 이 스크립트는
    # backbone을 로드하지 않으므로 model.yaml에 vlm_hidden_dim을 명시해두는 것을 권장한다.
    # (Qwen2.5-VL-3B의 text hidden size는 2048)
    vlm_dim = model_cfg.get("vlm_hidden_dim", 2048)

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
        state_dim=len(dataset_cfg["robot_state_fields"]),
        hidden_dim=robot_cfg["hidden_dim"],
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

    params = (
        list(object_encoder.parameters())
        + list(robot_encoder.parameters())
        + list(decoder.parameters())
    )
    optimizer = torch.optim.AdamW(params, **train_cfg["optimizer"])

    checkpoint_dir = Path(train_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    grad_accum = train_cfg["gradient_accumulation"]
    global_step = 0
    t0 = time.time()

    for epoch in range(train_cfg["num_epochs"]):
        optimizer.zero_grad()
        for i, batch in enumerate(loader):
            _, _, loss, logs = run_training_step(
                batch, object_encoder, robot_encoder, decoder, DEFAULT_PART_VOCABULARY, device
            )
            (loss / grad_accum).backward()

            if (i + 1) % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(params, train_cfg["max_grad_norm"])
                optimizer.step()
                optimizer.zero_grad()

            global_step += 1
            if global_step % train_cfg["log_every_n_steps"] == 0:
                elapsed = time.time() - t0
                print(
                    f"epoch {epoch:03d} step {global_step:06d} "
                    f"loss={logs['total']:.4f} ({elapsed:.1f}s)"
                )

        if (epoch + 1) % train_cfg["save_every_n_epochs"] == 0:
            ckpt_path = checkpoint_dir / f"esa_decoder_epoch{epoch + 1:03d}.pt"
            torch.save(
                {
                    "object_encoder": object_encoder.state_dict(),
                    "robot_encoder": robot_encoder.state_dict(),
                    "decoder": decoder.state_dict(),
                    "decoder_config": decoder_cfg,
                    "epoch": epoch + 1,
                },
                ckpt_path,
            )
            print(f"saved checkpoint -> {ckpt_path}")

    print("training done.")


if __name__ == "__main__":
    main()
