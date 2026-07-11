"""ESA Decoder + Object/Robot encoder + loss + schema 조립까지의 end-to-end smoke test.

Qwen2.5-VL을 다운로드하지 않고, VLM hidden state 자리에 무작위 텐서를 넣어
architecture와 shape, backward pass, ESA schema 조립/검증까지 전부 도는지 확인한다.
실제 Qwen backbone 연결 전에 가장 먼저 돌려서 decoder 자체의 버그를 잡기 위한 스크립트.

실행:
    python scripts/smoke_test_decoder.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from esa.compiler import compile_esa
from esa.ontology import DEFAULT_PART_VOCABULARY
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.object_encoder import ObjectRecord, ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    batch_size = 2
    n_vlm_tokens = 64
    vlm_dim = 2048  # Qwen2.5-VL-3B text hidden size와 동일하게 맞춤
    grid_h, grid_w = 8, 8  # n_vlm_tokens 중 vision patch 64개 = 8x8 라고 가정
    robot_state_dim = 12
    hidden_dim = 512

    object_encoder = ObjectTokenEncoder(vlm_patch_dim=vlm_dim, hidden_dim=hidden_dim).to(device)
    robot_encoder = RobotStateEncoder(state_dim=robot_state_dim, hidden_dim=hidden_dim).to(device)

    cfg = ESADecoderConfig(
        vlm_dim=vlm_dim,
        object_dim=hidden_dim,
        robot_dim=hidden_dim,
        hidden_dim=hidden_dim,
        num_parts=len(DEFAULT_PART_VOCABULARY),
    )
    decoder = ESADecoder(cfg).to(device)

    # ---- 더미 입력 구성 ----
    vlm_tokens = torch.randn(batch_size, n_vlm_tokens, vlm_dim, device=device)
    patch_grid = vlm_tokens[0, : grid_h * grid_w].view(grid_h, grid_w, vlm_dim)

    objects_per_sample = [
        ObjectRecord(
            object_id="apple_1",
            category_id=1,
            mask=torch.zeros(224, 224),
            center_3d=(0.4, -0.1, 0.7),
            size_xyz=(0.07, 0.07, 0.07),
        ),
        ObjectRecord(
            object_id="apple_2",
            category_id=1,
            mask=torch.ones(224, 224),
            center_3d=(0.5, 0.1, 0.7),
            size_xyz=(0.07, 0.07, 0.07),
        ),
        ObjectRecord(
            object_id="basket_1",
            category_id=2,
            mask=torch.zeros(224, 224),
            center_3d=(0.6, 0.3, 0.65),
            size_xyz=(0.2, 0.2, 0.15),
        ),
    ]

    object_tokens_list = []
    object_ids_ref = None
    for _ in range(batch_size):
        tokens, object_ids = object_encoder(patch_grid, objects_per_sample, device)
        object_tokens_list.append(tokens)
        object_ids_ref = object_ids
    object_tokens = torch.stack(object_tokens_list, dim=0)  # [B, N_obj+1, hidden_dim]
    object_mask = torch.ones(batch_size, object_tokens.shape[1], dtype=torch.bool, device=device)

    robot_state = torch.randn(batch_size, robot_state_dim, device=device)
    robot_tokens = robot_encoder(robot_state)

    # ---- forward ----
    outputs = decoder(
        vlm_tokens=vlm_tokens,
        object_tokens=object_tokens,
        robot_tokens=robot_tokens,
        object_mask=object_mask,
    )

    print("\n[forward output shapes]")
    for k, v in outputs.items():
        print(f"  {k:24s} {tuple(v.shape)}")

    # ---- backward (decoder + encoder 파라미터가 실제로 학습 가능한지 확인) ----
    dummy_loss = sum(v.float().pow(2).mean() for v in outputs.values() if v.dtype.is_floating_point)
    dummy_loss.backward()

    n_grad = sum(
        1
        for p in list(decoder.parameters()) + list(object_encoder.parameters()) + list(robot_encoder.parameters())
        if p.grad is not None
    )
    n_total = sum(
        1
        for _ in list(decoder.parameters()) + list(object_encoder.parameters()) + list(robot_encoder.parameters())
    )
    print(f"\n[backward] grad populated on {n_grad}/{n_total} parameters")

    # ---- ESA 조립 (compiler.py) ----
    esa = compile_esa(
        outputs={k: v.detach() for k, v in outputs.items()},
        object_ids=object_ids_ref,
        part_vocabulary=DEFAULT_PART_VOCABULARY,
        batch_index=0,
    )
    print("\n[compiled ESA]")
    import json

    print(json.dumps(esa.to_yaml_dict(), indent=2, ensure_ascii=False))

    print("\nSMOKE TEST OK")


if __name__ == "__main__":
    main()
