"""Batch 단위 학습 step 공통 로직.

scripts/train_esa.py(실제 Qwen 캐시 사용)와 scripts/smoke_test_pipeline.py(더미 feature 사용)가
동일한 코드를 공유하도록 분리했다. 여기서 하는 일:

1) sample마다 다른 vision patch grid 크기 때문에, object encoding은 sample 단위로 수행
2) object_tokens / vlm_tokens를 batch로 패딩
3) ESADecoder forward
4) label 조립 + loss 계산
"""

from __future__ import annotations

import torch

from data.collate import BatchedRawInputs, build_batch_labels, pad_stack
from models.esa_decoder import ESADecoder
from models.losses import ESALossWeights, compute_esa_loss
from models.object_encoder import ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder


def extract_patch_grid(
    hidden_states: torch.Tensor, image_token_mask: torch.Tensor, grid_hw: tuple[int, int]
) -> torch.Tensor:
    """hidden_states: [N, D] (batch 없는 단일 sample), image_token_mask: [N] -> [grid_h, grid_w, D]."""

    grid_h, grid_w = grid_hw
    patch_tokens = hidden_states[image_token_mask]
    if patch_tokens.shape[0] != grid_h * grid_w:
        raise RuntimeError(
            f"patch token 수({patch_tokens.shape[0]}) != grid_h*grid_w({grid_h}*{grid_w})"
        )
    return patch_tokens.view(grid_h, grid_w, -1)


def run_training_step(
    batch: BatchedRawInputs,
    object_encoder: ObjectTokenEncoder,
    robot_encoder: RobotStateEncoder,
    decoder: ESADecoder,
    part_vocabulary: list[str],
    device: torch.device,
    loss_weights: ESALossWeights | None = None,
):
    object_tokens_list = []
    object_ids_per_sample: list[list[str]] = []

    # 캐시된 hidden_states는 Qwen compute dtype(bf16)이므로 fp32 decoder Linear와 맞지 않는다.
    # 여기서 float32로 캐스팅해야 "mat1 and mat2 must have the same dtype" 에러를 피한다.
    # (randn 더미로 돌리는 smoke test는 이미 fp32라 이 버그가 드러나지 않는다.)
    hidden_states_f32 = [h.to(device=device, dtype=torch.float32) for h in batch.hidden_states]

    for hidden_states, mask, grid_hw, objects in zip(
        hidden_states_f32, batch.image_token_mask, batch.image_grid_hw, batch.objects
    ):
        patch_grid = extract_patch_grid(hidden_states, mask.to(device), grid_hw)
        obj_tokens, obj_ids = object_encoder(patch_grid, objects, device)
        object_tokens_list.append(obj_tokens)
        object_ids_per_sample.append(obj_ids)

    object_tokens, object_mask = pad_stack(object_tokens_list)
    object_mask = ~object_mask  # pad_stack은 True=padding을 반환하므로, decoder가 기대하는 True=valid로 반전

    vlm_tokens, vlm_key_padding_mask = pad_stack(hidden_states_f32)

    robot_tokens = robot_encoder(batch.robot_state.to(device))

    outputs = decoder(
        vlm_tokens=vlm_tokens,
        object_tokens=object_tokens,
        robot_tokens=robot_tokens,
        object_mask=object_mask,
        vlm_key_padding_mask=vlm_key_padding_mask,
    )

    labels = build_batch_labels(batch.esa_label, object_ids_per_sample, part_vocabulary, device)
    loss, logs = compute_esa_loss(outputs, labels, loss_weights)

    return outputs, labels, loss, logs
