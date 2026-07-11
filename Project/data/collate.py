"""Batch 조립 유틸리티.

Qwen2.5-VL은 이미지마다 동적 해상도를 쓰기 때문에 (min_pixels/max_pixels 사이에서
이미지 크기에 따라 patch grid가 달라진다) 같은 batch 안에서도 sample마다
- vlm hidden_states 길이(N_vlm)
- object 개수(N_obj)
가 서로 다르다. 그래서 이 프로젝트는 두 단계로 나눠 처리한다.

1) data/esa_dataset.py + feature_cache.py: sample 하나하나를 "raw" 형태로 반환
2) 이 파일: 그 raw 결과들을 오른쪽 padding으로 batch tensor로 합치고, key padding mask를 만든다.

Object pointer의 target_index는 sample마다 object 목록 순서가 다르므로,
반드시 그 sample 자신의 object_ids 리스트를 기준으로 계산해야 한다
(패딩은 항상 뒤쪽에 붙이므로 앞쪽 index는 유지된다).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn.utils.rnn import pad_sequence

from esa.ontology import (
    ActionType,
    ContactMode,
    DesiredEffectPredicate,
    ForceStrategy,
    Predicate,
    RecoveryStrategy,
)
from models.losses import ESABatchLabels


@dataclass
class BatchedRawInputs:
    episode_ids: list[str]
    hidden_states: list[torch.Tensor]  # 각 [N_i, D_vlm]
    image_token_mask: list[torch.Tensor]  # 각 [N_i]
    image_grid_hw: list[tuple[int, int]]  # sample당 첫 번째 이미지의 (grid_h, grid_w)
    objects: list[list]  # list[list[ObjectRecord]]
    robot_state: torch.Tensor  # [B, state_dim]
    esa_label: list[dict]


def esa_raw_collate_fn(cached_samples: list[dict]) -> BatchedRawInputs:
    """cached_samples[i] = {episode_id, hidden_states, image_token_mask, image_grid_hw,
    objects, robot_state, esa_label} (feature_cache.load_cached_features + dataset 병합 결과)."""

    return BatchedRawInputs(
        episode_ids=[s["episode_id"] for s in cached_samples],
        hidden_states=[s["hidden_states"] for s in cached_samples],
        image_token_mask=[s["image_token_mask"] for s in cached_samples],
        image_grid_hw=[s["image_grid_hw"][0] for s in cached_samples],
        objects=[s["objects"] for s in cached_samples],
        robot_state=torch.stack([s["robot_state"] for s in cached_samples], dim=0),
        esa_label=[s["esa_label"] for s in cached_samples],
    )


def pad_stack(tensors: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """[N_i, D] 텐서 리스트 -> ([B, N_max, D] 패딩, [B, N_max] key_padding_mask(True=padding))."""

    device = tensors[0].device
    lengths = torch.tensor([t.shape[0] for t in tensors], device=device)
    padded = pad_sequence(tensors, batch_first=True)  # 뒤쪽 padding
    max_len = padded.shape[1]
    key_padding_mask = torch.arange(max_len, device=device).unsqueeze(0) >= lengths.unsqueeze(1)
    return padded, key_padding_mask


def _predicate_multihot(names: list[str]) -> torch.Tensor:
    vec = torch.zeros(len(Predicate))
    for name in names:
        vec[Predicate[name.upper()]] = 1.0
    return vec


def build_batch_labels(
    esa_labels: list[dict],
    object_ids_per_sample: list[list[str]],
    part_vocabulary: list[str],
    device: torch.device,
) -> ESABatchLabels:
    """esa_label.json (사람이 읽기 쉬운 문자열 표현) -> 학습용 index/실수 tensor.

    esa_label.json 스키마 예시는 data/README.md 참고.
    각 필드는 available_labels[field]=False면 label_mask에서 제외된다
    (03.2.md 19절 partial supervision 대응).
    """

    batch_size = len(esa_labels)

    def get_mask(field: str) -> torch.Tensor:
        return torch.tensor(
            [lbl.get("available_labels", {}).get(field, True) for lbl in esa_labels],
            dtype=torch.bool,
            device=device,
        )

    target_index = torch.zeros(batch_size, dtype=torch.long)
    effect_object_index = torch.zeros(batch_size, dtype=torch.long)
    for i, (lbl, object_ids) in enumerate(zip(esa_labels, object_ids_per_sample)):
        target_id = lbl.get("target_object_id", "NONE")
        target_index[i] = object_ids.index(target_id) if target_id in object_ids else len(object_ids) - 1

        effect_obj_id = lbl.get("desired_effect", {}).get("object", "NONE")
        effect_object_index[i] = (
            object_ids.index(effect_obj_id) if effect_obj_id in object_ids else len(object_ids) - 1
        )

    action_type = torch.tensor(
        [ActionType[lbl["action_type"].upper()] for lbl in esa_labels], dtype=torch.long
    )
    def _part_index(lbl: dict) -> int:
        part = lbl.get("functional_region", {}).get("semantic_part", "unknown")
        # vocabulary 밖 part는 크래시 대신 "unknown"으로 폴백한다 (실데이터 방어).
        if part in part_vocabulary:
            return part_vocabulary.index(part)
        return part_vocabulary.index("unknown")

    part_label = torch.tensor([_part_index(lbl) for lbl in esa_labels], dtype=torch.long)
    effect_predicate = torch.tensor(
        [DesiredEffectPredicate[lbl["desired_effect"]["predicate"].upper()] for lbl in esa_labels],
        dtype=torch.long,
    )
    contact_mode = torch.tensor(
        [ContactMode[lbl["contact"]["mode"].upper()] for lbl in esa_labels], dtype=torch.long
    )
    force_mode = torch.tensor(
        [ForceStrategy[lbl["force"]["objective"].upper()] for lbl in esa_labels], dtype=torch.long
    )
    recovery_label = torch.tensor(
        [RecoveryStrategy[lbl.get("recovery", {}).get("default", "abort").upper()] for lbl in esa_labels],
        dtype=torch.long,
    )

    approach_direction = torch.stack(
        [torch.tensor(lbl["approach"]["direction_object_frame"], dtype=torch.float32) for lbl in esa_labels]
    )
    precontact_distance = torch.tensor(
        [lbl["approach"]["precontact_distance_m"] for lbl in esa_labels], dtype=torch.float32
    )
    orientation_6d = torch.stack(
        [
            torch.tensor(
                lbl["approach"].get("orientation_6d", [1, 0, 0, 0, 1, 0]), dtype=torch.float32
            )
            for lbl in esa_labels
        ]
    )

    success_labels = torch.stack(
        [_predicate_multihot(lbl.get("success_predicates", [])) for lbl in esa_labels]
    )
    failure_labels = torch.stack(
        [_predicate_multihot(lbl.get("failure_predicates", [])) for lbl in esa_labels]
    )

    label_mask = {
        field: get_mask(field)
        for field in [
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
    }

    return ESABatchLabels(
        target_index=target_index.to(device),
        action_type=action_type.to(device),
        part_label=part_label.to(device),
        effect_predicate=effect_predicate.to(device),
        effect_object_index=effect_object_index.to(device),
        contact_mode=contact_mode.to(device),
        force_mode=force_mode.to(device),
        approach_direction=approach_direction.to(device),
        precontact_distance=precontact_distance.to(device),
        orientation_6d=orientation_6d.to(device),
        success_labels=success_labels.to(device),
        failure_labels=failure_labels.to(device),
        recovery_label=recovery_label.to(device),
        label_mask=label_mask,
    )
