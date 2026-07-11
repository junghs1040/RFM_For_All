"""run_training_step이 bf16 캐시 hidden_states를 받아도 동작하는지 검증.

실제 학습에서 feature_cache는 Qwen compute dtype(bf16)으로 hidden state를 저장한다.
ESA decoder는 fp32이므로, training_step이 캐스팅을 제대로 하지 않으면
"mat1 and mat2 must have the same dtype"로 죽는다. randn(fp32) smoke test로는
못 잡는 버그라 별도 테스트로 고정한다.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch

from data.collate import BatchedRawInputs
from esa.ontology import DEFAULT_PART_VOCABULARY
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.object_encoder import ObjectRecord, ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder
from models.training_step import run_training_step

VLM_DIM = 64
GRID_H, GRID_W = 3, 3
N_TEXT = 4


def _toy_esa_label() -> dict:
    return {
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
        "success_predicates": ["object_follows_gripper"],
        "recovery": {"default": "increase_force"},
        "available_labels": {"effect_object": False},
    }


def _make_batch(dtype: torch.dtype) -> BatchedRawInputs:
    n_total = GRID_H * GRID_W + N_TEXT
    hidden = [torch.randn(n_total, VLM_DIM).to(dtype) for _ in range(2)]
    image_token_mask = torch.zeros(n_total, dtype=torch.bool)
    image_token_mask[: GRID_H * GRID_W] = True

    objects = [
        ObjectRecord("apple_1", 1, torch.ones(16, 16), (0.4, -0.1, 0.7), (0.07, 0.07, 0.07)),
        ObjectRecord("apple_2", 1, torch.zeros(16, 16), (0.5, 0.1, 0.7), (0.07, 0.07, 0.07)),
    ]

    return BatchedRawInputs(
        episode_ids=["ep_0000", "ep_0001"],
        hidden_states=hidden,
        image_token_mask=[image_token_mask, image_token_mask.clone()],
        image_grid_hw=[(GRID_H, GRID_W), (GRID_H, GRID_W)],
        objects=[objects, objects],
        robot_state=torch.randn(2, 7),
        esa_label=[_toy_esa_label(), _toy_esa_label()],
    )


def _make_modules():
    hidden_dim = 32
    object_encoder = ObjectTokenEncoder(vlm_patch_dim=VLM_DIM, hidden_dim=hidden_dim)
    robot_encoder = RobotStateEncoder(state_dim=7, hidden_dim=hidden_dim)
    cfg = ESADecoderConfig(
        vlm_dim=VLM_DIM,
        object_dim=hidden_dim,
        robot_dim=hidden_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        num_heads=4,
        num_parts=len(DEFAULT_PART_VOCABULARY),
    )
    return object_encoder, robot_encoder, ESADecoder(cfg)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_run_training_step_accepts_dtype(dtype):
    object_encoder, robot_encoder, decoder = _make_modules()
    batch = _make_batch(dtype)

    _, _, loss, logs = run_training_step(
        batch, object_encoder, robot_encoder, decoder, DEFAULT_PART_VOCABULARY, torch.device("cpu")
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert logs["total"] > 0
