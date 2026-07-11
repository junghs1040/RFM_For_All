import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from esa.ontology import DEFAULT_PART_VOCABULARY, Predicate
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.losses import ESABatchLabels, compute_esa_loss


def _make_decoder(hidden_dim: int = 64, vlm_dim: int = 128):
    cfg = ESADecoderConfig(
        vlm_dim=vlm_dim,
        object_dim=hidden_dim,
        robot_dim=hidden_dim,
        hidden_dim=hidden_dim,
        num_layers=2,
        num_heads=4,
        num_parts=len(DEFAULT_PART_VOCABULARY),
    )
    return ESADecoder(cfg), cfg


def test_forward_output_shapes():
    decoder, cfg = _make_decoder()
    batch_size, n_vlm, n_obj = 3, 10, 4

    outputs = decoder(
        vlm_tokens=torch.randn(batch_size, n_vlm, cfg.vlm_dim),
        object_tokens=torch.randn(batch_size, n_obj, cfg.object_dim),
        robot_tokens=torch.randn(batch_size, 1, cfg.robot_dim),
        object_mask=torch.ones(batch_size, n_obj, dtype=torch.bool),
    )

    assert outputs["target_logits"].shape == (batch_size, n_obj)
    assert outputs["effect_object_logits"].shape == (batch_size, n_obj)
    assert outputs["action_logits"].shape == (batch_size, cfg.num_action_types)
    assert outputs["part_logits"].shape == (batch_size, cfg.num_parts)
    assert outputs["success_logits"].shape == (batch_size, cfg.num_predicates)
    assert outputs["approach_direction"].shape == (batch_size, 3)
    assert outputs["precontact_distance"].shape == (batch_size,)
    assert outputs["orientation_6d"].shape == (batch_size, 6)

    # approach_direction은 normalize되어 있어야 한다.
    norms = outputs["approach_direction"].norm(dim=-1)
    assert torch.allclose(norms, torch.ones(batch_size), atol=1e-4)


def test_object_mask_blocks_invalid_pointer_targets():
    decoder, cfg = _make_decoder()
    batch_size, n_vlm, n_obj = 2, 6, 5

    object_mask = torch.ones(batch_size, n_obj, dtype=torch.bool)
    object_mask[:, 3:] = False  # 뒤 2개는 padding

    outputs = decoder(
        vlm_tokens=torch.randn(batch_size, n_vlm, cfg.vlm_dim),
        object_tokens=torch.randn(batch_size, n_obj, cfg.object_dim),
        robot_tokens=torch.randn(batch_size, 1, cfg.robot_dim),
        object_mask=object_mask,
    )

    assert torch.isinf(outputs["target_logits"][:, 3:]).all()
    assert torch.isfinite(outputs["target_logits"][:, :3]).all()


def test_padded_object_tokens_do_not_affect_valid_outputs():
    """padded object token은 decoder memory attention에서 마스킹되어야 한다.

    유효 object는 그대로 두고 padding 위치의 값만 바꿨을 때, 유효 필드 출력이
    변하지 않아야 한다. memory_key_padding_mask가 없으면 이 테스트는 실패한다.
    """

    torch.manual_seed(0)
    decoder, cfg = _make_decoder()
    decoder.eval()

    batch_size, n_vlm = 2, 6
    n_valid, n_pad = 3, 2
    n_obj = n_valid + n_pad

    vlm_tokens = torch.randn(batch_size, n_vlm, cfg.vlm_dim)
    robot_tokens = torch.randn(batch_size, 1, cfg.robot_dim)
    valid_objects = torch.randn(batch_size, n_valid, cfg.object_dim)

    object_mask = torch.ones(batch_size, n_obj, dtype=torch.bool)
    object_mask[:, n_valid:] = False

    obj_a = torch.cat([valid_objects, torch.zeros(batch_size, n_pad, cfg.object_dim)], dim=1)
    obj_b = torch.cat([valid_objects, torch.randn(batch_size, n_pad, cfg.object_dim) * 10], dim=1)

    with torch.no_grad():
        out_a = decoder(vlm_tokens, obj_a, robot_tokens, object_mask=object_mask)
        out_b = decoder(vlm_tokens, obj_b, robot_tokens, object_mask=object_mask)

    # padding 위치 값이 달라도 non-pointer 출력은 동일해야 한다.
    for key in ["action_logits", "contact_logits", "force_logits", "approach_direction"]:
        assert torch.allclose(out_a[key], out_b[key], atol=1e-5), f"{key} leaked padded objects"
    # pointer의 유효 위치도 동일해야 한다.
    assert torch.allclose(out_a["target_logits"][:, :n_valid], out_b["target_logits"][:, :n_valid], atol=1e-5)


def test_backward_pass_updates_all_params():
    decoder, cfg = _make_decoder()
    outputs = decoder(
        vlm_tokens=torch.randn(2, 8, cfg.vlm_dim),
        object_tokens=torch.randn(2, 3, cfg.object_dim),
        robot_tokens=torch.randn(2, 1, cfg.robot_dim),
    )
    loss = sum(v.float().pow(2).mean() for v in outputs.values())
    loss.backward()
    assert all(p.grad is not None for p in decoder.parameters())


def test_compute_esa_loss_runs_with_full_labels():
    decoder, cfg = _make_decoder()
    batch_size, n_obj = 2, 3
    outputs = decoder(
        vlm_tokens=torch.randn(batch_size, 8, cfg.vlm_dim),
        object_tokens=torch.randn(batch_size, n_obj, cfg.object_dim),
        robot_tokens=torch.randn(batch_size, 1, cfg.robot_dim),
    )

    labels = ESABatchLabels(
        target_index=torch.zeros(batch_size, dtype=torch.long),
        action_type=torch.zeros(batch_size, dtype=torch.long),
        part_label=torch.zeros(batch_size, dtype=torch.long),
        effect_predicate=torch.zeros(batch_size, dtype=torch.long),
        effect_object_index=torch.zeros(batch_size, dtype=torch.long),
        contact_mode=torch.zeros(batch_size, dtype=torch.long),
        force_mode=torch.zeros(batch_size, dtype=torch.long),
        approach_direction=torch.nn.functional.normalize(torch.randn(batch_size, 3), dim=-1),
        precontact_distance=torch.full((batch_size,), 0.08),
        orientation_6d=torch.randn(batch_size, 6),
        success_labels=torch.zeros(batch_size, len(Predicate)),
        failure_labels=torch.zeros(batch_size, len(Predicate)),
        recovery_label=torch.zeros(batch_size, dtype=torch.long),
        label_mask={
            "target": torch.ones(batch_size, dtype=torch.bool),
            "action": torch.ones(batch_size, dtype=torch.bool),
            "part": torch.ones(batch_size, dtype=torch.bool),
            "effect_predicate": torch.ones(batch_size, dtype=torch.bool),
            "effect_object": torch.ones(batch_size, dtype=torch.bool),
            "contact": torch.ones(batch_size, dtype=torch.bool),
            "force": torch.ones(batch_size, dtype=torch.bool),
            "recovery": torch.ones(batch_size, dtype=torch.bool),
            "geometry": torch.ones(batch_size, dtype=torch.bool),
            "predicates": torch.ones(batch_size, dtype=torch.bool),
        },
    )

    total, logs = compute_esa_loss(outputs, labels)
    assert torch.isfinite(total)
    assert total.requires_grad
    assert "target" in logs and "total" in logs


def test_compute_esa_loss_handles_missing_labels():
    decoder, cfg = _make_decoder()
    batch_size, n_obj = 2, 3
    outputs = decoder(
        vlm_tokens=torch.randn(batch_size, 8, cfg.vlm_dim),
        object_tokens=torch.randn(batch_size, n_obj, cfg.object_dim),
        robot_tokens=torch.randn(batch_size, 1, cfg.robot_dim),
    )

    empty_mask = torch.zeros(batch_size, dtype=torch.bool)
    labels = ESABatchLabels(
        target_index=torch.zeros(batch_size, dtype=torch.long),
        action_type=torch.zeros(batch_size, dtype=torch.long),
        part_label=torch.zeros(batch_size, dtype=torch.long),
        effect_predicate=torch.zeros(batch_size, dtype=torch.long),
        effect_object_index=torch.zeros(batch_size, dtype=torch.long),
        contact_mode=torch.zeros(batch_size, dtype=torch.long),
        force_mode=torch.zeros(batch_size, dtype=torch.long),
        approach_direction=torch.zeros(batch_size, 3),
        precontact_distance=torch.zeros(batch_size),
        orientation_6d=torch.zeros(batch_size, 6),
        success_labels=torch.zeros(batch_size, len(Predicate)),
        failure_labels=torch.zeros(batch_size, len(Predicate)),
        recovery_label=torch.zeros(batch_size, dtype=torch.long),
        label_mask={  # 이 배치에는 label이 전혀 없다고 가정 (공개 데이터셋 partial supervision)
            "target": empty_mask,
            "action": empty_mask,
            "part": empty_mask,
            "effect_predicate": empty_mask,
            "effect_object": empty_mask,
            "contact": empty_mask,
            "force": empty_mask,
            "recovery": empty_mask,
            "geometry": empty_mask,
            "predicates": empty_mask,
        },
    )

    total, _ = compute_esa_loss(outputs, labels)
    assert torch.isfinite(total)
    assert float(total.item()) == 0.0
