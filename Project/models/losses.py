"""ESA Decoder multi-task loss (Document 03.2.md 10절).

일부 필드는 label이 없는 sample도 있으므로(공개 데이터셋 등, 03.2.md 19절 참고),
각 loss 항목은 label_mask로 개별적으로 켜고 끌 수 있게 만든다.

Consistency(논리 모순) 항목은 03.2.md 10.6절 권장대로 differentiable loss로 만들지 않고,
esa/validator.py의 rule violation을 monitoring metric으로만 사용한다
(scripts/train_esa.py에서 매 eval마다 별도로 계산).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class ESALossWeights:
    target: float = 1.0
    action: float = 1.0
    part: float = 1.0
    effect_predicate: float = 1.0
    effect_object: float = 0.5
    contact: float = 1.0
    force: float = 1.0
    approach_direction: float = 1.0
    precontact_distance: float = 0.5
    orientation: float = 0.5
    success: float = 1.0
    failure: float = 1.0
    recovery: float = 0.5


@dataclass
class ESABatchLabels:
    """collate.py가 만드는 정답 label. -100은 CE의 ignore_index와 동일하게 취급.

    success_labels / failure_labels: [B, num_predicates] multi-hot float (0/1),
    label이 없는 sample은 label_mask.success=False로 표시해 loss에서 제외한다.
    """

    target_index: torch.Tensor
    action_type: torch.Tensor
    part_label: torch.Tensor
    effect_predicate: torch.Tensor
    effect_object_index: torch.Tensor
    contact_mode: torch.Tensor
    force_mode: torch.Tensor
    approach_direction: torch.Tensor
    precontact_distance: torch.Tensor
    orientation_6d: torch.Tensor
    success_labels: torch.Tensor
    failure_labels: torch.Tensor
    recovery_label: torch.Tensor

    label_mask: dict[str, torch.Tensor] = field(default_factory=dict)


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is not None:
        if mask.sum() == 0:
            return logits.new_zeros(())
        logits, target = logits[mask], target[mask]
    return F.cross_entropy(logits, target, ignore_index=-100)


def compute_esa_loss(
    outputs: dict[str, torch.Tensor],
    labels: ESABatchLabels,
    weights: ESALossWeights | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or ESALossWeights()
    mask = labels.label_mask
    logs: dict[str, float] = {}

    def track(name: str, value: torch.Tensor) -> torch.Tensor:
        logs[name] = float(value.detach().item())
        return value

    loss_target = track(
        "target", _masked_ce(outputs["target_logits"], labels.target_index, mask.get("target"))
    )
    loss_action = track(
        "action", _masked_ce(outputs["action_logits"], labels.action_type, mask.get("action"))
    )
    loss_part = track(
        "part", _masked_ce(outputs["part_logits"], labels.part_label, mask.get("part"))
    )
    loss_effect_pred = track(
        "effect_predicate",
        _masked_ce(
            outputs["effect_predicate_logits"], labels.effect_predicate, mask.get("effect_predicate")
        ),
    )
    loss_effect_obj = track(
        "effect_object",
        _masked_ce(
            outputs["effect_object_logits"], labels.effect_object_index, mask.get("effect_object")
        ),
    )
    loss_contact = track(
        "contact", _masked_ce(outputs["contact_logits"], labels.contact_mode, mask.get("contact"))
    )
    loss_force = track(
        "force", _masked_ce(outputs["force_logits"], labels.force_mode, mask.get("force"))
    )
    loss_recovery = track(
        "recovery",
        _masked_ce(outputs["recovery_logits"], labels.recovery_label, mask.get("recovery")),
    )

    geo_mask = mask.get("geometry")
    if geo_mask is not None and geo_mask.sum() > 0:
        direction_loss = (
            1.0 - F.cosine_similarity(outputs["approach_direction"][geo_mask], labels.approach_direction[geo_mask], dim=-1)
        ).mean()
        distance_loss = F.l1_loss(
            outputs["precontact_distance"][geo_mask], labels.precontact_distance[geo_mask]
        )
        orientation_loss = F.mse_loss(
            outputs["orientation_6d"][geo_mask], labels.orientation_6d[geo_mask]
        )
    else:
        direction_loss = outputs["approach_direction"].new_zeros(())
        distance_loss = outputs["approach_direction"].new_zeros(())
        orientation_loss = outputs["approach_direction"].new_zeros(())
    logs["approach_direction"] = float(direction_loss.detach().item())
    logs["precontact_distance"] = float(distance_loss.detach().item())
    logs["orientation"] = float(orientation_loss.detach().item())

    pred_mask = mask.get("predicates")
    if pred_mask is not None and pred_mask.sum() > 0:
        success_loss = F.binary_cross_entropy_with_logits(
            outputs["success_logits"][pred_mask], labels.success_labels[pred_mask]
        )
        failure_loss = F.binary_cross_entropy_with_logits(
            outputs["failure_logits"][pred_mask], labels.failure_labels[pred_mask]
        )
    else:
        success_loss = outputs["success_logits"].new_zeros(())
        failure_loss = outputs["success_logits"].new_zeros(())
    logs["success"] = float(success_loss.detach().item())
    logs["failure"] = float(failure_loss.detach().item())

    total = (
        weights.target * loss_target
        + weights.action * loss_action
        + weights.part * loss_part
        + weights.effect_predicate * loss_effect_pred
        + weights.effect_object * loss_effect_obj
        + weights.contact * loss_contact
        + weights.force * loss_force
        + weights.recovery * loss_recovery
        + weights.approach_direction * direction_loss
        + weights.precontact_distance * distance_loss
        + weights.orientation * orientation_loss
        + weights.success * success_loss
        + weights.failure * failure_loss
    )
    logs["total"] = float(total.detach().item())
    return total, logs
