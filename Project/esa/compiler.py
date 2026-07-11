"""Neural head raw tensor 출력 -> ExecutableSemanticAction 조립.

ESADecoder.forward()가 반환하는 logits/regression dict를 받아서,
- argmax/threshold로 discrete field를 결정하고
- object pointer logits을 scene object_id 목록에 매핑하고
- 최종 pydantic 스키마 객체로 만든 뒤 validator를 돌린다.

Motion Executor 쪽에서는 이 모듈이 만든 ExecutableSemanticAction만 보면 되고,
ESA Decoder의 내부 tensor 표현을 알 필요가 없다.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F

from esa.ontology import (
    ActionType,
    ContactMode,
    DesiredEffectPredicate,
    ForceStrategy,
    Predicate,
    RecoveryStrategy,
)
from esa.schema import (
    ApproachGeometry,
    ContactStrategy,
    DesiredEffect,
    ExecutableSemanticAction,
    ForceStrategyOutput,
    FunctionalRegion,
    TargetRef,
)
from esa.validator import validate_esa


def compile_esa(
    outputs: dict[str, torch.Tensor],
    object_ids: Sequence[str],
    part_vocabulary: Sequence[str],
    predicate_threshold: float = 0.5,
    batch_index: int = 0,
) -> ExecutableSemanticAction:
    """단일 sample(batch_index)에 대한 ESA를 조립한다.

    outputs는 ESADecoder.forward()의 반환 dict (배치 차원 포함, [B, ...]).
    object_ids는 현재 장면의 object token 순서에 대응하는 id 목록
    (마지막 원소는 관례적으로 "NONE").
    """

    b = batch_index

    target_probs = F.softmax(outputs["target_logits"][b], dim=-1)
    target_idx = int(torch.argmax(target_probs).item())
    target = TargetRef(
        object_id=object_ids[target_idx],
        confidence=float(target_probs[target_idx].item()),
    )

    action_probs = F.softmax(outputs["action_logits"][b], dim=-1)
    action_type = ActionType(int(torch.argmax(action_probs).item()))

    part_probs = F.softmax(outputs["part_logits"][b], dim=-1)
    part_idx = int(torch.argmax(part_probs).item())
    functional_region = FunctionalRegion(
        semantic_part=part_vocabulary[part_idx],
        part_confidence=float(part_probs[part_idx].item()),
    )

    effect_predicate = DesiredEffectPredicate(
        int(torch.argmax(F.softmax(outputs["effect_predicate_logits"][b], dim=-1)).item())
    )
    desired_effect = DesiredEffect(
        subject=target.object_id,
        predicate=effect_predicate,
        object=object_ids[int(torch.argmax(outputs["effect_object_logits"][b]).item())],
    )

    contact_probs = F.softmax(outputs["contact_logits"][b], dim=-1)
    contact = ContactStrategy(mode=ContactMode(int(torch.argmax(contact_probs).item())))

    direction = F.normalize(outputs["approach_direction"][b], dim=-1).tolist()
    approach = ApproachGeometry(
        direction_object_frame=tuple(direction),  # type: ignore[arg-type]
        precontact_distance_m=float(
            torch.clamp(outputs["precontact_distance"][b], min=0.01, max=0.5).item()
        ),
        orientation_6d=tuple(outputs["orientation_6d"][b].tolist()),  # type: ignore[arg-type]
    )

    force_probs = F.softmax(outputs["force_logits"][b], dim=-1)
    force = ForceStrategyOutput(objective=ForceStrategy(int(torch.argmax(force_probs).item())))

    success_mask = torch.sigmoid(outputs["success_logits"][b]) > predicate_threshold
    failure_mask = torch.sigmoid(outputs["failure_logits"][b]) > predicate_threshold
    success_predicates = [Predicate(i) for i in torch.nonzero(success_mask).flatten().tolist()]
    failure_predicates = [Predicate(i) for i in torch.nonzero(failure_mask).flatten().tolist()]

    recovery_idx = int(torch.argmax(F.softmax(outputs["recovery_logits"][b], dim=-1)).item())
    recovery = {"default": RecoveryStrategy(recovery_idx)}

    status = "ok"
    if target.object_id == "NONE":
        status = "clarification_required"

    esa = ExecutableSemanticAction(
        action_type=action_type,
        target=target,
        functional_region=functional_region,
        desired_effect=desired_effect,
        contact=contact,
        approach=approach,
        force=force,
        success_predicates=success_predicates,
        failure_predicates=failure_predicates,
        recovery=recovery,
        overall_confidence=target.confidence,
        status=status,
    )

    result = validate_esa(esa)
    if not result.valid:
        esa.status = "infeasible"

    return esa
