"""Executable Semantic Action(ESA)의 최종 출력 스키마.

ESA Decoder의 여러 typed head 출력을 하나로 모아 검증 가능한 계약으로 만든다.
Document 03.2.md 7절의 YAML 구조를 pydantic 모델로 옮긴 것으로,
- 신경망 head 출력을 그대로 담을 수 있고 (필드별 confidence 포함)
- JSON/YAML로 바로 직렬화되어 Motion Executor에 전달할 수 있고
- 스키마 자체가 타입 검증을 강제한다 (필드 누락/타입 오류 방지).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from esa.ontology import (
    ActionType,
    ContactMode,
    DesiredEffectPredicate,
    ForceStrategy,
    Predicate,
    RecoveryStrategy,
)


class TargetRef(BaseModel):
    object_id: str
    confidence: float = Field(ge=0.0, le=1.0)


class FunctionalRegion(BaseModel):
    semantic_part: str
    part_confidence: float = Field(ge=0.0, le=1.0)
    region_mask_id: Optional[str] = None


class DesiredEffect(BaseModel):
    subject: str
    predicate: DesiredEffectPredicate
    object: str


class ContactStrategy(BaseModel):
    mode: ContactMode
    maintain_contact: bool = True
    contact_count: int = 2


class ApproachGeometry(BaseModel):
    direction_object_frame: tuple[float, float, float]
    precontact_distance_m: float = Field(gt=0.0, le=0.5)
    orientation_6d: Optional[tuple[float, float, float, float, float, float]] = None
    speed_class: str = "slow"


class ForceStrategyOutput(BaseModel):
    objective: ForceStrategy
    compliance: str = "soft"
    safety_class: str = "default"
    force_range_normalized_min: float = Field(default=0.0, ge=0.0, le=1.0)
    force_range_normalized_max: float = Field(default=1.0, ge=0.0, le=1.0)


class ExecutableSemanticAction(BaseModel):
    esa_version: str = "0.1"
    phase: str = "grasp"

    action_type: ActionType
    target: TargetRef
    functional_region: Optional[FunctionalRegion] = None
    desired_effect: DesiredEffect
    contact: ContactStrategy
    approach: ApproachGeometry
    force: ForceStrategyOutput

    constraints: list[str] = Field(default_factory=list)
    success_predicates: list[Predicate] = Field(default_factory=list)
    failure_predicates: list[Predicate] = Field(default_factory=list)
    recovery: dict[str, RecoveryStrategy] = Field(default_factory=dict)

    overall_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: str = "ok"  # ok | clarification_required | infeasible

    def to_yaml_dict(self) -> dict:
        """Motion Executor / logging에 넘길 plain dict (enum -> name 변환)."""

        def _convert(value):
            if hasattr(value, "name"):
                return value.name.lower()
            if isinstance(value, dict):
                return {k: _convert(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [_convert(v) for v in value]
            return value

        return {k: _convert(v) for k, v in self.model_dump().items()}
