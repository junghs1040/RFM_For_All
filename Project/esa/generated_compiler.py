"""Compile scene-grounded generative VLM JSON into the typed ESA contract."""

from __future__ import annotations

import math

from esa.ontology import (
    ActionType,
    ContactMode,
    DEFAULT_PART_VOCABULARY,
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


def _enum(enum_cls, value: str):
    try:
        return enum_cls[str(value).strip().upper()]
    except KeyError as exc:
        raise ValueError(f"{enum_cls.__name__}에 없는 값: {value!r}") from exc


def _predicates(values) -> list[Predicate]:
    if not isinstance(values, list):
        raise ValueError("predicate 값은 리스트여야 함")
    return [_enum(Predicate, value) for value in values]


def compile_generated_executable(
    parsed: dict, object_ids: list[str]
) -> ExecutableSemanticAction:
    """Validate references/numerics and produce an executor-ready ESA."""

    candidates = list(dict.fromkeys(object_ids))
    if not candidates:
        raise ValueError("detected object candidate가 없음")

    target_id = str(parsed["target_object_id"]).strip()
    if target_id not in candidates:
        raise ValueError(f"target {target_id!r}가 detected object IDs에 없음")
    confidence = float(parsed.get("target_confidence", 1.0))
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("target_confidence는 0..1 finite number여야 함")

    part = str(parsed["functional_region"]["semantic_part"]).strip().lower()
    if part not in DEFAULT_PART_VOCABULARY:
        raise ValueError(f"part vocabulary에 없는 값: {part!r}")

    effect_object = str(parsed["desired_effect"].get("object", "NONE")).strip()
    if effect_object.upper() == "NONE":
        effect_object = "NONE"
    elif effect_object not in candidates:
        raise ValueError(
            f"desired_effect.object {effect_object!r}가 detected object IDs에 없음"
        )

    approach = parsed["approach"]
    raw_direction = approach["direction_object_frame"]
    if not isinstance(raw_direction, list) or len(raw_direction) != 3:
        raise ValueError("approach.direction_object_frame은 길이 3 리스트여야 함")
    direction = tuple(float(value) for value in raw_direction)
    norm = math.sqrt(sum(value * value for value in direction))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("approach.direction_object_frame이 유효한 방향이 아님")
    direction = tuple(value / norm for value in direction)

    orientation_raw = approach.get("orientation_6d")
    orientation = None
    if orientation_raw is not None:
        if not isinstance(orientation_raw, list) or len(orientation_raw) != 6:
            raise ValueError("approach.orientation_6d는 길이 6 리스트여야 함")
        orientation = tuple(float(value) for value in orientation_raw)

    success = _predicates(parsed["success_predicates"])
    failure = _predicates(parsed["failure_predicates"])
    overlap = set(success) & set(failure)
    if overlap:
        names = sorted(predicate.name.lower() for predicate in overlap)
        raise ValueError(f"success/failure predicate가 겹침: {names}")

    return ExecutableSemanticAction(
        action_type=_enum(ActionType, parsed["action_type"]),
        target=TargetRef(object_id=target_id, confidence=confidence),
        functional_region=FunctionalRegion(
            semantic_part=part, part_confidence=1.0
        ),
        desired_effect=DesiredEffect(
            subject=target_id,
            predicate=_enum(
                DesiredEffectPredicate, parsed["desired_effect"]["predicate"]
            ),
            object=effect_object,
        ),
        contact=ContactStrategy(mode=_enum(ContactMode, parsed["contact"]["mode"])),
        approach=ApproachGeometry(
            direction_object_frame=direction,
            precontact_distance_m=float(approach["precontact_distance_m"]),
            orientation_6d=orientation,
            speed_class=str(approach.get("speed_class", "slow")),
        ),
        force=ForceStrategyOutput(
            objective=_enum(ForceStrategy, parsed["force"]["objective"])
        ),
        success_predicates=success,
        failure_predicates=failure,
        recovery={
            "default": _enum(RecoveryStrategy, parsed["recovery"]["default"])
        },
        overall_confidence=confidence,
    )
