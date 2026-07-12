"""ESA 논리 일관성 검사 (Typed ESA Compiler의 rule 부분).

Neural head가 만들어낸 필드 조합이 물리적으로 말이 안 되는 경우를 걸러낸다.
예: grasp인데 functional_region이 없거나, non_contact인데 force_strategy가 있는 경우.
Document 03.2.md 7절 / 10.6절(consistency loss) 대응.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from esa.ontology import ActionType, ContactMode, ForceStrategy, Predicate
from esa.schema import ExecutableSemanticAction


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)


_GRASP_LIKE = {ActionType.GRASP_AND_LIFT, ActionType.INSERT, ActionType.HANDOVER}


def validate_esa(esa: ExecutableSemanticAction) -> ValidationResult:
    errors: list[str] = []

    if esa.action_type in _GRASP_LIKE:
        if esa.functional_region is None:
            errors.append(
                f"{esa.action_type.name} action requires functional_region."
            )
        if esa.action_type is ActionType.GRASP_AND_LIFT:
            if Predicate.OBJECT_FOLLOWS_GRIPPER not in esa.success_predicates:
                errors.append(
                    "grasp_and_lift requires OBJECT_FOLLOWS_GRIPPER in "
                    "success_predicates."
                )

    if esa.contact.mode is ContactMode.NON_CONTACT:
        if esa.force.objective is not ForceStrategy.NOT_APPLICABLE:
            errors.append(
                "contact_mode=NON_CONTACT must pair with "
                "force.objective=NOT_APPLICABLE."
            )

    if esa.action_type is ActionType.PUSH and esa.contact.mode not in {
        ContactMode.PUSH_CONTACT,
        ContactMode.SLIDING_CONTACT,
    }:
        errors.append("push action expects push_contact or sliding_contact mode.")

    if esa.action_type is ActionType.PRESS and esa.contact.mode is not ContactMode.PUSH_CONTACT:
        errors.append("press action expects push_contact mode.")

    if esa.action_type is ActionType.WIPE and esa.contact.mode is not ContactMode.SLIDING_CONTACT:
        errors.append("wipe action expects sliding_contact mode.")

    if esa.action_type is ActionType.OPEN and esa.contact.mode not in {
        ContactMode.PULL_CONTACT,
        ContactMode.BILATERAL,
    }:
        errors.append("open action expects pull_contact or bilateral mode.")

    if not (0.0 <= esa.force.force_range_normalized_min <= esa.force.force_range_normalized_max <= 1.0):
        errors.append("force_range_normalized min/max out of order or out of range.")

    if esa.target.object_id == "NONE" and esa.status == "ok":
        errors.append("target NONE requires status != ok (clarification_required/infeasible).")

    return ValidationResult(valid=len(errors) == 0, errors=errors)
