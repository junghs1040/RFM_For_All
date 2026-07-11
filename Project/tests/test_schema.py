import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from esa.ontology import (
    ActionType,
    ContactMode,
    DesiredEffectPredicate,
    ForceStrategy,
    Predicate,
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


def _base_grasp_esa(**overrides) -> ExecutableSemanticAction:
    defaults = dict(
        action_type=ActionType.GRASP_AND_LIFT,
        target=TargetRef(object_id="apple_2", confidence=0.9),
        functional_region=FunctionalRegion(semantic_part="lateral_surface", part_confidence=0.8),
        desired_effect=DesiredEffect(
            subject="apple_2", predicate=DesiredEffectPredicate.HELD_BY, object="gripper_1"
        ),
        contact=ContactStrategy(mode=ContactMode.BILATERAL),
        approach=ApproachGeometry(direction_object_frame=(-1.0, 0.0, 0.0), precontact_distance_m=0.08),
        force=ForceStrategyOutput(objective=ForceStrategy.MINIMUM_STABLE_FORCE),
        success_predicates=[Predicate.OBJECT_FOLLOWS_GRIPPER, Predicate.BILATERAL_CONTACT],
    )
    defaults.update(overrides)
    return ExecutableSemanticAction(**defaults)


def test_valid_grasp_esa_passes_validation():
    esa = _base_grasp_esa()
    result = validate_esa(esa)
    assert result.valid, result.errors


def test_grasp_without_functional_region_fails():
    esa = _base_grasp_esa(functional_region=None)
    result = validate_esa(esa)
    assert not result.valid
    assert any("functional_region" in e for e in result.errors)


def test_grasp_without_follow_predicate_fails():
    esa = _base_grasp_esa(success_predicates=[Predicate.BILATERAL_CONTACT])
    result = validate_esa(esa)
    assert not result.valid
    assert any("OBJECT_FOLLOWS_GRIPPER" in e for e in result.errors)


def test_non_contact_with_force_fails():
    esa = _base_grasp_esa(
        action_type=ActionType.PRESS,
        contact=ContactStrategy(mode=ContactMode.NON_CONTACT),
        force=ForceStrategyOutput(objective=ForceStrategy.MINIMUM_STABLE_FORCE),
    )
    result = validate_esa(esa)
    assert not result.valid
    assert any("NON_CONTACT" in e for e in result.errors)


def test_none_target_requires_non_ok_status():
    esa = _base_grasp_esa(target=TargetRef(object_id="NONE", confidence=0.1), status="ok")
    result = validate_esa(esa)
    assert not result.valid


def test_schema_rejects_out_of_range_confidence():
    with pytest.raises(Exception):
        TargetRef(object_id="apple_2", confidence=1.5)
