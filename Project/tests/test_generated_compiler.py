import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from esa.generated_compiler import compile_generated_executable
from esa.ontology import ActionType, Predicate
from esa.validator import validate_esa


def _generated_grasp() -> dict:
    return {
        "target_object_id": "red_block",
        "target_confidence": 0.92,
        "action_type": "grasp_and_lift",
        "functional_region": {"semantic_part": "body"},
        "contact": {"mode": "bilateral"},
        "force": {"objective": "minimum_stable_force"},
        "desired_effect": {"predicate": "held_by", "object": "NONE"},
        "approach": {
            "direction_object_frame": [-2.0, 0.0, 0.0],
            "precontact_distance_m": 0.14,
        },
        "success_predicates": ["object_follows_gripper", "bilateral_contact"],
        "failure_predicates": ["object_dropped", "persistent_slip"],
        "recovery": {"default": "open_and_regrasp"},
    }


def test_generated_json_compiles_to_executor_contract():
    esa = compile_generated_executable(
        _generated_grasp(), ["red_block", "blue_block"]
    )

    assert esa.action_type is ActionType.GRASP_AND_LIFT
    assert esa.target.object_id == "red_block"
    assert esa.approach.direction_object_frame == (-1.0, 0.0, 0.0)
    assert Predicate.OBJECT_FOLLOWS_GRIPPER in esa.success_predicates
    assert validate_esa(esa).valid


def test_generated_json_rejects_target_outside_perception_candidates():
    parsed = _generated_grasp()
    parsed["target_object_id"] = "invented_object"

    with pytest.raises(ValueError, match="detected object IDs"):
        compile_generated_executable(parsed, ["red_block"])


def test_generated_json_rejects_overlapping_predicates():
    parsed = deepcopy(_generated_grasp())
    parsed["failure_predicates"].append("object_follows_gripper")

    with pytest.raises(ValueError, match="겹침"):
        compile_generated_executable(parsed, ["red_block"])
