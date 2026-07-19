import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import mujoco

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
from executor.mujoco_handlers import build_mujoco_action_executor
from executor.state_machine import ExecutionState
from scripts.run_mujoco_vlm_executor import _render_observation
from sim.mujoco_scenario_execution_check import _load_scenario
from sim.mujoco_task_scenarios import SCENARIOS, Scenario


def _scenario_esa(scenario: Scenario) -> ExecutableSemanticAction:
    effect_object = (
        "NONE" if scenario.effect_object_id.lower() == "none" else scenario.effect_object_id
    )
    return ExecutableSemanticAction(
        action_type=ActionType[scenario.action_type.upper()],
        target=TargetRef(object_id=scenario.target_id, confidence=1.0),
        functional_region=FunctionalRegion(
            semantic_part=scenario.functional_part, part_confidence=1.0
        ),
        desired_effect=DesiredEffect(
            subject=scenario.target_id,
            predicate=DesiredEffectPredicate[scenario.effect_predicate.upper()],
            object=effect_object,
        ),
        contact=ContactStrategy(mode=ContactMode[scenario.contact_mode.upper()]),
        approach=ApproachGeometry(
            direction_object_frame=scenario.approach_direction,
            precontact_distance_m=scenario.precontact_distance_m,
        ),
        force=ForceStrategyOutput(objective=ForceStrategy[scenario.force_objective.upper()]),
        success_predicates=[Predicate[name.upper()] for name in scenario.success_predicates],
        failure_predicates=[Predicate[name.upper()] for name in scenario.failure_predicates],
        recovery={"default": RecoveryStrategy[scenario.recovery.upper()]},
    )


def _grasp_esa() -> ExecutableSemanticAction:
    return ExecutableSemanticAction(
        action_type=ActionType.GRASP_AND_LIFT,
        target=TargetRef(object_id="red_block", confidence=1.0),
        functional_region=FunctionalRegion(semantic_part="body", part_confidence=1.0),
        desired_effect=DesiredEffect(
            subject="red_block", predicate=DesiredEffectPredicate.HELD_BY, object="NONE"
        ),
        contact=ContactStrategy(mode=ContactMode.BILATERAL),
        approach=ApproachGeometry(
            direction_object_frame=(-1.0, 0.0, 0.0), precontact_distance_m=0.14
        ),
        force=ForceStrategyOutput(objective=ForceStrategy.MINIMUM_STABLE_FORCE),
        success_predicates=[
            Predicate.BILATERAL_CONTACT,
            Predicate.OBJECT_FOLLOWS_GRIPPER,
            Predicate.LIFT_HEIGHT_ABOVE_THRESHOLD,
        ],
        failure_predicates=[Predicate.OBJECT_DROPPED, Predicate.PERSISTENT_SLIP],
        recovery={"default": RecoveryStrategy.OPEN_AND_REGRASP},
    )


@pytest.mark.parametrize("scenario_name", ["peg_insertion"])
def test_typed_esa_dispatches_through_mujoco_adapter(scenario_name: str):
    model, data = _load_scenario(scenario_name)
    esa = _scenario_esa(SCENARIOS[scenario_name])

    result = build_mujoco_action_executor(model, data).execute(esa)

    assert result.success, (result.observed_predicates, result.details, result.events)
    assert result.final_state is ExecutionState.SUCCEEDED
    assert result.backend_kind == "kinematic_or_force_oracle"
    assert all(result.observed_predicates[p] for p in esa.success_predicates)


def test_typed_grasp_esa_drives_robot_arm_controller():
    scene = Path(__file__).resolve().parents[1] / "sim" / "mujoco_assets" / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    esa = _grasp_esa()

    result = build_mujoco_action_executor(model, data).execute(esa)

    assert result.success, (result.observed_predicates, result.details, result.events)
    assert result.backend_kind == "robot_arm_controller"
    assert result.details["force_strategy"] == "minimum_stable_force"
    assert result.details["gripper_close_command"] == [0.060, -0.060]


def test_web_free_blocks_scene_preserves_blue_block_pose_for_grasp():
    model, data = _load_scenario("free_blocks")
    esa = _scenario_esa(SCENARIOS["free_blocks"])

    result = build_mujoco_action_executor(model, data).execute(esa)

    assert result.success, (result.observed_predicates, result.details, result.events)
    assert result.backend_kind == "robot_arm_controller"
    assert result.details["outcome"] == "success"
    assert all(result.observed_predicates[p] for p in esa.success_predicates)


def test_typed_place_on_esa_drives_robot_arm_controller():
    model, data = _load_scenario("stack_blocks")
    esa = _scenario_esa(SCENARIOS["stack_blocks"])

    result = build_mujoco_action_executor(model, data).execute(esa)

    assert result.success, (result.observed_predicates, result.details, result.events)
    assert result.backend_kind == "robot_arm_controller"
    assert all(result.observed_predicates[p] for p in esa.success_predicates)


def test_typed_press_esa_drives_robot_arm_controller():
    model, data = _load_scenario("press_button")
    esa = _scenario_esa(SCENARIOS["press_button"])

    result = build_mujoco_action_executor(model, data).execute(esa)

    assert result.success, (result.observed_predicates, result.details, result.events)
    assert result.backend_kind == "robot_arm_controller"
    assert all(result.observed_predicates[p] for p in esa.success_predicates)


def test_typed_place_inside_esa_drives_robot_arm_controller():
    from sim.mujoco_task_scenarios import _configure_scene, _set_free_body_position

    scene = Path(__file__).resolve().parents[1] / "sim" / "mujoco_assets" / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    _configure_scene(model, data, SCENARIOS["place_inside_tray"])
    # The scenario's fixed red_block position blocks blue_block's default -x
    # grasp approach (see sim/motion_handlers.py module docstring); move it
    # clear so this test exercises the place_inside controller itself rather
    # than that separately-tracked reachability limitation.
    _set_free_body_position(model, data, "red_block_free", (-0.05, -0.45, 0.525))
    mujoco.mj_forward(model, data)
    esa = _scenario_esa(SCENARIOS["place_inside_tray"])

    result = build_mujoco_action_executor(model, data).execute(esa)

    assert result.success, (result.observed_predicates, result.details, result.events)
    assert result.backend_kind == "robot_arm_controller"
    assert all(result.observed_predicates[p] for p in esa.success_predicates)


def test_online_bridge_renders_rgb_and_perception_candidates():
    model, data = _load_scenario("press_button")

    image, objects = _render_observation(
        model, data, "press_button", width=160, height=120
    )

    assert image.size == (160, 120)
    object_ids = {record["object_id"] for record in objects}
    assert {"green_button", "button_panel"} <= object_ids
