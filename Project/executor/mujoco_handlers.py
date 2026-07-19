"""MuJoCo handlers adapting typed ESA fields to the current controllers.

``GraspAndLiftHandler``, ``PlaceOnHandler``, ``PlaceInsideHandler`` and
``PressHandler`` drive the robot arm through real IK (``sim.grasp_executor``
/ ``sim.motion_handlers``). The remaining handlers (PUSH, OPEN, INSERT, WIPE)
still wrap the scenario kinematic/force oracles -- real arm-driven versions
exist in ``sim.motion_handlers`` but are not yet reliable enough to wire in
here (see ``sim/motion_handlers.py`` module docstring for known issues);
their ``backend_kind`` exposes that they are environment checks, not arm
policies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import mujoco
import numpy as np

from esa.ontology import ActionType, ContactMode, ForceStrategy, Predicate, RecoveryStrategy
from esa.schema import ExecutableSemanticAction
from executor.state_machine import ActionExecutor, ActionHandler, ResolvedAction
from sim.arm_controller import PlaceResult
from sim.grasp_executor import GraspExecutor, GraspResult
from sim.motion_handlers import (
    PressResult,
    execute_place_inside_arm,
    execute_place_on_arm,
    execute_press_arm,
)
from sim.mujoco_scenario_execution_check import (
    _execute_drawer,
    _execute_insertion,
    _execute_push,
    _execute_wipe,
)
from sim.mujoco_task_predicates import button_activated, inside_tray, stack_stable


DEFAULT_OBJECT_BODY_ALIASES: dict[str, str] = {
    "square_hole": "square_hole_fixture",
    "obstacle": "obstacle_wall",
}


_GRIPPER_COMMAND_BY_FORCE = {
    # 0.060 is the measured contact threshold for the current finger/block geometry.
    ForceStrategy.FRAGILE_MINIMUM_CONTACT: (0.060, -0.060),
    ForceStrategy.HIGH_PRECISION_LOW_FORCE: (0.060, -0.060),
    ForceStrategy.MINIMUM_STABLE_FORCE: (0.060, -0.060),
    ForceStrategy.SOFT_COMPLIANCE: (0.060, -0.060),
    ForceStrategy.RIGID_MODERATE_FORCE: (0.062, -0.062),
    ForceStrategy.ADAPTIVE_SLIP_RESPONSE: (0.063, -0.063),
    ForceStrategy.HIGH_FORCE_STABLE: (0.065, -0.065),
}


def _body_name(name: str, aliases: Mapping[str, str]) -> str:
    return aliases.get(name, name)


def _body_id(model: mujoco.MjModel, name: str, aliases: Mapping[str, str]) -> int:
    resolved_name = _body_name(name, aliases)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, resolved_name)
    if body_id < 0:
        raise ValueError(f"MuJoCo body not found for object {name!r} (resolved={resolved_name!r})")
    return body_id


def _effect_name(esa: ExecutableSemanticAction) -> str | None:
    name = esa.desired_effect.object
    return None if name.upper() == "NONE" else name


@dataclass
class GraspAndLiftHandler:
    model: mujoco.MjModel
    data: mujoco.MjData
    object_body_aliases: Mapping[str, str] = field(default_factory=dict)
    action_type: ActionType = field(init=False, default=ActionType.GRASP_AND_LIFT)
    name: str = field(init=False, default="mujoco_grasp_and_lift")
    backend_kind: str = field(init=False, default="robot_arm_controller")
    _executor: GraspExecutor = field(init=False)
    _result: GraspResult | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self._executor = GraspExecutor(self.model, self.data)

    def resolve(self, esa: ExecutableSemanticAction) -> ResolvedAction:
        if esa.contact.mode not in {
            ContactMode.PINCH,
            ContactMode.BILATERAL,
            ContactMode.ENVELOPING,
        }:
            raise ValueError(f"side-grasp controller cannot execute {esa.contact.mode.name}")
        if esa.force.objective not in _GRIPPER_COMMAND_BY_FORCE:
            raise ValueError(f"side-grasp controller cannot execute {esa.force.objective.name}")
        direction = np.asarray(esa.approach.direction_object_frame, dtype=float)
        if not np.allclose(direction, (-1.0, 0.0, 0.0), atol=0.15):
            raise ValueError(
                "current side-grasp controller only supports approach direction [-1, 0, 0]"
            )
        target_name = _body_name(esa.target.object_id, self.object_body_aliases)
        return ResolvedAction(
            esa,
            _body_id(self.model, esa.target.object_id, self.object_body_aliases),
            metadata={"target_name": target_name},
        )

    def plan(self, action: ResolvedAction) -> Sequence[str]:
        return ("reachability_pregrasp_grasp_lift",)

    def execute_phase(self, phase: str, action: ResolvedAction) -> None:
        if phase != "reachability_pregrasp_grasp_lift":
            raise ValueError(f"unknown grasp phase: {phase}")
        self._result = self._executor.execute_grasp(
            str(action.metadata["target_name"]),
            pregrasp_distance_m=action.esa.approach.precontact_distance_m,
            gripper_close=_GRIPPER_COMMAND_BY_FORCE[action.esa.force.objective],
            reset_scene=False,
        )

    def observe(self, action: ResolvedAction) -> tuple[Mapping[Predicate, bool], Mapping[str, Any]]:
        if self._result is None:
            raise RuntimeError("grasp has not executed")
        r = self._result
        observed = {
            Predicate.BILATERAL_CONTACT: r.predicates["bilateral_contact"],
            Predicate.OBJECT_FOLLOWS_GRIPPER: r.predicates["object_follows_gripper"],
            Predicate.LIFT_HEIGHT_ABOVE_THRESHOLD: r.predicates["lift_height_above_threshold"],
            Predicate.OBJECT_DROPPED: r.predicates["object_dropped"],
            Predicate.UNREACHABLE: r.outcome == "unreachable",
            Predicate.WRONG_CONTACT: "wrong_contact" in r.fired_failure_predicates,
            Predicate.PERSISTENT_SLIP: "persistent_slip" in r.fired_failure_predicates,
        }
        return observed, {
            "outcome": r.outcome,
            "reason": r.reason,
            "lift_height_m": r.block_lift_height_m,
            "approach_direction": r.approach_direction,
            "grasp_ik_pos_err_mm": r.grasp_ik_pos_err_mm,
            "force_strategy": action.esa.force.objective.name.lower(),
            "gripper_close_command": list(
                _GRIPPER_COMMAND_BY_FORCE[action.esa.force.objective]
            ),
        }

    def recover(self, action: ResolvedAction, strategy: RecoveryStrategy) -> bool:
        # execute_grasp resets the scene, so these strategies can safely retry once.
        return strategy in {
            RecoveryStrategy.RETRY_SAME_POSE,
            RecoveryStrategy.OPEN_AND_REGRASP,
            RecoveryStrategy.RETURN_TO_PREGRASP,
        }


@dataclass
class PlaceOnHandler:
    """Grasp the target block and stack it on the effect object via real IK
    (``sim.motion_handlers.execute_place_on_arm``), instead of teleporting it."""

    model: mujoco.MjModel
    data: mujoco.MjData
    object_body_aliases: Mapping[str, str] = field(default_factory=dict)
    action_type: ActionType = field(init=False, default=ActionType.PLACE_ON)
    name: str = field(init=False, default="mujoco_place_on")
    backend_kind: str = field(init=False, default="robot_arm_controller")
    _result: PlaceResult | None = field(init=False, default=None)

    def resolve(self, esa: ExecutableSemanticAction) -> ResolvedAction:
        support_name = _effect_name(esa)
        if support_name is None:
            raise ValueError("PLACE_ON requires desired_effect.object")
        target_name = _body_name(esa.target.object_id, self.object_body_aliases)
        support_name = _body_name(support_name, self.object_body_aliases)
        return ResolvedAction(
            esa,
            _body_id(self.model, esa.target.object_id, self.object_body_aliases),
            _body_id(self.model, support_name, {}),
            metadata={"target_name": target_name, "support_name": support_name},
        )

    def plan(self, action: ResolvedAction) -> Sequence[str]:
        return ("grasp_lift_carry_lower_release",)

    def execute_phase(self, phase: str, action: ResolvedAction) -> None:
        if phase != "grasp_lift_carry_lower_release":
            raise ValueError(f"unknown place_on phase: {phase}")
        self._result = execute_place_on_arm(
            self.model, self.data,
            str(action.metadata["target_name"]), str(action.metadata["support_name"]),
        )

    def observe(self, action: ResolvedAction) -> tuple[Mapping[Predicate, bool], Mapping[str, Any]]:
        if self._result is None:
            raise RuntimeError("place_on has not executed")
        r = self._result
        stable = r.success and stack_stable(
            self.model, self.data, str(action.metadata["target_name"]), str(action.metadata["support_name"])
        )
        observed = {
            Predicate.STACK_STABLE: stable,
            Predicate.POSE_ALIGNED: stable,
            Predicate.OBJECT_RELEASED: r.success,
            Predicate.UNREACHABLE: r.outcome == "unreachable",
            Predicate.WRONG_CONTACT: r.outcome == "grasp_failure" and not r.bilateral_contact,
        }
        return observed, {"outcome": r.outcome, "final_object_pos": r.final_object_pos, "reason": r.reason}

    def recover(self, action: ResolvedAction, strategy: RecoveryStrategy) -> bool:
        return strategy in {RecoveryStrategy.RETRY_SAME_POSE, RecoveryStrategy.OPEN_AND_REGRASP}


@dataclass
class PlaceInsideHandler:
    """Grasp the target block and place it inside a container via real IK
    (``sim.motion_handlers.execute_place_inside_arm``)."""

    model: mujoco.MjModel
    data: mujoco.MjData
    object_body_aliases: Mapping[str, str] = field(default_factory=dict)
    action_type: ActionType = field(init=False, default=ActionType.PLACE_INSIDE)
    name: str = field(init=False, default="mujoco_place_inside")
    backend_kind: str = field(init=False, default="robot_arm_controller")
    _result: PlaceResult | None = field(init=False, default=None)

    def resolve(self, esa: ExecutableSemanticAction) -> ResolvedAction:
        container_name = _effect_name(esa)
        if container_name is None:
            raise ValueError("PLACE_INSIDE requires desired_effect.object")
        target_name = _body_name(esa.target.object_id, self.object_body_aliases)
        container_name = _body_name(container_name, self.object_body_aliases)
        return ResolvedAction(
            esa,
            _body_id(self.model, esa.target.object_id, self.object_body_aliases),
            _body_id(self.model, container_name, {}),
            metadata={"target_name": target_name, "container_name": container_name},
        )

    def plan(self, action: ResolvedAction) -> Sequence[str]:
        return ("grasp_lift_carry_lower_release",)

    def execute_phase(self, phase: str, action: ResolvedAction) -> None:
        if phase != "grasp_lift_carry_lower_release":
            raise ValueError(f"unknown place_inside phase: {phase}")
        self._result = execute_place_inside_arm(
            self.model, self.data,
            str(action.metadata["target_name"]), str(action.metadata["container_name"]),
        )

    def observe(self, action: ResolvedAction) -> tuple[Mapping[Predicate, bool], Mapping[str, Any]]:
        if self._result is None:
            raise RuntimeError("place_inside has not executed")
        r = self._result
        inside = r.success and inside_tray(
            self.model, self.data, str(action.metadata["target_name"]), str(action.metadata["container_name"])
        )
        observed = {
            Predicate.INSIDE_TARGET: inside,
            Predicate.OBJECT_RELEASED: r.success,
            Predicate.UNREACHABLE: r.outcome == "unreachable",
            Predicate.WRONG_CONTACT: r.outcome == "grasp_failure" and not r.bilateral_contact,
            Predicate.OBJECT_DROPPED: r.success and not inside,
        }
        return observed, {"outcome": r.outcome, "final_object_pos": r.final_object_pos, "reason": r.reason}

    def recover(self, action: ResolvedAction, strategy: RecoveryStrategy) -> bool:
        return strategy in {RecoveryStrategy.RETRY_SAME_POSE, RecoveryStrategy.OPEN_AND_REGRASP}


@dataclass
class PressHandler:
    """Press the button via real IK (``sim.motion_handlers.execute_press_arm``),
    which searches nearby approach tilts since true top-down is kinematically
    unreachable for this arm (see that function's docstring). Only supports
    the scene's one button fixture, like the oracle handler it replaces."""

    model: mujoco.MjModel
    data: mujoco.MjData
    object_body_aliases: Mapping[str, str] = field(default_factory=dict)
    action_type: ActionType = field(init=False, default=ActionType.PRESS)
    name: str = field(init=False, default="mujoco_press")
    backend_kind: str = field(init=False, default="robot_arm_controller")
    _result: PressResult | None = field(init=False, default=None)

    def resolve(self, esa: ExecutableSemanticAction) -> ResolvedAction:
        if esa.target.object_id != "green_button":
            raise ValueError(
                f"press controller only supports target 'green_button', got {esa.target.object_id!r}"
            )
        return ResolvedAction(
            esa,
            _body_id(self.model, "green_button", {}),
            metadata={"button_geom": "green_button_geom", "press_joint": "green_button_joint"},
        )

    def plan(self, action: ResolvedAction) -> Sequence[str]:
        return ("approach_press_retract",)

    def execute_phase(self, phase: str, action: ResolvedAction) -> None:
        if phase != "approach_press_retract":
            raise ValueError(f"unknown press phase: {phase}")
        self._result = execute_press_arm(
            self.model, self.data,
            str(action.metadata["button_geom"]), str(action.metadata["press_joint"]),
        )

    def observe(self, action: ResolvedAction) -> tuple[Mapping[Predicate, bool], Mapping[str, Any]]:
        if self._result is None:
            raise RuntimeError("press has not executed")
        r = self._result
        activated = r.success and button_activated(
            self.model, self.data, str(action.metadata["press_joint"])
        )
        observed = {
            Predicate.BUTTON_TRAVEL_REACHED: activated,
            Predicate.BUTTON_ACTIVATED: activated,
            Predicate.UNREACHABLE: r.outcome == "unreachable",
        }
        return observed, {"outcome": r.outcome, "joint_travel_m": r.joint_travel_m, "reason": r.reason}

    def recover(self, action: ResolvedAction, strategy: RecoveryStrategy) -> bool:
        return strategy in {RecoveryStrategy.RETRY_SAME_POSE, RecoveryStrategy.RETURN_TO_PREGRASP}


_OracleFn = Callable[[mujoco.MjModel, mujoco.MjData, ResolvedAction], dict]


@dataclass
class OracleActionHandler:
    """Adapter for existing scenario checks; not a robot-arm trajectory controller."""

    model: mujoco.MjModel
    data: mujoco.MjData
    action_type: ActionType
    execute_fn: _OracleFn
    predicate_adapter: Callable[[dict], Mapping[Predicate, bool]]
    phase_names: tuple[str, ...]
    name: str
    object_body_aliases: Mapping[str, str] = field(default_factory=dict)
    backend_kind: str = field(init=False, default="kinematic_or_force_oracle")
    _raw_result: dict | None = field(init=False, default=None)

    def resolve(self, esa: ExecutableSemanticAction) -> ResolvedAction:
        target_name = _body_name(esa.target.object_id, self.object_body_aliases)
        target = _body_id(self.model, esa.target.object_id, self.object_body_aliases)
        effect_name = _effect_name(esa)
        resolved_effect_name = (
            _body_name(effect_name, self.object_body_aliases) if effect_name else None
        )
        effect = (
            _body_id(self.model, effect_name, self.object_body_aliases) if effect_name else None
        )
        return ResolvedAction(
            esa,
            target,
            effect,
            {"target_name": target_name, "effect_object_name": resolved_effect_name},
        )

    def plan(self, action: ResolvedAction) -> Sequence[str]:
        # Existing oracle function owns its internal substeps; the name exposes intent in the event log.
        return ("/".join(self.phase_names),)

    def execute_phase(self, phase: str, action: ResolvedAction) -> None:
        expected = "/".join(self.phase_names)
        if phase != expected:
            raise ValueError(f"unknown oracle phase: {phase}")
        self._raw_result = self.execute_fn(self.model, self.data, action)

    def observe(self, action: ResolvedAction) -> tuple[Mapping[Predicate, bool], Mapping[str, Any]]:
        if self._raw_result is None:
            raise RuntimeError("oracle action has not executed")
        return self.predicate_adapter(self._raw_result), {"oracle_result": dict(self._raw_result)}

    def recover(self, action: ResolvedAction, strategy: RecoveryStrategy) -> bool:
        # Oracle transports are deterministic environment tests and do not model recovery motions.
        return False


def _same(value: bool, *predicates: Predicate) -> dict[Predicate, bool]:
    return {predicate: value for predicate in predicates}


def _names(action: ResolvedAction) -> tuple[str, str]:
    target = str(action.metadata["target_name"])
    effect = action.metadata.get("effect_object_name")
    if not effect:
        raise ValueError(f"{action.esa.action_type.name} requires desired_effect.object")
    return target, str(effect)


def _require_target(action: ResolvedAction, expected: str) -> None:
    actual = str(action.metadata["target_name"])
    if actual != expected:
        raise ValueError(f"current oracle expects target {expected!r}, got {actual!r}")


def _execute_known_drawer(
    model: mujoco.MjModel, data: mujoco.MjData, action: ResolvedAction
) -> dict:
    _require_target(action, "drawer")
    return _execute_drawer(model, data)


def default_mujoco_handlers(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    object_body_aliases: Mapping[str, str] | None = None,
) -> list[ActionHandler]:
    """Return handlers supported by the current shared MuJoCo scene."""

    aliases = {**DEFAULT_OBJECT_BODY_ALIASES, **(object_body_aliases or {})}
    return [
        GraspAndLiftHandler(model, data, aliases),
        PlaceOnHandler(model, data, aliases),
        PlaceInsideHandler(model, data, aliases),
        OracleActionHandler(
            model, data, ActionType.PUSH,
            lambda m, d, a: _execute_push(m, d, *_names(a)),
            lambda r: _same(bool(r["target_zone_reached"]), Predicate.TARGET_ZONE_REACHED),
            ("approach", "push", "verify_zone"), "mujoco_push_oracle", aliases,
        ),
        PressHandler(model, data, aliases),
        OracleActionHandler(
            model, data, ActionType.OPEN,
            _execute_known_drawer,
            lambda r: _same(bool(r["drawer_open"]), Predicate.DRAWER_OPEN_DISTANCE_REACHED),
            ("contact_handle", "pull", "verify_open"), "mujoco_open_oracle", aliases,
        ),
        OracleActionHandler(
            model, data, ActionType.INSERT,
            lambda m, d, a: _execute_insertion(m, d, *_names(a)),
            lambda r: _same(
                bool(r["inserted_depth_reached"]),
                Predicate.POSE_ALIGNED,
                Predicate.INSERTED_DEPTH_REACHED,
            ),
            ("transport", "align", "insert"), "mujoco_insert_oracle", aliases,
        ),
        OracleActionHandler(
            model, data, ActionType.WIPE,
            lambda m, d, a: _execute_wipe(m, d, *_names(a)),
            lambda r: _same(bool(r["surface_coverage_reached"]), Predicate.SURFACE_COVERAGE_REACHED),
            ("contact_surface", "raster_wipe", "verify_coverage"), "mujoco_wipe_oracle", aliases,
        ),
    ]


def build_mujoco_action_executor(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    max_recovery_attempts: int = 1,
    object_body_aliases: Mapping[str, str] | None = None,
) -> ActionExecutor:
    """Convenience bridge: ``compile_esa(...)`` output -> MuJoCo handlers."""

    return ActionExecutor(
        default_mujoco_handlers(model, data, object_body_aliases), max_recovery_attempts
    )
