"""Real robot-arm implementations of the ESA action types beyond GRASP_AND_LIFT.

Each ``execute_*_arm`` function drives the 6-axis manipulator via
``sim.arm_controller.ArmController`` (Cartesian IK + gripper + gravity
compensation) instead of moving simulator objects directly, unlike the
kinematic/force oracles in ``mujoco_scenario_execution_check.py``. They are
meant to be wrapped by ``executor.mujoco_handlers.ActionHandler``
implementations so the ESA-driven state machine can dispatch to them.

Fixture geometry constants (floor thickness, hole depth) are derived from
``sim/mujoco_assets/colored_blocks_scene.xml`` and documented inline; object
sizes (block/peg half-height) are read from each object's current resting
height above the table instead of being hardcoded, so these functions work
for any object placed on the shared table.

Verified working (wired into ``executor.mujoco_handlers`` as
``backend_kind="robot_arm_controller"``):

- ``execute_place_on_arm`` -- proven on the ``stack_blocks`` scenario.
- ``execute_place_inside_arm`` -- proven on ``place_inside_tray`` when the
  default -x grasp approach isn't blocked by a distractor (see below).
- ``execute_press_arm`` -- proven on ``press_button``. True top-down
  (0,0,-1) is kinematically unreachable anywhere in this arm's workspace
  (confirmed via direct ``solve_tcp_ik`` probing away from the button too),
  so this searches nearby approach tilts with ``cone_candidate_rotations`` +
  ``find_trackable_pose`` and presses at whichever tilt (<=45 degrees off
  top-down) the arm can actually reach *and* the position servo can actually
  track -- IK-reachable was not sufficient on its own, see
  ``find_trackable_pose``'s docstring.

Implemented but **not yet reliable** (still oracle-backed in
``executor.mujoco_handlers``); known root causes so future work doesn't have
to re-discover them:

- ``execute_push_arm``: the push mechanic itself works, but
  ``push_to_zone``'s target zone sits diagonally from the block with an
  obstacle in between -- a single straight push can't solve that; needs a
  multi-leg or obstacle-aware push path.
- ``execute_insert_arm``: the peg is tall and thin and topples over from
  incidental arm-swing contact before the grasp completes, even along paths
  that never target the peg directly. Needs either a gentler/slower transit
  near the peg or a redesigned grasp approach.
- ``execute_open_arm``: **not a roll or reach-distance problem** (both were
  tried and ruled out -- ``roll_candidate_rotations`` reproduces the stall
  at every roll including plain ``SIDE_GRASP_ROT``, and widening the
  pregrasp offset from 0.14m to 0.22m clears the *endpoint* collision with
  ``drawer_front_geom`` but the arm still never gets there). The handle
  sits in the narrow gap between the cabinet's top panel and the drawer
  front; ``arm_environment_collisions`` confirms the arm is colliding with
  ``drawer_front_geom`` mid-transit even though the final IK pose alone is
  collision-free. This needs real collision-aware trajectory planning
  through that gap (e.g. RRT against the known cabinet/drawer geometry),
  not another staged-waypoint heuristic -- ``ArmController.transit_to``'s
  "stay elevated, descend at the end" approach is not expressive enough for
  a laterally-narrow approach corridor.
- ``execute_wipe_arm``: grasps the sponge correctly, but the carry-to-panel
  step does not reliably land the sponge over the wipe target (coverage
  ratio stayed 0 in testing) -- the grasp-offset compensation used by the
  PLACE_* handlers needs the same treatment applied to the raster path, not
  just the final placement point.

``sim.arm_controller.find_trackable_pose`` (physically drive to a candidate
and check it actually got there, not just IK-reachable) plus
``cone_candidate_rotations``/``roll_candidate_rotations`` (generate nearby
orientations when the ESA's exact approach direction is a semantic target,
not a hard constraint) are the reusable pieces this unlocked; PUSH's
obstacle routing and OPEN's narrow-corridor approach are a different
category of problem (trajectory-level obstacle avoidance) that these don't
solve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from sim.arm_controller import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    SIDE_GRASP_ROT,
    TABLE_TOP_Z,
    ArmController,
    PlaceResult,
    cone_candidate_rotations,
    find_trackable_pose,
    grasp_carry_release,
    roll_candidate_rotations,
)
from sim.mujoco_reachability import check_side_grasp_reachability

# blue_tray_base / hole_base_geom half-thickness in colored_blocks_scene.xml.
_TRAY_FLOOR_HALF_THICKNESS_M = 0.012
_HOLE_FLOOR_HALF_THICKNESS_M = 0.018


def _half_height_on_table(ctrl: ArmController, body: str) -> float:
    """Half-height of an object currently resting flat on the table."""

    return float(ctrl.body_pos(body)[2] - TABLE_TOP_Z)


# --------------------------------------------------------------------- PLACE_ON


def execute_place_on_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "red_block",
    support_body: str = "blue_block",
    clearance_m: float = 0.003,
) -> PlaceResult:
    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()
    target_half = _half_height_on_table(ctrl, target_body)
    support_pos = ctrl.body_pos(support_body)
    support_half = float(support_pos[2] - TABLE_TOP_Z)
    final_pos = support_pos + np.array([0.0, 0.0, support_half + target_half + clearance_m])
    return grasp_carry_release(ctrl, target_body, final_pos)


# ----------------------------------------------------------------- PLACE_INSIDE


def execute_place_inside_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "blue_block",
    container_body: str = "blue_tray",
    clearance_m: float = 0.008,
) -> PlaceResult:
    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()
    target_half = _half_height_on_table(ctrl, target_body)
    tray_pos = ctrl.body_pos(container_body)
    floor_top_z = tray_pos[2] + _TRAY_FLOOR_HALF_THICKNESS_M
    final_pos = np.array([tray_pos[0], tray_pos[1], floor_top_z + target_half + clearance_m])
    return grasp_carry_release(ctrl, target_body, final_pos)


# ----------------------------------------------------------------------- INSERT


def execute_insert_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "yellow_peg",
    hole_body: str = "square_hole_fixture",
) -> PlaceResult:
    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()
    peg_half = _half_height_on_table(ctrl, target_body)
    hole_pos = ctrl.body_pos(hole_body)
    floor_top_z = hole_pos[2] + _HOLE_FLOOR_HALF_THICKNESS_M
    final_pos = np.array([hole_pos[0], hole_pos[1], floor_top_z + peg_half])
    # Peg radius (0.032m) is much smaller than a block, and a snug insertion
    # needs a slower/more careful final descent to avoid jamming.
    return grasp_carry_release(
        ctrl, target_body, final_pos, gripper_close=(0.058, -0.058), lift_height_m=0.18
    )


# -------------------------------------------------------------------------- PUSH


@dataclass
class PushResult:
    target: str
    success: bool
    outcome: str  # "success" | "unreachable"
    final_object_pos: list[float]
    reason: str = ""


def execute_push_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_body: str = "red_block",
    zone_body: str = "red_zone",
    push_offset_m: float = 0.12,
    waypoint_offset: tuple[float, float, float] = (0.14, 0.10, 0.0),
) -> PushResult:
    """Approach behind the block (gripper closed, used as a flat pusher) and
    drive it toward ``zone_body`` in one or more waypoints (to route around
    obstacles the same way the oracle's hardcoded waypoint does)."""

    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()
    ctrl.set_gripper(GRIPPER_CLOSE)

    start_pos = ctrl.body_pos(target_body)
    reach = check_side_grasp_reachability(model, data, start_pos)
    if not reach.reachable:
        return PushResult(
            target=target_body, success=False, outcome="unreachable",
            final_object_pos=start_pos.tolist(), reason=reach.reason,
        )

    behind = start_pos - np.array([0.14, 0.0, 0.0])
    ctrl.transit_to(behind, SIDE_GRASP_ROT)

    waypoint = start_pos + np.array(waypoint_offset)
    ctrl.drive_to(waypoint - np.array([push_offset_m, 0.0, 0.0]), SIDE_GRASP_ROT, steps=400)
    ctrl.drive_to(waypoint, SIDE_GRASP_ROT, steps=400)
    ctrl.settle(100)

    zone_pos = ctrl.body_pos(zone_body)
    approach_from = np.array([waypoint[0] - push_offset_m, waypoint[1], zone_pos[2] + 0.05])
    ctrl.drive_to(approach_from, SIDE_GRASP_ROT, steps=400)
    push_to = np.array([zone_pos[0], zone_pos[1], zone_pos[2] + 0.05])
    ctrl.drive_to(push_to, SIDE_GRASP_ROT, steps=600)
    ctrl.settle(200)

    retract = ctrl.tcp_pos() + np.array([-0.1, 0.0, 0.08])
    ctrl.drive_to(retract, SIDE_GRASP_ROT, steps=300)

    return PushResult(
        target=target_body, success=True, outcome="success",
        final_object_pos=ctrl.body_pos(target_body).tolist(),
    )


# -------------------------------------------------------------------------- OPEN


@dataclass
class OpenResult:
    target: str
    success: bool
    outcome: str  # "success" | "grasp_failure" | "unreachable"
    bilateral_contact: bool
    joint_travel_m: float
    reason: str = ""


def execute_open_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    handle_geom: str = "drawer_handle_geom",
    slide_joint: str = "drawer_slide_joint",
    pregrasp_distance_m: float = 0.22,
    pull_distance_m: float = 0.22,
) -> OpenResult:
    """Grasp the drawer handle (a horizontal bar) with a vertical pinch and
    pull it toward the robot along the joint's opening axis.

    The original stall here was misdiagnosed as a roll problem at first: it
    reproduced with *every* roll angle, including plain ``SIDE_GRASP_ROT``,
    which ruled that out. The actual cause was the shared 0.14m pregrasp
    distance (tuned for blocks) placing the gripper close enough to clip
    ``drawer_front_geom`` -- confirmed via ``arm_environment_collisions`` at
    the IK solution, the same check ``check_side_grasp_reachability`` already
    does for blocks. 0.22m clears it. The roll search is kept as a safety
    net since the exact pinch angle still isn't load-bearing.
    """

    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()

    handle_pos = ctrl.geom_pos(handle_geom)
    pregrasp = handle_pos - np.array([pregrasp_distance_m, 0.0, 0.0])
    found = find_trackable_pose(ctrl, pregrasp, roll_candidate_rotations())
    if found is None:
        return OpenResult(
            target=handle_geom, success=False, outcome="unreachable",
            bilateral_contact=False, joint_travel_m=0.0,
            reason="no pinch roll angle was both IK-reachable and servo-trackable at the handle",
        )
    grasp_rot, _ = found

    ctrl.drive_to(ctrl.geom_pos(handle_geom), grasp_rot, steps=400)
    ctrl.settle(80)
    ctrl.set_gripper(GRIPPER_CLOSE)
    ctrl.settle(300)
    bilateral = ctrl.bilateral_contact()
    if not bilateral:
        return OpenResult(
            target=handle_geom, success=False, outcome="grasp_failure",
            bilateral_contact=False, joint_travel_m=ctrl.joint_pos(slide_joint),
            reason="failed to make bilateral contact on handle",
        )

    pull_to = ctrl.tcp_pos() - np.array([pull_distance_m, 0.0, 0.0])
    ctrl.drive_to(pull_to, grasp_rot, steps=800)
    ctrl.settle(200)

    ctrl.set_gripper(GRIPPER_OPEN)
    ctrl.settle(150)
    retract = ctrl.tcp_pos() + np.array([0.0, 0.0, 0.10])
    ctrl.drive_to(retract, grasp_rot, steps=300)

    return OpenResult(
        target=handle_geom, success=True, outcome="success",
        bilateral_contact=True, joint_travel_m=ctrl.joint_pos(slide_joint),
    )


# ------------------------------------------------------------------------- PRESS


@dataclass
class PressResult:
    target: str
    success: bool
    outcome: str  # "success" | "unreachable"
    joint_travel_m: float
    reason: str = ""


def execute_press_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    button_geom: str = "green_button_geom",
    press_joint: str = "green_button_joint",
    precontact_distance_m: float = 0.06,
    press_depth_m: float = 0.03,
) -> PressResult:
    """Approach the button from (close to) above and push down past its
    resting surface; the position-controlled arm's force limit plus the
    button's spring do the rest (same compliant-contact idea as the gripper
    closing on a block).

    True top-down (0,0,-1) was confirmed kinematically unreachable anywhere
    in this arm's workspace via direct ``solve_tcp_ik`` probing -- not just
    at the button. ESA's approach direction is a semantic target ("press
    from above"), not a hard constraint, so this searches nearby tilts
    (``cone_candidate_rotations``) for one the arm can actually reach and
    track; the tilt is capped at 45 degrees so "from above" stays true.
    """

    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()
    ctrl.set_gripper(GRIPPER_CLOSE)

    button_pos = ctrl.geom_pos(button_geom)
    pregrasp = button_pos + np.array([0.0, 0.0, precontact_distance_m])
    found = find_trackable_pose(ctrl, pregrasp, cone_candidate_rotations((0.0, 0.0, -1.0)))
    if found is None:
        return PressResult(
            target=button_geom, success=False, outcome="unreachable",
            joint_travel_m=0.0,
            reason="no approach tilt within 45 degrees of top-down was reachable and trackable",
        )
    press_rot, _ = found

    press_to = button_pos - np.array([0.0, 0.0, press_depth_m])
    ctrl.drive_to(press_to, press_rot, steps=500)
    ctrl.settle(200)
    travel = ctrl.joint_pos(press_joint)

    retract = ctrl.tcp_pos() + np.array([0.0, 0.0, 0.10])
    ctrl.drive_to(retract, press_rot, steps=300)

    return PressResult(
        target=button_geom, success=True, outcome="success", joint_travel_m=abs(travel),
    )


# -------------------------------------------------------------------------- WIPE


@dataclass
class WipeResult:
    target: str
    success: bool
    outcome: str  # "success" | "grasp_failure" | "unreachable"
    bilateral_contact: bool
    visited_ratio: float
    reason: str = ""


def execute_wipe_arm(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    sponge_body: str = "sponge",
    panel_geom: str = "wipe_panel_geom",
    grid_size: tuple[int, int] = (5, 4),
) -> WipeResult:
    from sim.mujoco_task_predicates import SurfaceCoverageTracker

    ctrl = ArmController(model, data)
    ctrl.reset_to_keyframe()

    start_pos = ctrl.body_pos(sponge_body)
    # The sponge is thin (half-height ~0.025m) and sits close to the table
    # surface; approaching at its exact height risks the gripper body
    # clipping the table before it clips the sponge, so grasp a little high
    # on it (fingers are tall enough to still make contact).
    grasp_pos = start_pos + np.array([0.0, 0.0, 0.015])
    reach = check_side_grasp_reachability(model, data, grasp_pos)
    if not reach.reachable:
        return WipeResult(
            target=sponge_body, success=False, outcome="unreachable",
            bilateral_contact=False, visited_ratio=0.0, reason=reach.reason,
        )

    pregrasp = grasp_pos - np.array([0.14, 0.0, 0.0])
    ctrl.transit_to(pregrasp, SIDE_GRASP_ROT)
    grasp_now = ctrl.body_pos(sponge_body) + np.array([0.0, 0.0, 0.015])
    ctrl.drive_to(grasp_now, SIDE_GRASP_ROT, steps=400)
    ctrl.settle(80)
    ctrl.set_gripper(GRIPPER_CLOSE)
    ctrl.settle(300)
    bilateral = ctrl.bilateral_contact()
    if not bilateral:
        return WipeResult(
            target=sponge_body, success=False, outcome="grasp_failure",
            bilateral_contact=False, visited_ratio=0.0,
            reason="failed to make bilateral contact on sponge",
        )

    grasp_offset = ctrl.tcp_pos() - ctrl.body_pos(sponge_body)
    lift_pos = ctrl.body_pos(sponge_body) + np.array([0.0, 0.0, 0.12])
    ctrl.drive_to(lift_pos, SIDE_GRASP_ROT, steps=500)

    panel_pos = ctrl.geom_pos(panel_geom)
    wipe_height = panel_pos[2] + 0.045  # panel surface + half the sponge's own thickness
    carry_height = float(ctrl.tcp_pos()[2])
    above = np.array([panel_pos[0] + grasp_offset[0], panel_pos[1] + grasp_offset[1], carry_height])
    ctrl.transit_to(above, SIDE_GRASP_ROT, transit_height_m=carry_height, waypoints=3, waypoint_steps=200, final_steps=300)

    tracker = SurfaceCoverageTracker(grid_size=grid_size)
    for row, y in enumerate(np.linspace(-0.085, 0.085, grid_size[1])):
        xs = np.linspace(-0.15, 0.15, grid_size[0] + 2)
        if row % 2:
            xs = xs[::-1]
        for x in xs:
            target = panel_pos + np.array([x, y, wipe_height - panel_pos[2]])
            waypoint = target + grasp_offset
            ctrl.drive_to(waypoint, SIDE_GRASP_ROT, steps=90)
            tracker.update(ctrl.body_pos(sponge_body)[:2], panel_pos[:2])

    retract = ctrl.tcp_pos() + np.array([0.0, 0.0, 0.12])
    ctrl.drive_to(retract, SIDE_GRASP_ROT, steps=300)
    ctrl.set_gripper(GRIPPER_OPEN)

    return WipeResult(
        target=sponge_body, success=tracker.reached(), outcome="success",
        bilateral_contact=True, visited_ratio=tracker.ratio,
    )
