"""Reusable MuJoCo arm/gripper motion primitives for the non-grasp ESA handlers.

``sim/grasp_executor.py`` already implements IK-driven side grasp for
GRASP_AND_LIFT. This module factors the same low-level primitives (Cartesian
drive-to via IK, gravity-compensated settle, gripper control, contact/force
sensing) into a standalone, action-agnostic controller so PUSH/PLACE_ON/
PLACE_INSIDE/PRESS/OPEN/INSERT/WIPE handlers can be built from the same
building blocks instead of moving simulator objects directly (as the oracle
checks in mujoco_scenario_execution_check.py do).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from sim.mujoco_video_recorder import record_simulation_step

from sim.mujoco_reachability import IKResult, solve_tcp_ik

ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
ARM_ACTUATORS = ("a1", "a2", "a3", "a4", "a5", "a6")
GRIPPER_ACTUATORS = ("left_gripper", "right_gripper")

GRIPPER_OPEN = (0.0, 0.0)
GRIPPER_CLOSE = (0.065, -0.065)

# Tool +x forward, finger closing axis along world y. Used to approach an
# object horizontally and pinch it left/right (blocks, pegs, sponges).
SIDE_GRASP_ROT = np.eye(3)

# Tool +x forward (unchanged), finger closing axis rotated from world y to
# world z. Used to approach horizontally but pinch top/bottom across a
# horizontal bar (drawer handle) instead of along its length.
SIDE_GRASP_VERTICAL_PINCH_ROT = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
)

# Tool +x points straight down (world -z), finger closing axis along world y.
# Used for top-down contact tasks (press).
TOP_DOWN_ROT = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])


def rotation_from_approach_axis(
    approach_axis: np.ndarray, up_hint: np.ndarray = np.array([0.0, 1.0, 0.0])
) -> np.ndarray:
    """Build a TCP rotation whose local +x (approach axis) maps to
    ``approach_axis``, with the local +y (finger-closing axis) as close to
    ``up_hint`` as an orthonormal frame allows.

    Reproduces ``SIDE_GRASP_ROT`` for approach_axis=(1,0,0) and
    ``TOP_DOWN_ROT`` for approach_axis=(0,0,-1) -- this is the general
    version of those two hand-derived constants.
    """

    a = np.asarray(approach_axis, dtype=float)
    a = a / np.linalg.norm(a)
    hint = np.asarray(up_hint, dtype=float)
    if abs(float(np.dot(a, hint))) > 0.95:
        hint = np.array([1.0, 0.0, 0.0])
    finger_axis = hint - float(np.dot(hint, a)) * a
    finger_axis = finger_axis / np.linalg.norm(finger_axis)
    third = np.cross(a, finger_axis)
    return np.column_stack([a, finger_axis, third])


def cone_candidate_rotations(
    desired_axis: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 1.0, 0.0),
    tilt_angles_deg: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0),
    azimuths_deg: tuple[float, ...] = (0.0, 90.0, 180.0, 270.0),
) -> list[np.ndarray]:
    """Rotations approaching from ``desired_axis`` and small tilts off it.

    Use when the exact ESA approach direction is a *semantic* target (e.g.
    "press from above") rather than a hard constraint, and the roll around
    the approach axis is free (nothing is being pinched, e.g. PRESS). Widest
    tilt tried is roughly the ontology's precontact tolerance, not an
    arbitrary angle -- 45 degrees keeps every candidate still recognizably
    "the same direction" as the ESA asked for.
    """

    d = np.asarray(desired_axis, dtype=float)
    d = d / np.linalg.norm(d)
    ref = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, ref)
    u = u / np.linalg.norm(u)
    v = np.cross(d, u)

    candidates = [rotation_from_approach_axis(d, np.asarray(up_hint))]
    for tilt in tilt_angles_deg:
        if tilt == 0.0:
            continue
        t = math.radians(tilt)
        for az in azimuths_deg:
            az_r = math.radians(az)
            perturbed = math.cos(t) * d + math.sin(t) * (math.cos(az_r) * u + math.sin(az_r) * v)
            candidates.append(rotation_from_approach_axis(perturbed / np.linalg.norm(perturbed), np.asarray(up_hint)))
    return candidates


def roll_candidate_rotations(
    approach_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    roll_angles_deg: tuple[float, ...] = (90.0, 75.0, 105.0, 60.0, 120.0, 45.0, 135.0),
) -> list[np.ndarray]:
    """Rotations that keep ``approach_axis`` fixed and roll the
    finger-closing axis around it by each angle.

    Use when the approach direction itself is not negotiable (e.g. OPEN
    still has to approach the handle from the same side as every other
    grasp), but the exact roll needed to pinch *across* a bar-shaped object
    is: the ontology only cares that the fingers don't close along the
    bar's own axis, not the precise angle.
    """

    base = rotation_from_approach_axis(np.asarray(approach_axis, dtype=float))
    candidates = []
    for angle in roll_angles_deg:
        phi = math.radians(angle)
        roll = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(phi), -math.sin(phi)], [0.0, math.sin(phi), math.cos(phi)]]
        )
        candidates.append(base @ roll)
    return candidates


def _snapshot_state(data: mujoco.MjData):
    return data.qpos.copy(), data.qvel.copy(), data.ctrl.copy()


def _restore_state(model: mujoco.MjModel, data: mujoco.MjData, snapshot) -> None:
    qpos, qvel, ctrl = snapshot
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    data.ctrl[:] = ctrl
    mujoco.mj_forward(model, data)


def find_trackable_pose(
    ctrl: "ArmController",
    target_pos: np.ndarray,
    candidate_rotations: list[np.ndarray],
    *,
    position_tolerance_m: float = 0.03,
    drive_steps: int = 1800,
) -> tuple[np.ndarray, IKResult] | None:
    """Try each candidate rotation in order at ``target_pos``.

    Solving IK is not enough on its own -- some kinematically valid poses
    are not reachable by the position servo within a reasonable step budget
    (observed empirically for OPEN's vertical-pinch grasp and PRESS's
    top-down press; see ``sim/motion_handlers.py`` module docstring). This
    physically drives the arm to each candidate via a staged, elevated
    transit (``ArmController.transit_to``, not a single big jump -- a direct
    jump was observed to stall well short of the target even when IK said
    the pose was reachable) and checks it actually got there, restoring
    state between failed attempts so candidates don't interfere with each
    other.
    """

    for rotation in candidate_rotations:
        ik = solve_tcp_ik(ctrl.model, ctrl.data, target_pos, rotation)
        if not ik.reachable:
            continue
        snapshot = _snapshot_state(ctrl.data)
        result = ctrl.transit_to(target_pos, rotation, final_steps=drive_steps)
        error = float(np.linalg.norm(ctrl.tcp_pos() - np.asarray(target_pos, dtype=float)))
        if error <= position_tolerance_m:
            return rotation, result
        _restore_state(ctrl.model, ctrl.data, snapshot)
    return None


@dataclass
class DriveResult:
    ik: IKResult
    trajectory: list[list[float]]


class ArmController:
    """Low-level Cartesian control shared by the MuJoCo action handlers."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self.arm_qadr = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
             for j in ARM_JOINTS]
        )
        self.arm_dofs = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
             for j in ARM_JOINTS]
        )
        self.arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in ARM_ACTUATORS]
        self.grip_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in GRIPPER_ACTUATORS]
        self.left_touch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "left_finger_contact")
        self.right_touch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_finger_contact")
        self.wrist_force_sensor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "wrist_force")
        self.last_ik: IKResult | None = None

    # ------------------------------------------------------------------ setup
    def reset_to_keyframe(self, key: int = 0) -> None:
        """Reset only the arm/gripper joints to the keyframe pose.

        Deliberately does *not* call ``mj_resetDataKeyframe`` (which resets
        every joint, including object free joints) so this is safe to call
        after ``mujoco_task_scenarios._configure_scene`` has placed blocks,
        trays, pegs etc. at scenario-specific positions.
        """

        key_qpos = self.model.key_qpos[key]
        self.data.qpos[self.arm_qadr] = key_qpos[self.arm_qadr]
        self.data.qvel[self.arm_dofs] = 0.0
        for act, q in zip(self.arm_act, self.data.qpos[self.arm_qadr]):
            self.data.ctrl[act] = q
        self.set_gripper(GRIPPER_OPEN)
        mujoco.mj_forward(self.model, self.data)
        self.settle(100)

    # ------------------------------------------------------------------ motion
    def drive_to(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        steps: int = 500,
        record: list | None = None,
        record_every: int = 10,
    ) -> IKResult:
        """Solve TCP-pose IK and command joints, stepping physics to get there.

        The arm uses position actuators with modest kp, so gravity/Coriolis
        bias is compensated every step (``qfrc_applied = qfrc_bias``) to hold
        the commanded pose accurately instead of sagging under load.
        """

        result = solve_tcp_ik(
            self.model, self.data, target_pos, target_rot,
            initial_arm_qpos=self.data.qpos[self.arm_qadr].copy(),
        )
        self.last_ik = result
        for act, q in zip(self.arm_act, result.qpos):
            self.data.ctrl[act] = q
        for i in range(steps):
            mujoco.mj_forward(self.model, self.data)
            self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]
            mujoco.mj_step(self.model, self.data)
            record_simulation_step(self.model, self.data)
            if record is not None and i % record_every == 0:
                record.append(self.data.site_xpos[self.tcp_site].copy().tolist())
        return result

    def transit_to(
        self,
        target_pos: np.ndarray,
        target_rot: np.ndarray,
        transit_height_m: float = 0.65,
        waypoints: int = 4,
        waypoint_steps: int = 200,
        final_steps: int = 400,
    ) -> IKResult:
        """Move to ``target_pos`` via a few waypoints held above ``transit_height_m``.

        A single large ``drive_to`` call from a distant start pose can sweep
        the arm through low table-height space on the way, clipping any
        object sitting between the start and target (observed empirically:
        it nudges blocks it was never meant to touch). Staying elevated
        during transit and only descending on the final leg avoids that.
        """

        start = self.tcp_pos()
        for i in range(1, waypoints + 1):
            t = i / waypoints
            waypoint = start * (1 - t) + np.asarray(target_pos, dtype=float) * t
            waypoint[2] = max(waypoint[2], transit_height_m)
            self.drive_to(waypoint, target_rot, steps=waypoint_steps)
        return self.drive_to(target_pos, target_rot, steps=final_steps)

    def settle(self, steps: int = 200) -> None:
        for _ in range(steps):
            mujoco.mj_forward(self.model, self.data)
            self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]
            mujoco.mj_step(self.model, self.data)
            record_simulation_step(self.model, self.data)

    # ------------------------------------------------------------------ gripper
    def set_gripper(self, opening: tuple[float, float]) -> None:
        for act, val in zip(self.grip_act, opening):
            self.data.ctrl[act] = val

    def bilateral_contact(self, threshold: float = 0.05) -> bool:
        left = float(self.data.sensordata[self.model.sensor_adr[self.left_touch]])
        right = float(self.data.sensordata[self.model.sensor_adr[self.right_touch]])
        return left > threshold and right > threshold

    def any_contact(self, threshold: float = 0.05) -> bool:
        left = float(self.data.sensordata[self.model.sensor_adr[self.left_touch]])
        right = float(self.data.sensordata[self.model.sensor_adr[self.right_touch]])
        return left > threshold or right > threshold

    # ------------------------------------------------------------------ sensing
    def tcp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.tcp_site].copy()

    def wrist_force_norm(self) -> float:
        adr = self.model.sensor_adr[self.wrist_force_sensor]
        return float(np.linalg.norm(self.data.sensordata[adr : adr + 3]))

    def body_pos(self, body_name: str) -> np.ndarray:
        body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return self.data.xpos[body_id].copy()

    def joint_pos(self, joint_name: str) -> float:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        return float(self.data.qpos[self.model.jnt_qposadr[joint_id]])

    def geom_pos(self, geom_name: str) -> np.ndarray:
        geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        return self.data.geom_xpos[geom_id].copy()


# Table top surface height (table body z=0.43 + table_top half-thickness 0.045),
# shared by every handler that reasons about an object's resting height.
TABLE_TOP_Z = 0.475


@dataclass
class PlaceResult:
    """Outcome of a grasp -> carry -> lower -> release sequence."""

    target: str
    success: bool
    outcome: str  # "success" | "grasp_failure" | "unreachable"
    reached_object: bool
    bilateral_contact: bool
    final_object_pos: list[float]
    reason: str = ""


def grasp_carry_release(
    ctrl: ArmController,
    target_body: str,
    final_center_pos: np.ndarray,
    *,
    pregrasp_distance_m: float = 0.14,
    gripper_close: tuple[float, float] = GRIPPER_CLOSE,
    lift_height_m: float = 0.15,
    retract_offset: np.ndarray | None = None,
) -> PlaceResult:
    """Side-grasp ``target_body`` and place it at ``final_center_pos``.

    Shared by PLACE_ON, PLACE_INSIDE and INSERT: all three are "grasp an
    object, carry it above a target, lower it into place, release" — they
    only differ in how ``final_center_pos`` is computed from the target
    fixture's geometry.
    """

    from sim.mujoco_reachability import check_side_grasp_reachability

    ctrl.reset_to_keyframe()
    start_pos = ctrl.body_pos(target_body)

    reach = check_side_grasp_reachability(ctrl.model, ctrl.data, start_pos, pregrasp_offset_m=pregrasp_distance_m)
    if not reach.reachable:
        return PlaceResult(
            target=target_body, success=False, outcome="unreachable",
            reached_object=False, bilateral_contact=False,
            final_object_pos=start_pos.tolist(), reason=reach.reason,
        )
    grasp_rot = SIDE_GRASP_ROT

    pregrasp_pos = start_pos - np.array([pregrasp_distance_m, 0.0, 0.0])
    ctrl.transit_to(pregrasp_pos, grasp_rot)
    ctrl.drive_to(ctrl.body_pos(target_body), grasp_rot, steps=400)
    ctrl.settle(80)
    tcp_dist = float(np.linalg.norm(ctrl.tcp_pos() - ctrl.body_pos(target_body)))
    reached = tcp_dist < 0.08

    ctrl.set_gripper(gripper_close)
    ctrl.settle(300)
    bilateral = ctrl.bilateral_contact()

    if not reached or not bilateral:
        return PlaceResult(
            target=target_body, success=False, outcome="grasp_failure",
            reached_object=reached, bilateral_contact=bilateral,
            final_object_pos=ctrl.body_pos(target_body).tolist(),
            reason="failed to make bilateral contact before carrying",
        )

    # The grasped object does not track the TCP with pixel-perfect precision
    # (friction/compliance lag). Hold the observed TCP-to-object offset
    # constant through the carry so the *object*, not the TCP, ends up at
    # ``final_center_pos``.
    grasp_offset = ctrl.tcp_pos() - ctrl.body_pos(target_body)

    lift_pos = ctrl.body_pos(target_body) + np.array([0.0, 0.0, lift_height_m])
    ctrl.drive_to(lift_pos, grasp_rot, steps=500)
    carry_height = float(ctrl.tcp_pos()[2])

    final_center_pos = np.asarray(final_center_pos, dtype=float)
    tcp_target = final_center_pos + grasp_offset

    above = np.array([tcp_target[0], tcp_target[1], carry_height])
    ctrl.transit_to(above, grasp_rot, transit_height_m=carry_height, waypoints=3, waypoint_steps=250, final_steps=400)

    ctrl.drive_to(tcp_target, grasp_rot, steps=500)
    ctrl.settle(100)

    # Re-check and nudge once: the offset can drift slightly during transit.
    residual = final_center_pos - ctrl.body_pos(target_body)
    if np.linalg.norm(residual[:2]) > 0.02:
        ctrl.drive_to(ctrl.tcp_pos() + residual, grasp_rot, steps=300)
        ctrl.settle(100)

    ctrl.set_gripper(GRIPPER_OPEN)
    ctrl.settle(250)

    offset = retract_offset if retract_offset is not None else np.array([-0.12, 0.0, 0.08])
    ctrl.drive_to(ctrl.tcp_pos() + offset, grasp_rot, steps=400)
    ctrl.settle(200)

    return PlaceResult(
        target=target_body, success=True, outcome="success",
        reached_object=reached, bilateral_contact=bilateral,
        final_object_pos=ctrl.body_pos(target_body).tolist(),
    )
