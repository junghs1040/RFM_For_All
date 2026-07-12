"""TCP-pose IK and collision-aware reachability checks for the MuJoCo manipulator."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))


@dataclass
class IKResult:
    reachable: bool
    qpos: np.ndarray
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    reason: str = ""


@dataclass
class ReachabilityResult:
    reachable: bool
    pregrasp: IKResult
    grasp: IKResult | None
    collision_free: bool
    reason: str = ""


def _joint_indices(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joint_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ARM_JOINTS]
    )
    if np.any(joint_ids < 0):
        raise ValueError("MuJoCo model is missing one or more arm joints")
    return joint_ids, model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]


def _orientation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    return 0.5 * sum(np.cross(current[:, i], target[:, i]) for i in range(3))


def solve_tcp_ik(
    model: mujoco.MjModel,
    source_data: mujoco.MjData,
    target_position: np.ndarray,
    target_rotation: np.ndarray | None = None,
    *,
    initial_arm_qpos: np.ndarray | None = None,
    site_name: str = "tcp_site",
    max_iterations: int = 180,
    position_tolerance_m: float = 0.008,
    orientation_tolerance_rad: float = 0.08,
    damping: float = 0.04,
) -> IKResult:
    """Solve bounded damped-least-squares IK for the six arm joints."""

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise ValueError(f"site not found: {site_name}")
    joint_ids, qpos_ids, dof_ids = _joint_indices(model)
    target_position = np.asarray(target_position, dtype=np.float64)
    if target_position.shape != (3,):
        raise ValueError("target_position must have shape [3]")
    if target_rotation is not None:
        target_rotation = np.asarray(target_rotation, dtype=np.float64)
        if target_rotation.shape != (3, 3):
            raise ValueError("target_rotation must have shape [3,3]")

    data = mujoco.MjData(model)
    data.qpos[:] = source_data.qpos
    if initial_arm_qpos is not None:
        data.qpos[qpos_ids] = initial_arm_qpos

    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))
    position_error = float("inf")
    orientation_error = float("inf") if target_rotation is not None else 0.0

    for iteration in range(1, max_iterations + 1):
        mujoco.mj_forward(model, data)
        current_position = data.site_xpos[site_id].copy()
        current_rotation = data.site_xmat[site_id].reshape(3, 3).copy()
        pos_error_vector = target_position - current_position
        position_error = float(np.linalg.norm(pos_error_vector))
        rot_error_vector = (
            _orientation_error(current_rotation, target_rotation)
            if target_rotation is not None
            else np.zeros(3)
        )
        orientation_error = float(np.linalg.norm(rot_error_vector))
        if position_error <= position_tolerance_m and orientation_error <= orientation_tolerance_rad:
            return IKResult(
                True,
                data.qpos[qpos_ids].copy(),
                position_error,
                orientation_error,
                iteration,
            )

        mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site_id)
        if target_rotation is None:
            jacobian = jac_pos[:, dof_ids]
            error = pos_error_vector
        else:
            orientation_weight = 0.35
            jacobian = np.vstack([jac_pos[:, dof_ids], orientation_weight * jac_rot[:, dof_ids]])
            error = np.concatenate([pos_error_vector, orientation_weight * rot_error_vector])

        system = jacobian @ jacobian.T + (damping**2) * np.eye(jacobian.shape[0])
        delta = jacobian.T @ np.linalg.solve(system, error)
        max_delta = 0.12
        delta_norm = np.linalg.norm(delta)
        if delta_norm > max_delta:
            delta *= max_delta / delta_norm
        data.qpos[qpos_ids] += delta
        for joint_id, qpos_id in zip(joint_ids, qpos_ids):
            if model.jnt_limited[joint_id]:
                low, high = model.jnt_range[joint_id]
                data.qpos[qpos_id] = np.clip(data.qpos[qpos_id], low + 1e-4, high - 1e-4)

    return IKResult(
        False,
        data.qpos[qpos_ids].copy(),
        position_error,
        orientation_error,
        max_iterations,
        "IK did not converge within tolerance",
    )


def _robot_body_ids(model: mujoco.MjModel) -> set[int]:
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot_base")
    result: set[int] = set()
    for body_id in range(model.nbody):
        current = body_id
        while current > 0:
            if current == base_id:
                result.add(body_id)
                break
            current = model.body_parentid[current]
    return result


def arm_environment_collisions(
    model: mujoco.MjModel, source_data: mujoco.MjData, arm_qpos: np.ndarray
) -> list[tuple[str, str]]:
    """Return contacts between moving robot geometry and the environment."""

    _, qpos_ids, _ = _joint_indices(model)
    data = mujoco.MjData(model)
    data.qpos[:] = source_data.qpos
    data.qpos[qpos_ids] = arm_qpos
    mujoco.mj_forward(model, data)
    robot_bodies = _robot_body_ids(model)
    collisions: list[tuple[str, str]] = []
    for index in range(data.ncon):
        contact = data.contact[index]
        geom1, geom2 = int(contact.geom1), int(contact.geom2)
        body1, body2 = int(model.geom_bodyid[geom1]), int(model.geom_bodyid[geom2])
        robot1, robot2 = body1 in robot_bodies, body2 in robot_bodies
        if robot1 == robot2:
            continue
        name1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1) or f"geom_{geom1}"
        name2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2) or f"geom_{geom2}"
        collisions.append((name1, name2))
    return collisions


def check_side_grasp_reachability(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    block_position_world: np.ndarray,
    *,
    pregrasp_offset_m: float = 0.14,
) -> ReachabilityResult:
    """Check a horizontal side grasp with tool +x pointing toward the block."""

    block_position_world = np.asarray(block_position_world, dtype=np.float64)
    target_rotation = np.eye(3)  # tool +x forward, finger closing axis along world y
    pregrasp_position = block_position_world - np.array([pregrasp_offset_m, 0.0, 0.0])
    pregrasp = solve_tcp_ik(model, data, pregrasp_position, target_rotation)
    if not pregrasp.reachable:
        return ReachabilityResult(False, pregrasp, None, False, "pregrasp IK failed")

    collisions = arm_environment_collisions(model, data, pregrasp.qpos)
    if collisions:
        return ReachabilityResult(
            False, pregrasp, None, False, f"pregrasp collision: {collisions[0]}"
        )

    grasp = solve_tcp_ik(
        model,
        data,
        block_position_world,
        target_rotation,
        initial_arm_qpos=pregrasp.qpos,
    )
    if not grasp.reachable:
        return ReachabilityResult(False, pregrasp, grasp, True, "grasp IK failed")
    return ReachabilityResult(True, pregrasp, grasp, True)
