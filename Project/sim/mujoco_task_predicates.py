"""Executable success predicates for MuJoCo task-scenario progression checks."""

from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np


def body_position(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[body_id].copy()


def joint_position(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> float:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return float(data.qpos[model.jnt_qposadr[joint_id]])


def target_zone_reached(
    model: mujoco.MjModel, data: mujoco.MjData, block: str, zone: str, tolerance_m: float = 0.10
) -> bool:
    delta = body_position(model, data, block)[:2] - body_position(model, data, zone)[:2]
    return bool(np.linalg.norm(delta) <= tolerance_m)


def inside_tray(model: mujoco.MjModel, data: mujoco.MjData, block: str, tray: str) -> bool:
    relative = body_position(model, data, block) - body_position(model, data, tray)
    return bool(abs(relative[0]) < 0.12 and abs(relative[1]) < 0.10 and 0.015 < relative[2] < 0.14)


def stack_stable(
    model: mujoco.MjModel, data: mujoco.MjData, top: str, support: str
) -> bool:
    top_pos = body_position(model, data, top)
    support_pos = body_position(model, data, support)
    top_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, top)
    xy_aligned = np.linalg.norm(top_pos[:2] - support_pos[:2]) < 0.045
    height_ok = top_pos[2] - support_pos[2] > 0.075
    speed = np.linalg.norm(data.cvel[top_id])
    return bool(xy_aligned and height_ok and speed < 0.12)


def button_activated(
    model: mujoco.MjModel, data: mujoco.MjData, joint_name: str = "green_button_joint"
) -> bool:
    return joint_position(model, data, joint_name) <= -0.015


def drawer_open(
    model: mujoco.MjModel, data: mujoco.MjData, joint_name: str = "drawer_slide_joint"
) -> bool:
    return joint_position(model, data, joint_name) >= 0.15


def peg_inserted(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    peg_body: str = "yellow_peg",
    hole_body: str = "square_hole_fixture",
) -> bool:
    peg = body_position(model, data, peg_body)
    hole = body_position(model, data, hole_body)
    return bool(np.linalg.norm(peg[:2] - hole[:2]) < 0.025 and peg[2] - hole[2] < 0.13)


@dataclass
class SurfaceCoverageTracker:
    grid_size: tuple[int, int] = (5, 4)
    visited: set[tuple[int, int]] = field(default_factory=set)

    def update(self, sponge_xy: np.ndarray, panel_xy: np.ndarray) -> None:
        relative = sponge_xy - panel_xy
        u = int(np.floor((relative[0] + 0.18) / 0.36 * self.grid_size[0]))
        v = int(np.floor((relative[1] + 0.11) / 0.22 * self.grid_size[1]))
        if 0 <= u < self.grid_size[0] and 0 <= v < self.grid_size[1]:
            self.visited.add((u, v))

    @property
    def ratio(self) -> float:
        return len(self.visited) / (self.grid_size[0] * self.grid_size[1])

    def reached(self, threshold: float = 0.60) -> bool:
        return self.ratio >= threshold
