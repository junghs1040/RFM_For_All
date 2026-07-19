"""Action Generator v0: MuJoCo 스크립트 side grasp executor + 물리 predicate 판정.

문서 04(Motion Executor)의 최소판이자 데이터 엔진의 핵심 조각이다.
알려진 target 블록으로 side grasp→lift를 실제로 실행하고, 그 결과를 물리로 판정한다.

IK와 도달성 판정은 sim/mujoco_reachability.py를 재사용한다 (side grasp = tool +x가 블록을
향하고 손가락은 world-y로 닫힘, 블록 뒤 -x에서 접근). 이 팔은 수평 전방 자세가 자연스러워
top-down보다 side grasp가 훨씬 넓게 도달한다.

이 executor가 동시에 세 가지를 만든다:
  1) approach 방향 라벨   — 실제 접근 궤적에서 계산 (하드코딩 대체)
  2) success/failure 라벨  — touch/pose 센서로 물리 판정 (희망사항 상수 대체)
  3) 시드 Motion Executor  — 나중에 학습형 제어기로 대체할 baseline

실패도 grounded 라벨이다: outcome을 success/grasp_failure/unreachable로 분류하고
ontology failure predicate(unreachable/persistent_slip/wrong_contact)로 매핑한다.

.venv-mujoco에서 실행 (torch/transformers 불필요):
    .venv-mujoco/Scripts/python sim/grasp_executor.py --all
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.esa_label_utils import approach_direction_from_trajectory
from sim.mujoco_reachability import check_side_grasp_reachability, solve_tcp_ik
from sim.mujoco_video_recorder import record_simulation_step

_ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
_ARM_ACTUATORS = ("a1", "a2", "a3", "a4", "a5", "a6")
_GRIPPER_ACTUATORS = ("left_gripper", "right_gripper")

# 그리퍼 열림/닫힘 관절 명령 (XML actuator ctrlrange 기준). 닫힘은 블록에 눌려 멈추며 힘을 가한다.
_GRIPPER_OPEN = (0.0, 0.0)
_GRIPPER_CLOSE = (0.065, -0.065)

# side grasp 목표 TCP 회전: identity = tool +x가 블록을 향하고, 손가락 닫힘축(tool y)이 world y.
_SIDE_GRASP_ROT = np.eye(3)
_PREGRASP_OFFSET_X = 0.14  # 블록 뒤(-x) 접근 거리 (mujoco_reachability와 동일)

_TABLE_TOP_Z = 0.475  # table body z(0.43) + table_top 반두께(0.045)


@dataclass
class GraspResult:
    block: str
    success: bool
    outcome: str                          # "success" | "grasp_failure" | "unreachable"
    predicates: dict[str, bool]           # 관측된 physics predicate 전체 (성공/실패 포함)
    fired_failure_predicates: list[str]   # 실제로 터진 ontology failure predicate (grounded 실패 라벨)
    approach_direction: list[float]
    block_lift_height_m: float
    grasp_ik_pos_err_mm: float            # grasp 목표 IK 오차 (도달성 지표)
    reached_block: bool                   # 실제로 블록 근처까지 접근해 grasp를 시도했나
    reason: str = ""                      # unreachable 등 분류 사유
    tcp_trajectory: list[list[float]] = field(default_factory=list)


class GraspExecutor:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self.tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self.arm_qadr = np.array(
            [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
             for j in _ARM_JOINTS]
        )
        self.arm_dofs = np.array(
            [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)]
             for j in _ARM_JOINTS]
        )
        self.arm_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                        for a in _ARM_ACTUATORS]
        self.grip_act = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
                         for a in _GRIPPER_ACTUATORS]
        self.left_touch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "left_finger_contact")
        self.right_touch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "right_finger_contact")
        self.last_ik = None

    # ------------------------------------------------------------------ 실행 헬퍼
    def _set_gripper(self, opening: tuple[float, float]) -> None:
        for act, val in zip(self.grip_act, opening):
            self.data.ctrl[act] = val

    def _drive_to(self, target_pos: np.ndarray, target_rot: np.ndarray, steps: int = 500,
                  record: list | None = None, record_every: int = 10) -> None:
        """mujoco_reachability.solve_tcp_ik로 목표 관절각을 구해 명령하고 물리 스텝으로 이동.

        팔은 position actuator라 kp가 낮아 중력 처짐이 크므로, 매 스텝 중력/코리올리를
        보상(qfrc_applied=qfrc_bias)해 목표 자세를 정확히 버티게 한다.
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

    def _settle(self, steps: int = 200) -> None:
        for _ in range(steps):
            mujoco.mj_forward(self.model, self.data)
            self.data.qfrc_applied[self.arm_dofs] = self.data.qfrc_bias[self.arm_dofs]
            mujoco.mj_step(self.model, self.data)
            record_simulation_step(self.model, self.data)

    def _block_pos(self, block: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, block)
        return self.data.xpos[bid].copy()

    def _bilateral_contact(self, threshold: float = 0.05) -> bool:
        left = float(self.data.sensordata[self.model.sensor_adr[self.left_touch]])
        right = float(self.data.sensordata[self.model.sensor_adr[self.right_touch]])
        return left > threshold and right > threshold

    # -------------------------------------------------------------- 전체 grasp
    def execute_grasp(
        self,
        block: str,
        lift_threshold: float = 0.05,
        pregrasp_distance_m: float = _PREGRASP_OFFSET_X,
        gripper_close: tuple[float, float] = _GRIPPER_CLOSE,
        reset_scene: bool = True,
    ) -> GraspResult:
        # Standalone checks start from keyframe 0. Integrated callers must retain
        # their configured scenario/object positions.
        if reset_scene:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        for act, q in zip(self.arm_act, self.data.qpos[self.arm_qadr]):
            self.data.ctrl[act] = q
        self._set_gripper(_GRIPPER_OPEN)
        self._settle(100)

        block_pos_start = self._block_pos(block)
        block_z_start = block_pos_start[2]

        # 0) 도달성 판정 (IK + 충돌). 못 닿으면 실행 전에 unreachable 라벨.
        reach = check_side_grasp_reachability(self.model, self.data, block_pos_start)
        if not reach.reachable:
            err_mm = (reach.grasp.position_error_m * 1000.0) if reach.grasp else float("nan")
            return GraspResult(
                block=block, success=False, outcome="unreachable",
                predicates={"bilateral_contact": False, "object_follows_gripper": False,
                            "lift_height_above_threshold": False, "object_dropped": False},
                fired_failure_predicates=["unreachable"],
                approach_direction=[-1.0, 0.0, 0.0], block_lift_height_m=0.0,
                grasp_ik_pos_err_mm=err_mm, reached_block=False, reason=reach.reason,
            )

        # 1) pregrasp: 블록 뒤(-x) ESA 거리, tool +x가 블록을 향함
        pregrasp = block_pos_start - np.array([pregrasp_distance_m, 0.0, 0.0])
        self._drive_to(pregrasp, _SIDE_GRASP_ROT, steps=600)

        # 2) 접근: 블록 중심으로 (+x 수평 이동, TCP 궤적 기록 -> approach 방향)
        traj: list[list[float]] = []
        self._drive_to(self._block_pos(block), _SIDE_GRASP_ROT, steps=500, record=traj)
        grasp_ik_pos_err = float(self.last_ik.position_error_m)
        tcp_at_grasp = self.data.site_xpos[self.tcp_site].copy()
        tcp_block_dist = float(np.linalg.norm(tcp_at_grasp - self._block_pos(block)))
        reached_block = tcp_block_dist < 0.08

        # 3) 닫기 (force grasp)
        self._set_gripper(gripper_close)
        self._settle(300)
        bilateral = self._bilateral_contact()

        # 4) 들어올림 (그리퍼 닫힌 채 +z)
        lift_pos = self._block_pos(block) + np.array([0.0, 0.0, 0.15])
        self._drive_to(lift_pos, _SIDE_GRASP_ROT, steps=600)

        block_pos_end = self._block_pos(block)
        lift_height = float(block_pos_end[2] - block_z_start)
        tcp_end = self.data.site_xpos[self.tcp_site]
        follows = (
            lift_height > 0.03
            and float(np.linalg.norm(block_pos_end[:2] - tcp_end[:2])) < 0.10
        )
        lifted = lift_height > lift_threshold
        dropped = (block_pos_end[2] < _TABLE_TOP_Z + 0.02) and not lifted

        predicates = {
            "bilateral_contact": bilateral,
            "object_follows_gripper": follows,
            "lift_height_above_threshold": lifted,
            "object_dropped": dropped,
        }
        success = bilateral and follows and lifted

        # 실패 케이스도 학습 신호: 유형을 분류하고 ontology failure predicate로 grounding한다.
        fired_failure: list[str] = []
        if not reached_block:
            outcome = "grasp_failure"
            fired_failure.append("wrong_contact")     # 도달성은 통과했으나 물리적으로 못 붙음
        elif success:
            outcome = "success"
        else:
            outcome = "grasp_failure"
            if not bilateral:
                fired_failure.append("wrong_contact")  # 접촉 자체가 안 됨
            elif not lifted:
                fired_failure.append("object_dropped")  # 잡았다 놓침
            elif not follows:
                fired_failure.append("persistent_slip")  # 들렸으나 블록 이탈

        approach = approach_direction_from_trajectory([np.array(p) for p in traj])

        return GraspResult(
            block=block, success=success, outcome=outcome, predicates=predicates,
            fired_failure_predicates=fired_failure, approach_direction=approach,
            block_lift_height_m=lift_height, grasp_ik_pos_err_mm=grasp_ik_pos_err * 1000.0,
            reached_block=reached_block, tcp_trajectory=traj,
        )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="MuJoCo scripted side-grasp executor (Action Generator v0)")
    parser.add_argument("--block", type=str, default="red_block")
    parser.add_argument("--all", action="store_true", help="네 블록 모두 시도")
    args = parser.parse_args()

    scene = Path(__file__).with_name("mujoco_assets") / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    executor = GraspExecutor(model, data)

    blocks = ["red_block", "blue_block", "yellow_block", "green_block"] if args.all else [args.block]
    for block in blocks:
        result = executor.execute_grasp(block)
        print(f"\n=== {block} ===")
        print(f"  outcome           : {result.outcome}"
              + (f"  ({result.reason})" if result.reason else ""))
        print(f"  lift_height_m     : {result.block_lift_height_m:+.3f}  "
              f"(ik_err={result.grasp_ik_pos_err_mm:.0f}mm, reached={result.reached_block})")
        print(f"  approach_direction: {[round(x, 3) for x in result.approach_direction]}")
        print(f"  predicates        : {result.predicates}")
        print(f"  fired_failure     : {result.fired_failure_predicates}")


if __name__ == "__main__":
    main()
