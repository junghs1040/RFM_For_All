"""Lift 태스크 scene에 ESA용 RGB-D + instance segmentation 카메라를 추가하는 헬퍼.

Isaac Lab의 stack blueprint 예제(stack_ik_rel_blueprint_env_cfg.py)에서 검증된
CameraCfg 패턴을 그대로 따른다. 다만 ESA는 다음이 다르다:
  - depth가 필요하므로 data_types에 "distance_to_image_plane" 추가
  - instance mask의 정수 id map이 필요하므로 colorize_instance_segmentation=False
    (True면 uint8 RGBA 컬러맵이 나와서 object_id 분리가 번거롭다)

이 모듈은 Isaac 런타임(AppLauncher 이후)에서만 import 가능하다.
"""

from __future__ import annotations


def add_esa_camera(env_cfg, width: int = 224, height: int = 224) -> None:
    """env_cfg.scene에 `esa_camera`를 추가한다. (in-place 수정)

    카메라는 테이블(Lift 태스크 기준 pos≈[0.5,0,0])을 정면 위에서 내려다보게 배치한다.
    배치 값은 stack 예제의 table_cam(pos=(1.0,0.0,0.33), ros convention)을 참고했다.
    """

    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    env_cfg.scene.esa_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/esa_camera",
        update_period=0.0,  # 매 렌더 스텝 갱신
        height=height,
        width=width,
        data_types=["rgb", "distance_to_image_plane", "instance_segmentation_fast"],
        colorize_instance_segmentation=False,  # 정수 id map을 그대로 받는다
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0,
            focus_distance=400.0,
            horizontal_aperture=20.955,
            clipping_range=(0.05, 5.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.0, 0.0, 0.5),
            rot=(-0.3799, 0.5963, 0.5963, -0.3799),  # ros convention, 테이블 방향
            convention="ros",
        ),
    )


def tag_scene_semantics(env_cfg, object_class: str = "cube") -> None:
    """씬 객체에 semantic class 태그를 붙인다 (in-place).

    이게 없으면 instance_segmentation_fast의 idToLabels가 {BACKGROUND, UNLABELLED}뿐이라
    ESA object pointer 학습에 필요한 "객체별 mask + 라벨"을 얻을 수 없다.
    (stack blueprint 예제가 robot.spawn.semantic_tags=[("class","robot")]로 하는 것과 동일 방식.)

    Lift-Cube 태스크 기준: scene.object(집을 물체), scene.robot에 태그를 단다.
    distractor를 추가하면 각 물체마다 서로 다른 class name을 주면 된다.
    """

    if hasattr(env_cfg.scene, "object") and env_cfg.scene.object.spawn is not None:
        env_cfg.scene.object.spawn.semantic_tags = [("class", object_class)]

    if hasattr(env_cfg.scene, "robot") and env_cfg.scene.robot.spawn is not None:
        env_cfg.scene.robot.spawn.semantic_tags = [("class", "robot")]


def camera_intrinsics_from_sensor(camera) -> dict:
    """Camera 센서에서 pinhole intrinsics(fx, fy, cx, cy)를 뽑는다.

    Isaac Lab Camera는 data.intrinsic_matrices [N,3,3]를 제공한다.
    esa_label_utils.depth_to_point_cloud가 기대하는 dict 형식으로 변환.
    """

    K = camera.data.intrinsic_matrices[0].cpu().numpy()
    return {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2])}
