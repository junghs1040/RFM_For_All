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


def set_scene_object(env_cfg, object_type: str = "cube") -> str:
    """Lift 태스크의 대상 물체(scene.object)를 다른 것으로 교체한다 (in-place).

    nucleus 다운로드가 필요 없는 절차적 도형으로 교체해 재현성/속도를 확보한다.
    반환값은 semantic class 이름(색/모양 구분용, tag_scene_semantics와 datagen category에 사용).

    반드시 tag_scene_semantics 보다 먼저 호출해야 한다 (spawn을 통째로 교체하므로).
    """

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObjectCfg
    from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg

    if object_type == "cube":
        return "cube"  # 기본값은 그대로 둔다 (원래 DexCube 유지)

    rigid_props = RigidBodyPropertiesCfg(
        solver_position_iteration_count=16,
        solver_velocity_iteration_count=1,
        max_angular_velocity=1000.0,
        max_linear_velocity=1000.0,
        max_depenetration_velocity=5.0,
        disable_gravity=False,
    )
    mass_props = sim_utils.MassPropertiesCfg(mass=0.1)
    collision_props = sim_utils.CollisionPropertiesCfg()

    # 도형별 spawn + 시작 높이(z) + 색
    shapes = {
        "sphere": (
            sim_utils.SphereCfg(radius=0.03),
            0.04,
            (0.1, 0.5, 0.9),  # 파랑
        ),
        "cone": (
            sim_utils.ConeCfg(radius=0.03, height=0.08),
            0.05,
            (0.9, 0.4, 0.1),  # 주황
        ),
        "cylinder": (
            sim_utils.CylinderCfg(radius=0.03, height=0.08),
            0.05,
            (0.2, 0.8, 0.3),  # 초록
        ),
        "capsule": (
            sim_utils.CapsuleCfg(radius=0.025, height=0.06),
            0.05,
            (0.8, 0.2, 0.7),  # 자주
        ),
    }
    if object_type not in shapes:
        raise ValueError(
            f"지원하지 않는 object_type: {object_type}. "
            f"가능: cube, {', '.join(shapes)}"
        )

    shape_cfg, init_z, color = shapes[object_type]
    shape_cfg.rigid_props = rigid_props
    shape_cfg.mass_props = mass_props
    shape_cfg.collision_props = collision_props
    shape_cfg.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=color)

    env_cfg.scene.object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, init_z], rot=[1, 0, 0, 0]),
        spawn=shape_cfg,
    )
    return object_type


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
