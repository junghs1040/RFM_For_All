"""LEGACY OPTIONAL: 한 번의 Isaac Sim 세션에서 여러 물체 데이터를 생성한다.

신규 데이터 생성의 기본 경로는 sim/mujoco_esa_datagen.py이다.

sim/isaac_esa_datagen.py를 물체별로 반복 실행하면 Isaac Sim 기동(수 분)이 매번 반복되므로,
이 스크립트는 SimulationApp을 한 번만 띄우고 object_type마다 env를 재생성해 에피소드를 만든다.
출력은 <output>/<object_type>/episodes/ 로 분리 저장된다.

실행 (env_isaaclab):
    python sim/datagen_multi_object.py --headless --episodes 3 \
        --objects sphere cone cylinder --output ./dataset_multi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-object ESA datagen (single Isaac session)")
    parser.add_argument("--task", type=str, default="Isaac-Lift-Cube-Franka-v0")
    parser.add_argument("--objects", nargs="+", default=["sphere", "cone", "cylinder"])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--output", type=str, default="./dataset_multi")
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--render-warmup", type=int, default=8)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=True)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import numpy as np
    import torch

    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    from sim.esa_camera_cfg import (
        add_esa_camera,
        camera_intrinsics_from_sensor,
        set_scene_object,
        tag_scene_semantics,
    )
    from sim.esa_label_utils import write_episode
    from sim.isaac_esa_datagen import (
        _build_esa_label,
        _camera_metadata,
        _extract_objects,
        _read_camera_frame,
        _read_robot_state,
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    output_root = Path(args.output)

    for object_type in args.objects:
        print(f"\n===== object_type = {object_type} =====")
        env_cfg = parse_env_cfg(args.task, num_envs=1)
        obj_class = set_scene_object(env_cfg, object_type)
        add_esa_camera(env_cfg, width=224, height=224)
        tag_scene_semantics(env_cfg, object_class=obj_class)

        env = gym.make(args.task, cfg=env_cfg)
        device = env.unwrapped.device
        zero_action = torch.zeros(env.action_space.shape, device=device)

        out_dir = output_root / object_type
        generated = 0
        attempts = 0
        while generated < args.episodes and attempts < args.episodes * 4:
            attempts += 1
            env.reset()
            for _ in range(args.settle_steps):
                env.step(zero_action)
            for _ in range(args.render_warmup):
                env.unwrapped.sim.render()

            frame = _read_camera_frame(env)
            objects = _extract_objects(env, frame, obj_class)
            if not objects:
                print(f"[{object_type}] skip (not visible)")
                continue

            robot_state = _read_robot_state(env)
            esa_label = _build_esa_label(objects, obj_class, f"앞에 있는 {object_type}를 집어라")
            write_episode(
                output_root=out_dir,
                episode_idx=generated,
                rgb=frame["rgb"],
                objects=objects,
                robot_state=robot_state,
                esa_label=esa_label,
                depth=frame["depth"],
                camera=_camera_metadata(
                    env,
                    camera_intrinsics_from_sensor(env.unwrapped.scene["esa_camera"]),
                ),
            )
            print(f"[{object_type}] saved episode {generated}")
            generated += 1

        env.close()
        print(f"[{object_type}] done: {generated} episodes -> {out_dir}")

    simulation_app.close()
    print("\nALL OBJECT TYPES DONE")


if __name__ == "__main__":
    main()
