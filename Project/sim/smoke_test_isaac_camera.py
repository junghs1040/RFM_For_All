"""LEGACY OPTIONAL: Isaac Sim 헤드리스 카메라 스모크 테스트.

목적: 라벨 추출 로직을 채우기 전에, 아래가 실제로 동작하는지부터 확인한다.
  1) Isaac Sim이 헤드리스로 뜨는가
  2) Lift 태스크 env가 카메라와 함께 생성되는가
  3) 몇 스텝 굴린 뒤 RGB / depth / instance segmentation 프레임을 읽을 수 있는가
  4) instance segmentation의 idToLabels 매핑이 나오는가

성공하면 out_dir에 rgb.png / depth 미리보기 / seg 미리보기를 저장한다.

실행 (env_isaaclab 활성화 상태에서):
    python sim/smoke_test_isaac_camera.py --headless --out ./_isaac_smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="Isaac-Lift-Cube-Franka-v0")
    parser.add_argument("--out", type=str, default="./_isaac_smoke")
    parser.add_argument("--num-warmup-steps", type=int, default=30)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    # --- AppLauncher를 가장 먼저 (enable_cameras=True 필수: 카메라 렌더링 활성화) ---
    from isaaclab.app import AppLauncher

    app_launcher = AppLauncher(headless=args.headless, enable_cameras=True)
    simulation_app = app_launcher.app

    import gymnasium as gym
    import numpy as np
    import torch
    from PIL import Image

    import isaaclab_tasks  # noqa: F401  (task registry)
    from isaaclab_tasks.utils import parse_env_cfg

    from sim.esa_camera_cfg import (
        add_esa_camera,
        camera_intrinsics_from_sensor,
        tag_scene_semantics,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[smoke] parsing env cfg: {args.task}")
    env_cfg = parse_env_cfg(args.task, num_envs=1)
    add_esa_camera(env_cfg, width=224, height=224)
    tag_scene_semantics(env_cfg, object_class="cube")

    print("[smoke] creating env (Isaac Sim scene 구성 중, 수 분 걸릴 수 있음)...")
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()

    print(f"[smoke] warmup {args.num_warmup_steps} steps...")
    action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    for _ in range(args.num_warmup_steps):
        env.step(action)

    # --- 카메라 센서 접근 ---
    camera = env.unwrapped.scene["esa_camera"]
    output = camera.data.output
    info = camera.data.info[0]  # env 0

    print("\n[smoke] camera.data.output keys:", list(output.keys()))
    for key, tensor in output.items():
        print(f"  {key:28s} shape={tuple(tensor.shape)} dtype={tensor.dtype}")

    print("\n[smoke] instance_segmentation info keys:", list(info.keys()))
    seg_info = info.get("instance_segmentation_fast", {})
    id_to_labels = seg_info.get("idToLabels", {})
    print("[smoke] idToLabels:")
    for k, v in list(id_to_labels.items())[:12]:
        print(f"    {k}: {v}")

    # --- 프레임 저장 ---
    rgb = output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
    Image.fromarray(rgb).save(out_dir / "rgb.png")

    depth = output["distance_to_image_plane"][0].cpu().numpy().squeeze()
    depth_vis = np.clip(depth, 0, 2.0) / 2.0
    Image.fromarray((depth_vis * 255).astype(np.uint8)).save(out_dir / "depth.png")

    seg = output["instance_segmentation_fast"][0].cpu().numpy().squeeze().astype(np.int32)
    # 정수 id map을 보기 좋게 정규화해서 미리보기 저장
    seg_vis = (seg - seg.min()) / max(1, (seg.max() - seg.min())) * 255
    Image.fromarray(seg_vis.astype(np.uint8)).save(out_dir / "instance_seg.png")

    intr = camera_intrinsics_from_sensor(camera)
    print(f"\n[smoke] intrinsics: {intr}")
    print(f"[smoke] unique instance ids in frame: {np.unique(seg).tolist()[:20]}")
    print(f"\n[smoke] saved rgb/depth/seg previews -> {out_dir.resolve()}")
    print("\nISAAC CAMERA SMOKE TEST OK")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
