"""Online bridge: MuJoCo vision + text -> Qwen full ESA -> ActionExecutor.

This is the generative VLM baseline and does not use the trained ESA Query Decoder.
Run from ``Project/`` in an environment containing torch/transformers and MuJoCo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from enum import Enum
from pathlib import Path

import mujoco
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from executor.mujoco_handlers import build_mujoco_action_executor
from sim.mujoco_esa_datagen import (
    _camera,
    _camera_to_robot_base,
    _intrinsics,
    _render_rgbd_segmentation,
)
from sim.mujoco_task_scenarios import SCENARIOS, _configure_scene, _extract_objects


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def _jsonable(value):
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, dict):
        return {str(_jsonable(key)): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _render_observation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scenario_name: str,
    width: int,
    height: int,
) -> tuple[Image.Image, list[dict]]:
    scenario = SCENARIOS[scenario_name]
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        camera = _camera()
        intrinsics = _intrinsics(width, height, model.vis.global_.fovy)
        rgb, depth, segmentation = _render_rgbd_segmentation(renderer, data, camera)
        robot_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "robot_base"
        )
        camera_to_base = _camera_to_robot_base(
            renderer, model.body_pos[robot_id].copy()
        )
        objects = _extract_objects(
            model,
            data,
            scenario,
            depth,
            segmentation,
            intrinsics,
            camera_to_base,
        )
    finally:
        renderer.close()
    return Image.fromarray(rgb), objects


def _render_final(
    model: mujoco.MjModel, data: mujoco.MjData, width: int, height: int
) -> Image.Image:
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=_camera())
        return Image.fromarray(renderer.render().copy())
    finally:
        renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MuJoCo RGB + text -> Qwen generated ESA -> ActionExecutor"
    )
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="press_button")
    parser.add_argument(
        "--instruction",
        help="작업 명령. 생략하면 선택한 scenario의 기본 instruction을 사용",
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument(
        "--vlm-endpoint",
        help="원격 Qwen base URL 또는 /v1/esa/generate 전체 URL",
    )
    parser.add_argument(
        "--vlm-api-key", default=os.environ.get("QWEN_ESA_API_KEY")
    )
    parser.add_argument("--vlm-timeout", type=float, default=180.0)
    parser.add_argument("--execute", action="store_true", help="검증된 ESA를 MuJoCo에서 실행")
    parser.add_argument("--width", type=int, default=320)
    parser.add_argument("--height", type=int, default=240)
    parser.add_argument("--output", type=Path, default=Path("outputs/mujoco_vlm_executor"))
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]
    instruction = args.instruction or scenario.instruction
    scene = Path(__file__).resolve().parents[1] / "sim" / "mujoco_assets" / "colored_blocks_scene.xml"
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    _configure_scene(model, data, scenario)

    image, objects = _render_observation(
        model, data, args.scenario, args.width, args.height
    )
    object_ids = [str(record["object_id"]) for record in objects]
    if not object_ids:
        raise RuntimeError("RGB-D/segmentation에서 실행 가능한 객체를 찾지 못했습니다.")

    args.output.mkdir(parents=True, exist_ok=True)
    image.save(args.output / "input.png")
    (args.output / "instruction.txt").write_text(instruction, encoding="utf-8")
    print(f"[perception] objects={object_ids}")
    print(f"[instruction] {instruction}")

    if args.vlm_endpoint:
        from vlm.remote_qwen import RemoteQwenClient

        generator = RemoteQwenClient(
            args.vlm_endpoint,
            api_key=args.vlm_api_key,
            timeout_s=args.vlm_timeout,
        )
        print(f"[vlm] remote endpoint={generator.endpoint}")
    else:
        from models.qwen_esa_generator import QwenESAGenerator

        generator = QwenESAGenerator(
            model_id=args.model_id,
            device=args.device,
            load_in_4bit=not args.no_4bit,
        )
        print(f"[vlm] local model={args.model_id}")
    generated = generator.generate_executable(image, instruction, object_ids)
    (args.output / "vlm_raw.txt").write_text(generated.raw_text, encoding="utf-8")
    if not generated.valid or generated.esa is None:
        payload = {"valid": False, "errors": generated.errors}
        (args.output / "generation_result.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise RuntimeError("VLM ESA validation failed: " + "; ".join(generated.errors))

    esa = generated.esa
    esa_payload = esa.to_yaml_dict()
    (args.output / "esa.json").write_text(
        json.dumps(esa_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[esa] " + json.dumps(esa_payload, ensure_ascii=False))

    if not args.execute:
        print("[done] ESA generated and validated. Add --execute to run it in MuJoCo.")
        return

    execution = build_mujoco_action_executor(model, data).execute(esa)
    execution_payload = _jsonable(asdict(execution))
    (args.output / "execution.json").write_text(
        json.dumps(execution_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _render_final(model, data, args.width, args.height).save(args.output / "final.png")
    print(
        f"[execution] success={execution.success} state={execution.final_state.value} "
        f"handler={execution.handler_name} backend={execution.backend_kind}"
    )
    if not execution.success:
        raise RuntimeError(execution.error or "ESA execution failed")


if __name__ == "__main__":
    main()
