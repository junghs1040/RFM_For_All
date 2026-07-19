"""Local web server connecting a browser to MuJoCo and remote Qwen.

The browser never receives the remote Qwen API key.  A session owns exactly one
MuJoCo model/data pair and serializes commands so that simulation state cannot be
mutated concurrently.
"""

from __future__ import annotations

import json
import threading
import uuid
from dataclasses import asdict
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import mujoco
import numpy as np
from PIL import Image

from executor.mujoco_handlers import build_mujoco_action_executor
from scripts.run_mujoco_vlm_executor import _render_final, _render_observation
from sim.mujoco_task_scenarios import SCENARIOS, _configure_scene
from sim.mujoco_video_recorder import record_simulation


MAX_COMMAND_BYTES = 16 * 1024
MAX_INSTRUCTION_CHARS = 1000
SCENE_PATH = (
    Path(__file__).resolve().parents[1]
    / "sim"
    / "mujoco_assets"
    / "colored_blocks_scene.xml"
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.name.lower()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(_jsonable(key)): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _jpeg(image: Image.Image, quality: int = 88) -> bytes:
    import io

    output = io.BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=quality)
    return output.getvalue()


class MujocoWebSession:
    """Persistent MuJoCo scene plus an asynchronous VLM/executor command queue."""

    def __init__(
        self,
        generator: Any,
        *,
        scenario_name: str = "free_blocks",
        width: int = 640,
        height: int = 480,
    ) -> None:
        if scenario_name not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario_name}")
        self.generator = generator
        self.width = width
        self.height = height
        self._lock = threading.RLock()
        self._busy = False
        self._revision = 0
        self._state: dict[str, Any] = {}
        self.model: mujoco.MjModel
        self.data: mujoco.MjData
        self.scenario_name = scenario_name
        self._frame = b""
        self._video_path: Path | None = None
        self._video_id: str | None = None
        self._video_dir = Path(__file__).resolve().parents[1] / "outputs" / "mujoco_web" / "videos"
        self._load_scene(scenario_name)

    def _load_scene(self, scenario_name: str) -> None:
        model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
        data = mujoco.MjData(model)
        _configure_scene(model, data, SCENARIOS[scenario_name])
        frame = _jpeg(_render_final(model, data, self.width, self.height))
        self.model, self.data = model, data
        self.scenario_name = scenario_name
        self._frame = frame
        self._video_path = None
        self._video_id = None
        self._revision += 1
        self._state = {
            "phase": "idle",
            "message": "명령을 입력해 주세요.",
            "busy": False,
            "success": None,
            "instruction": "",
            "esa": None,
            "execution": None,
            "errors": [],
            "video_url": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                **self._state,
                "scenario": self.scenario_name,
                "revision": self._revision,
                "scenarios": sorted(SCENARIOS),
            }

    def frame(self) -> bytes:
        with self._lock:
            return self._frame

    def video(self) -> bytes | None:
        with self._lock:
            path = self._video_path
            if path is None or not path.is_file():
                return None
            return path.read_bytes()

    def reset(self, scenario_name: str | None = None) -> tuple[bool, str]:
        with self._lock:
            if self._busy:
                return False, "작업 실행 중에는 장면을 리셋할 수 없습니다."
            selected = scenario_name or self.scenario_name
            if selected not in SCENARIOS:
                return False, f"알 수 없는 장면입니다: {selected}"
            self._load_scene(selected)
            return True, "장면을 초기화했습니다."

    def submit(self, instruction: str) -> tuple[bool, str]:
        instruction = instruction.strip()
        if not instruction:
            return False, "명령을 입력해 주세요."
        if len(instruction) > MAX_INSTRUCTION_CHARS:
            return False, f"명령은 {MAX_INSTRUCTION_CHARS}자 이하여야 합니다."
        with self._lock:
            if self._busy:
                return False, "이미 다른 작업을 실행하고 있습니다."
            self._busy = True
            self._state = {
                "phase": "perceiving",
                "message": "MuJoCo 장면을 인식하고 있습니다.",
                "busy": True,
                "success": None,
                "instruction": instruction,
                "esa": None,
                "execution": None,
                "errors": [],
                "video_url": None,
            }
        threading.Thread(
            target=self._run_command,
            args=(instruction,),
            name="mujoco-web-command",
            daemon=True,
        ).start()
        return True, "명령을 접수했습니다."

    def _set_phase(self, phase: str, message: str) -> None:
        with self._lock:
            self._state["phase"] = phase
            self._state["message"] = message

    def _finish_error(self, message: str, errors: list[str] | None = None) -> None:
        with self._lock:
            self._busy = False
            self._state.update(
                phase="failed",
                message=message,
                busy=False,
                success=False,
                errors=errors or [message],
            )

    def _run_command(self, instruction: str) -> None:
        try:
            # Renderer and model access stay under the same lock as reset/execution.
            with self._lock:
                image, objects = _render_observation(
                    self.model,
                    self.data,
                    self.scenario_name,
                    self.width,
                    self.height,
                )
            object_ids = [str(record["object_id"]) for record in objects]
            if not object_ids:
                self._finish_error("화면에서 실행 가능한 객체를 찾지 못했습니다.")
                return

            self._set_phase("reasoning", "원격 Qwen이 명령을 ESA로 변환하고 있습니다.")
            generated = self.generator.generate_executable(image, instruction, object_ids)
            if not generated.valid or generated.esa is None:
                errors = [str(error) for error in generated.errors]
                self._finish_error("Qwen이 유효한 행동을 만들지 못했습니다.", errors)
                return

            esa = generated.esa
            esa_payload = _jsonable(esa.to_yaml_dict())
            with self._lock:
                self._state["esa"] = esa_payload
            self._set_phase("executing", "MuJoCo에서 행동을 실행하고 있습니다.")

            video_id = uuid.uuid4().hex
            video_path = self._video_dir / f"{video_id}.mp4"
            with self._lock:
                with record_simulation(
                    self.model,
                    self.data,
                    video_path,
                    width=self.width,
                    height=self.height,
                    fps=20,
                ):
                    result = build_mujoco_action_executor(self.model, self.data).execute(esa)
                self._frame = _jpeg(
                    _render_final(self.model, self.data, self.width, self.height)
                )
                self._video_path = video_path
                self._video_id = video_id
                self._revision += 1

            execution_payload = _jsonable(asdict(result))
            with self._lock:
                self._busy = False
                self._state.update(
                    phase="succeeded" if result.success else "failed",
                    message=(
                        "작업을 완료했습니다. 재생 버튼을 눌러 실행 영상을 확인하세요."
                        if result.success
                        else "작업은 실패했지만 실행 영상을 확인할 수 있습니다."
                    ),
                    busy=False,
                    success=result.success,
                    execution=execution_payload,
                    errors=[] if result.success else [result.error or "execution failed"],
                    video_url=f"/api/video.mp4?v={video_id}",
                )
        except Exception as exc:
            self._finish_error(f"{type(exc).__name__}: {exc}")


class WebHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, session: MujocoWebSession, static_dir: Path):
        super().__init__(address, handler)
        self.session = session
        self.static_dir = static_dir


class WebRequestHandler(BaseHTTPRequestHandler):
    server: WebHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        print(f"[web] {self.address_string()} - {format % args}")

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        self._send(
            status,
            "application/json; charset=utf-8",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        )

    def _read_json(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_COMMAND_BYTES:
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "message": "잘못된 요청 크기입니다."})
            return None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "message": "JSON 요청이 필요합니다."})
            return None
        if not isinstance(payload, dict):
            self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "message": "JSON 객체가 필요합니다."})
            return None
        return payload

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/state":
            self._json(HTTPStatus.OK, self.server.session.snapshot())
            return
        if path == "/api/frame.jpg":
            self._send(HTTPStatus.OK, "image/jpeg", self.server.session.frame())
            return
        if path == "/api/video.mp4":
            video = self.server.session.video()
            if video is None:
                self._json(HTTPStatus.NOT_FOUND, {"ok": False, "message": "video not ready"})
            else:
                self._send(HTTPStatus.OK, "video/mp4", video)
            return
        if path in {"/", "/index.html"}:
            body = (self.server.static_dir / "index.html").read_bytes()
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", body)
            return
        self._json(HTTPStatus.NOT_FOUND, {"ok": False, "message": "not found"})

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        payload = self._read_json()
        if payload is None:
            return
        if path == "/api/command":
            ok, message = self.server.session.submit(str(payload.get("instruction", "")))
        elif path == "/api/reset":
            scenario = payload.get("scenario")
            ok, message = self.server.session.reset(
                str(scenario) if scenario is not None else None
            )
        else:
            self._json(HTTPStatus.NOT_FOUND, {"ok": False, "message": "not found"})
            return
        self._json(HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT, {"ok": ok, "message": message})
