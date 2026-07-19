import json
import sys
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from webapp.server import WebHTTPServer, WebRequestHandler, _jsonable


class FakeSession:
    def __init__(self):
        self.instructions = []
        self.reset_to = None

    def snapshot(self):
        return {
            "phase": "idle", "message": "ready", "busy": False,
            "success": None, "scenario": "place_inside_tray", "revision": 1,
            "scenarios": ["place_inside_tray"], "esa": None,
            "execution": None, "errors": [],
        }

    def frame(self):
        return b"fake-jpeg"

    def video(self):
        return b"fake-mp4"

    def submit(self, instruction):
        self.instructions.append(instruction)
        return True, "accepted"

    def reset(self, scenario=None):
        self.reset_to = scenario
        return True, "reset"


def test_jsonable_converts_mujoco_numpy_values():
    payload = _jsonable(
        {
            "contact": np.bool_(True),
            "height": np.float64(0.16),
            "position": np.array([0.1, 0.2, 0.3]),
        }
    )

    assert payload == {
        "contact": True,
        "height": 0.16,
        "position": [0.1, 0.2, 0.3],
    }
    json.dumps(payload)


def _post(url, payload):
    request = Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read())


def test_web_http_state_frame_command_and_reset(tmp_path):
    (tmp_path / "index.html").write_text("<h1>test</h1>", encoding="utf-8")
    session = FakeSession()
    server = WebHTTPServer(("127.0.0.1", 0), WebRequestHandler, session, tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/api/state", timeout=5) as response:
            assert json.loads(response.read())["phase"] == "idle"
        with urlopen(base + "/api/frame.jpg", timeout=5) as response:
            assert response.headers["Content-Type"] == "image/jpeg"
            assert response.read() == b"fake-jpeg"
        with urlopen(base + "/api/video.mp4", timeout=5) as response:
            assert response.headers["Content-Type"] == "video/mp4"
            assert response.read() == b"fake-mp4"
        status, payload = _post(base + "/api/command", {"instruction": "파란 블록을 집어"})
        assert status == 202 and payload["ok"]
        assert session.instructions == ["파란 블록을 집어"]
        status, payload = _post(base + "/api/reset", {"scenario": "place_inside_tray"})
        assert status == 202 and payload["ok"]
        assert session.reset_to == "place_inside_tray"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_web_http_rejects_invalid_json(tmp_path):
    (tmp_path / "index.html").write_text("ok", encoding="utf-8")
    server = WebHTTPServer(("127.0.0.1", 0), WebRequestHandler, FakeSession(), tmp_path)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        request = Request(
            f"http://127.0.0.1:{server.server_port}/api/command",
            data=b"not-json", headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            urlopen(request, timeout=5)
            raise AssertionError("expected HTTP 400")
        except HTTPError as exc:
            assert exc.code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
