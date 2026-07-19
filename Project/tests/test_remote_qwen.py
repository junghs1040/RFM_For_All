import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

from esa.generated_compiler import compile_generated_executable
from scripts.serve_qwen_esa import QwenHTTPServer, QwenRequestHandler
from vlm.remote_qwen import RemoteQwenClient


def _esa():
    return compile_generated_executable(
        {
            "target_object_id": "red_block",
            "target_confidence": 0.9,
            "action_type": "grasp_and_lift",
            "functional_region": {"semantic_part": "body"},
            "contact": {"mode": "bilateral"},
            "force": {"objective": "minimum_stable_force"},
            "desired_effect": {"predicate": "held_by", "object": "NONE"},
            "approach": {
                "direction_object_frame": [-1, 0, 0],
                "precontact_distance_m": 0.14,
            },
            "success_predicates": ["object_follows_gripper"],
            "failure_predicates": ["object_dropped"],
            "recovery": {"default": "open_and_regrasp"},
        },
        ["red_block"],
    )


class FakeGenerator:
    def generate_executable(self, image, instruction, object_ids):
        assert image.size == (8, 8)
        assert instruction == "빨간 블록을 들어라"
        assert object_ids == ["red_block"]
        return SimpleNamespace(
            esa=_esa(), valid=True, errors=[], raw_text='{"ok": true}'
        )


def _server(api_key="secret"):
    server = QwenHTTPServer(("127.0.0.1", 0), QwenRequestHandler)
    server.generator = FakeGenerator()
    server.api_key = api_key
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def test_remote_qwen_round_trip_and_local_validation():
    server, thread = _server()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        client = RemoteQwenClient(endpoint, api_key="secret", timeout_s=5)
        result = client.generate_executable(
            Image.new("RGB", (8, 8), "red"),
            "빨간 블록을 들어라",
            ["red_block"],
        )
        assert result.valid, result.errors
        assert result.esa is not None
        assert result.esa.target.object_id == "red_block"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_remote_qwen_rejects_wrong_api_key():
    server, thread = _server()
    try:
        endpoint = f"http://127.0.0.1:{server.server_port}"
        result = RemoteQwenClient(endpoint, api_key="wrong", timeout_s=5).generate_executable(
            Image.new("RGB", (8, 8)), "빨간 블록을 들어라", ["red_block"]
        )
        assert not result.valid
        assert any("401" in error for error in result.errors)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
