"""Persistent remote Qwen server for low-power MuJoCo clients."""

from __future__ import annotations

import argparse
import base64
import binascii
import hmac
import io
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


class QwenHTTPServer(ThreadingHTTPServer):
    generator = None
    api_key: str | None = None
    max_request_bytes: int = 16 * 1024 * 1024
    generation_lock = threading.Lock()


class QwenRequestHandler(BaseHTTPRequestHandler):
    server: QwenHTTPServer

    def _send(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _authorized(self) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied, f"Bearer {expected}")

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path == "/health":
            self._send(200, {"status": "ok", "model_loaded": self.server.generator is not None})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        if self.path != "/v1/esa/generate":
            self._send(404, {"error": "not found"})
            return
        if not self._authorized():
            self._send(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send(400, {"error": "invalid Content-Length"})
            return
        if length <= 0 or length > self.server.max_request_bytes:
            self._send(413, {"error": "request too large or empty"})
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if payload.get("protocol_version") != "1.0":
                raise ValueError("unsupported protocol_version")
            instruction = str(payload["instruction"]).strip()
            object_ids = payload["object_ids"]
            if not instruction:
                raise ValueError("instruction is empty")
            if len(instruction) > 20_000:
                raise ValueError("instruction is too long")
            if not isinstance(object_ids, list) or not all(
                isinstance(value, str) and value for value in object_ids
            ):
                raise ValueError("object_ids must be a non-empty string list")
            if not object_ids:
                raise ValueError("object_ids is empty")
            if len(object_ids) > 256:
                raise ValueError("too many object IDs")
            image_bytes = base64.b64decode(payload["image_png_base64"], validate=True)
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            if image.width * image.height > 4_000_000:
                raise ValueError("image has too many pixels")
        except (
            KeyError,
            TypeError,
            ValueError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            binascii.Error,
            UnidentifiedImageError,
            Image.DecompressionBombError,
        ) as exc:
            self._send(400, {"error": f"invalid request: {exc}"})
            return

        # One model instance shares one GPU; serialize generation to avoid overlapping VRAM spikes.
        try:
            with self.server.generation_lock:
                generated = self.server.generator.generate_executable(
                    image, instruction, object_ids
                )
        except Exception as exc:
            self._send(500, {"error": f"generation failed: {type(exc).__name__}: {exc}"})
            return
        self._send(
            200,
            {
                "protocol_version": "1.0",
                "valid": generated.valid,
                "errors": generated.errors,
                "raw_text": generated.raw_text,
                "esa": (
                    generated.esa.model_dump(mode="json")
                    if generated.esa is not None
                    else None
                ),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Qwen ESA generation over HTTP")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--api-key", default=os.environ.get("QWEN_ESA_API_KEY"))
    parser.add_argument("--max-request-mb", type=int, default=16)
    args = parser.parse_args()

    from models.qwen_esa_generator import QwenESAGenerator

    print(f"[qwen-server] loading {args.model_id} on {args.device} ...")
    generator = QwenESAGenerator(
        model_id=args.model_id,
        device=args.device,
        load_in_4bit=not args.no_4bit,
    )
    server = QwenHTTPServer((args.host, args.port), QwenRequestHandler)
    server.generator = generator
    server.api_key = args.api_key
    server.max_request_bytes = args.max_request_mb * 1024 * 1024
    if not server.api_key:
        print("[qwen-server] WARNING: no API key; use only behind a private authenticated tunnel")
    print(f"[qwen-server] listening on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[qwen-server] stopping")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
