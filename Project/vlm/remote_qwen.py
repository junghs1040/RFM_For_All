"""Standard-library HTTP client for the remote Qwen ESA service."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from esa.schema import ExecutableSemanticAction
from esa.validator import validate_esa


@dataclass
class RemoteGenerationResult:
    esa: ExecutableSemanticAction | None
    valid: bool
    errors: list[str] = field(default_factory=list)
    raw_text: str = ""


class RemoteQwenClient:
    """Send one rendered observation to Qwen and verify its typed response locally."""

    def __init__(
        self,
        endpoint: str,
        *,
        api_key: str | None = None,
        timeout_s: float = 180.0,
        max_response_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        endpoint = endpoint.rstrip("/")
        if not endpoint.endswith("/v1/esa/generate"):
            endpoint += "/v1/esa/generate"
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_response_bytes = max_response_bytes

    @staticmethod
    def _encode_image(image: Image.Image) -> str:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def generate_executable(
        self, image: Image.Image, instruction: str, object_ids: list[str]
    ) -> RemoteGenerationResult:
        body = json.dumps(
            {
                "protocol_version": "1.0",
                "image_png_base64": self._encode_image(image),
                "instruction": instruction,
                "object_ids": object_ids,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.endpoint, data=body, headers=headers, method="POST")

        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read(self.max_response_bytes + 1)
        except HTTPError as exc:
            detail = exc.read(8192).decode("utf-8", errors="replace")
            return RemoteGenerationResult(
                None, False, [f"remote HTTP {exc.code}: {detail}"]
            )
        except (URLError, TimeoutError, OSError) as exc:
            return RemoteGenerationResult(None, False, [f"remote connection failed: {exc}"])

        if len(raw) > self.max_response_bytes:
            return RemoteGenerationResult(None, False, ["remote response too large"])
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return RemoteGenerationResult(None, False, [f"invalid remote JSON: {exc}"])

        raw_text = str(payload.get("raw_text", ""))
        errors = [str(error) for error in payload.get("errors", [])]
        if payload.get("protocol_version") != "1.0":
            errors.append("unsupported remote protocol_version")
        if not payload.get("valid") or payload.get("esa") is None:
            return RemoteGenerationResult(None, False, errors, raw_text)

        try:
            esa = ExecutableSemanticAction.model_validate(payload["esa"])
        except Exception as exc:
            return RemoteGenerationResult(
                None, False, errors + [f"remote ESA schema failure: {exc}"], raw_text
            )

        candidates = set(object_ids)
        if esa.target.object_id not in candidates:
            errors.append("remote target is outside local perception candidates")
        effect_object = esa.desired_effect.object
        if effect_object.upper() != "NONE" and effect_object not in candidates:
            errors.append("remote effect object is outside local perception candidates")
        validation = validate_esa(esa)
        errors.extend(validation.errors)
        if errors or esa.status != "ok":
            if esa.status != "ok":
                errors.append(f"remote ESA status is {esa.status!r}")
            return RemoteGenerationResult(esa, False, errors, raw_text)
        return RemoteGenerationResult(esa, True, raw_text=raw_text)
