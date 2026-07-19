"""Start the local MuJoCo browser UI backed by a remote Qwen server."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.mujoco_task_scenarios import SCENARIOS
from vlm.remote_qwen import RemoteQwenClient
from webapp.server import MujocoWebSession, WebHTTPServer, WebRequestHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Local MuJoCo web UI + remote Qwen")
    parser.add_argument(
        "--vlm-endpoint",
        default=os.environ.get("QWEN_ESA_ENDPOINT"),
        help="Remote Qwen base URL (or set QWEN_ESA_ENDPOINT)",
    )
    parser.add_argument("--vlm-api-key", default=os.environ.get("QWEN_ESA_API_KEY"))
    parser.add_argument("--vlm-timeout", type=float, default=180.0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="free_blocks")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if not args.vlm_endpoint:
        parser.error("--vlm-endpoint or QWEN_ESA_ENDPOINT is required")

    client = RemoteQwenClient(
        args.vlm_endpoint,
        api_key=args.vlm_api_key,
        timeout_s=args.vlm_timeout,
    )
    session = MujocoWebSession(
        client,
        scenario_name=args.scenario,
        width=args.width,
        height=args.height,
    )
    static_dir = Path(__file__).resolve().parents[1] / "webapp" / "static"
    server = WebHTTPServer((args.host, args.port), WebRequestHandler, session, static_dir)
    shown_host = "localhost" if args.host in {"127.0.0.1", "0.0.0.0"} else args.host
    print(f"[web] open http://{shown_host}:{server.server_port}")
    print(f"[web] Qwen endpoint: {client.endpoint}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web] shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
