"""Isaac Sim을 띄우고 isaac.sim.mcp_extension을 활성화해 localhost:8766 서버를 연다.

isaac-sim-mcp는 2단계 구조다:
  - (이 스크립트) Isaac Sim 내부 extension -> localhost:8766에서 대기
  - Claude Code에 등록된 MCP 서버(isaac_mcp/server.py) -> 8766에 socket으로 붙음

사용자가 pip 기반 Isaac Sim 5.0(env_isaaclab)을 쓰므로 `isaac-sim.sh` 대신 이 Python 런처를 쓴다.
이 프로세스가 살아있는 동안에만 8766이 열려 있고 MCP tool이 실제로 동작한다.

실행 (env_isaaclab):
    # GUI로 (권장, 결과를 눈으로 봄):
    python sim/launch_isaac_mcp.py
    # 서버만 필요하면 헤드리스:
    python sim/launch_isaac_mcp.py --headless

    실행 후 터미널에 "Isaac Sim MCP server started on localhost:8766" 가 뜨면 준비 완료.
    이 창을 켜 둔 채로 Claude에서 isaac-sim MCP tool을 사용하면 된다. Ctrl+C로 종료.
"""

from __future__ import annotations

import argparse
from pathlib import Path

# isaac-sim-mcp repo 위치 (extension 폴더 isaac.sim.mcp_extension의 부모)
DEFAULT_EXT_FOLDER = r"C:/Users/c/Desktop/RFM/RFM/isaac-sim-mcp"
EXTENSION_ID = "isaac.sim.mcp_extension"


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Isaac Sim with the MCP extension enabled")
    parser.add_argument("--ext-folder", type=str, default=DEFAULT_EXT_FOLDER)
    parser.add_argument("--headless", action="store_true", help="GUI 없이 서버만 (테스트/서버 전용)")
    args = parser.parse_args()

    ext_folder = str(Path(args.ext_folder).resolve())

    from isaaclab.app import AppLauncher

    # 카메라 렌더까지 필요하진 않지만, MCP tool이 씬을 만들 수 있으므로 GUI 기본.
    app_launcher = AppLauncher(headless=args.headless)
    simulation_app = app_launcher.app

    import carb
    import omni.kit.app

    # 1) extension 검색 경로에 repo 폴더 추가
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.add_path(ext_folder)
    print(f"[launch] added ext search path: {ext_folder}")

    # 1.5) 이 확장은 Isaac Sim 4.2용이라 구 module 이름(omni.isaac.core / omni.isaac.nucleus)을
    #      import 시점에 바로 부른다. 5.0에서는 이들이 extsDeprecated로 있고 기본 비활성이라,
    #      MCP 확장보다 먼저 명시적으로 켜줘야 ModuleNotFoundError가 안 난다.
    for dep in ("omni.isaac.core", "omni.isaac.nucleus"):
        enabled = manager.set_extension_enabled_immediate(dep, True)
        print(f"[launch] enable dependency '{dep}': {enabled}")

    # 2) extension 활성화 (즉시). 실패 시 로그로 원인 확인.
    ok = manager.set_extension_enabled_immediate(EXTENSION_ID, True)
    print(f"[launch] enable '{EXTENSION_ID}': {ok}")
    if not manager.is_extension_enabled(EXTENSION_ID):
        carb.log_error(
            f"[launch] '{EXTENSION_ID}' 활성화 실패. ext-folder 경로/의존성(omni.isaac.core 등)을 확인하세요."
        )

    print("[launch] Isaac Sim MCP extension 활성화 완료. 8766 서버가 뜨면 준비 완료.")
    print("[launch] 이 창을 켜 둔 채로 Claude의 isaac-sim MCP tool을 사용하세요. (Ctrl+C 종료)")

    # 3) 앱을 계속 update 하여 8766 서버 스레드가 살아있게 유지
    try:
        while simulation_app.is_running():
            simulation_app.update()
    except KeyboardInterrupt:
        print("[launch] 종료 요청 수신")
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
