# MuJoCo 시뮬레이션 환경과 태스크

이 문서는 `sim/` 아래에서 실제로 사용 중인 MuJoCo 장면과, 그 위에서 정의된 태스크들을
스크린샷과 함께 정리한다. 모든 이미지는 `.venv-mujoco`에서 아래 3.의 명령을 그대로 실행해
생성했으며, `sim/docs/images/`에 커밋되어 있다.

## 웹 작업 콘솔 빠른 실행

원격 Qwen endpoint가 준비되어 있다면 로컬 MuJoCo PC에서 다음과 같이 실행한다.

Colab을 사용할 때는 `notebooks/qwen_remote_colab.ipynb`를 Colab의 T4 GPU
런타임에서 실행한다. 서버 소스가 노트북에 내장되어 있어 별도 ZIP 업로드는 필요 없다.
모델 로딩이 끝나면 노트북이 아래 환경 변수에 넣을 실제 endpoint와 API key를 출력한다.
동시에 `qwen_esa_connection.json`을 다운로드한다. 이 파일이 Downloads 폴더에 있으면
아래 한 명령이 health 확인, 환경 변수 적용, 로컬 서버 시작과 브라우저 열기를 처리한다.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_mujoco_from_colab.ps1
```

```powershell
cd Project
$env:QWEN_ESA_ENDPOINT = "https://YOUR-QWEN-TUNNEL"
$env:QWEN_ESA_API_KEY = "원격 서버와 같은 키"
.\.venv-mujoco\Scripts\python.exe scripts\serve_mujoco_web.py `
  --scenario place_inside_tray --port 8080
```

`http://localhost:8080`에서 장면 선택, 리셋, 자연어 명령 입력, ESA와 predicate
결과 확인이 가능하다. 상세 내용은 `webapp/README.md`를 참고한다.
실행 과정은 실시간 스트리밍하지 않고 20fps H.264 MP4로 저장한다. 작업이 끝나면
장면 창에 영상 재생 버튼이 나타나며, 파일은 `outputs/mujoco_web/videos/`에 남는다.

## 1. 기본 장면 — `mujoco_assets/colored_blocks_scene.xml`

모든 태스크가 공유하는 단일 물리 장면이다. 테이블 위에 6축 매니퓰레이터와 150mm로 열리는
평행 그리퍼가 있고, 색이 다른 블록 4개(red/blue/yellow/green)가 기본 배치되어 있다.
태스크별 fixture(트레이, 버튼, 서랍, peg/hole, 스펀지/패널, 장애물 벽 등)는 평소에는
바닥 아래(z=-2)에 숨어 있다가, 각 시나리오가 `_configure_scene()`에서 필요한 것만
테이블 위로 옮겨서 사용한다 — 즉 XML 자체는 하나이고, 시나리오는 그 위에 씌우는 설정이다.

| 항목 | 값 |
|---|---|
| 로봇 | 6-DOF hinge joint 매니퓰레이터, position actuator(`a1`~`a6`), TCP site 기준 IK |
| 그리퍼 | 평행 2-finger, `left_finger_joint`/`right_finger_joint`, 각 손가락에 touch sensor |
| 카메라 | RGB-D + instance segmentation 렌더링용 고정 카메라 1대 + 손목 카메라 |
| 물리 | `timestep=0.002`, `implicitfast` integrator, 블록마다 개별 질량/마찰 |

![기본 장면 4카메라 뷰](docs/images/00_base_scene_montage.png)
*`mujoco_colored_blocks_demo.py` 출력 — front / robot-side / table-side / overhead 4개 시점.*

재현: `.venv-mujoco/Scripts/python.exe sim/mujoco_colored_blocks_demo.py`

## 2. Baseline 태스크 — GRASP_AND_LIFT (side-grasp)

`sim/grasp_executor.py`의 `GraspExecutor`가 구현하는, 현재 유일하게 **실제 6축 팔 IK로
동작하는** 액션이다. 문서상 "Action Generator v0"이며 ESA 파싱 없이 블록 이름을 직접
받아 pregrasp → 접근 → 닫기 → 들어올림을 수행하고, touch/pose 센서로 성공·실패를 물리
판정한다.

절차:
1. `mujoco_reachability.check_side_grasp_reachability`로 도달성(IK + pregrasp 충돌) 선판정
2. 블록 뒤 -x 0.14m로 pregrasp 이동 (tool +x가 블록을 향함, 손가락 닫힘축은 world y)
3. 블록 중심으로 접근하며 TCP 궤적 기록 → 그 궤적에서 approach 방향 라벨 역산
4. 그리퍼를 닫아 bilateral contact 확인
5. +z 0.15m 들어올려 `object_follows_gripper`/`lift_height_above_threshold` 판정

| | Before | After |
|---|---|---|
| | ![grasp 전](docs/images/01_grasp_and_lift_before.png) | ![grasp 후](docs/images/01_grasp_and_lift_after.png) |

실제 실행 결과 (`red_block`): `outcome=success`, `lift_height_m≈0.151`,
`predicates={bilateral_contact: True, object_follows_gripper: True, lift_height_above_threshold: True, object_dropped: False}`

재현: `.venv-mujoco/Scripts/python.exe sim/grasp_executor.py --block red_block`

## 3. 다중 태스크 시나리오 (8종) — `sim/mujoco_task_scenarios.py`

ESA 모델의 multi-task 학습/평가를 위해 정의된 8개 초기 상태 + 목표 predicate 세트다.
각 시나리오는 `esa_label.json`용 typed label(action_type, target, contact, force, functional
part, success/failure predicates, recovery)을 함께 만든다. 아래 "실행 검증" 열은
`mujoco_scenario_execution_check.py`가 만든 **oracle** 결과다 — 이름 그대로 환경이 목표
상태까지 물리적으로 전이 가능한지와 predicate가 실제로 켜지는지를 검증하는 것이지,
최종 로봇 팔 trajectory controller의 성공을 의미하지 않는다 (아래 항목별로 어떤 방식으로
목표 상태에 도달시켰는지 표기했다).

### 3.1 `push_to_zone`

> "빨간 블록을 빨간 목표 영역까지 밀어라"

| 필드 | 값 |
|---|---|
| action_type | `push` |
| target → desired_effect | `red_block` → `on(red_zone)` |
| contact / force | `sliding_contact` / `rigid_moderate_force` |
| success_predicates | `target_zone_reached`, `stable_force` |
| failure_predicates | `collision`, `object_out_of_workspace`, `excessive_force` |
| recovery | `choose_new_contact_region` |

| Initial | Final |
|---|---|
| ![](docs/images/02_push_to_zone_initial.png) | ![](docs/images/02_push_to_zone_final.png) |

실행 검증: **kinematic teleport 오라클**(장애물을 우회하는 waypoint로 블록을 직접 이동)로
`target_zone_reached=True` 확인. 실제 팔로 미는 physical push는 아직 없음.

### 3.2 `place_inside_tray`

> "파란 블록을 파란 트레이 안에 넣어라"

| 필드 | 값 |
|---|---|
| action_type | `place_inside` |
| target → desired_effect | `blue_block` → `inside(blue_tray)` |
| contact / force | `bilateral` / `minimum_stable_force` |
| success_predicates | `inside_target`, `object_released` |
| failure_predicates | `object_dropped`, `wrong_contact`, `collision` |
| recovery | `open_and_regrasp` |

| Initial | Final |
|---|---|
| ![](docs/images/03_place_inside_tray_initial.png) | ![](docs/images/03_place_inside_tray_final.png) |

실행 검증: kinematic teleport 오라클로 트레이 위 → 안쪽 순서로 이동 후 `inside_target=True`
확인. 실제 grasp-carry-release 시퀀스는 아직 없음.

### 3.3 `stack_blocks`

> "빨간 블록을 파란 블록 위에 안정적으로 쌓아라"

| 필드 | 값 |
|---|---|
| action_type | `place_on` |
| target → desired_effect | `red_block` → `on(blue_block)` |
| contact / force | `bilateral` / `minimum_stable_force` |
| success_predicates | `pose_aligned`, `stack_stable`, `object_released` |
| failure_predicates | `object_toppled`, `object_dropped`, `collision` |
| recovery | `open_and_regrasp` |

| Initial | Final |
|---|---|
| ![](docs/images/04_stack_blocks_initial.png) | ![](docs/images/04_stack_blocks_final.png) |

실행 검증: kinematic teleport 오라클로 블록을 지지 블록 위에 놓고 물리적으로 안정화(500 step
settle)된 후 `stack_stable=True`(xy 정렬 + 높이 + 속도 조건) 확인.

### 3.4 `press_button`

> "패널의 초록색 버튼을 눌러라"

| 필드 | 값 |
|---|---|
| action_type | `press` |
| target → desired_effect | `green_button` → `activated(button_panel)` |
| contact / force | `push_contact` / `high_precision_low_force` |
| functional_part | `button_face` |
| success_predicates | `button_travel_reached`, `button_activated` |
| failure_predicates | `wrong_contact`, `excessive_force` |
| recovery | `return_to_pregrasp` |

| Initial | Final |
|---|---|
| ![](docs/images/05_press_button_initial.png) | ![](docs/images/05_press_button_final.png) |

실행 검증: 버튼 슬라이드 관절에 직접 힘(`qfrc_applied=-12N`, 350 step)을 걸어
`button_activated=True`(travel ≈ 2.6cm) 확인. 팔이 실제로 버튼을 누르는 방식이 아니라
관절 힘을 직접 주입하는 방식이라, 접근 geometry(`push_contact` 방향)는 아직 검증되지 않음.

### 3.5 `open_drawer`

> "서랍의 손잡이를 잡고 서랍을 열어라"

| 필드 | 값 |
|---|---|
| action_type | `open` |
| target → desired_effect | `drawer` → `open` (effect object 없음) |
| contact / force | `pull_contact` / `rigid_moderate_force` |
| functional_part | `handle` |
| success_predicates | `drawer_open_distance_reached` |
| failure_predicates | `wrong_contact`, `persistent_slip`, `collision` |
| recovery | `return_to_pregrasp` |

| Initial | Final |
|---|---|
| ![](docs/images/06_open_drawer_initial.png) | ![](docs/images/06_open_drawer_final.png) |

실행 검증: 서랍 슬라이드 관절에 직접 힘(35N, 650 step)을 걸어 `drawer_open=True`
(travel ≈ 26cm, 임계값 15cm) 확인. `press_button`과 같은 이유로 손잡이를 실제로
잡는 동작은 아직 없음.

### 3.6 `peg_insertion`

> "노란 peg를 사각 구멍에 정렬해서 삽입하라"

| 필드 | 값 |
|---|---|
| action_type | `insert` |
| target → desired_effect | `yellow_peg` → `inserted_into(square_hole)` |
| contact / force | `bilateral` / `high_precision_low_force` |
| success_predicates | `inserted_depth_reached`, `pose_aligned` |
| failure_predicates | `insertion_jam`, `excessive_force`, `collision` |
| recovery | `return_to_pregrasp` |

| Initial | Final |
|---|---|
| ![](docs/images/07_peg_insertion_initial.png) | ![](docs/images/07_peg_insertion_final.png) |

실행 검증: kinematic teleport 오라클로 peg를 구멍 위 → 안쪽으로 이동 후
`inserted_depth_reached=True`(xy 정렬 오차 < 2.5cm, 깊이 조건) 확인.

### 3.7 `wipe_surface`

> "스펀지로 표시된 패널 영역을 닦아라"

| 필드 | 값 |
|---|---|
| action_type | `wipe` |
| target → desired_effect | `sponge` → `covered(wipe_panel)` |
| contact / force | `sliding_contact` / `soft_compliance` |
| functional_part | `surface` |
| success_predicates | `surface_coverage_reached`, `stable_force` |
| failure_predicates | `excessive_force`, `wrong_contact`, `collision` |
| recovery | `return_to_pregrasp` |

| Initial | Final |
|---|---|
| ![](docs/images/08_wipe_surface_initial.png) | ![](docs/images/08_wipe_surface_final.png) |

실행 검증: kinematic teleport 오라클로 스펀지를 5×4 grid boustrophedon 경로로 훑으며
`SurfaceCoverageTracker`가 방문 셀 비율을 누적, `surface_coverage_reached=True`
(coverage ratio 1.0, 임계값 0.6) 확인.

### 3.8 `unreachable_clutter`

> "장애물 뒤에 있는 빨간 블록을 집어라"

| 필드 | 값 |
|---|---|
| action_type | `grasp_and_lift` |
| target → desired_effect | `red_block` → `held_by` (effect object 없음) |
| contact / force | `bilateral` / `minimum_stable_force` |
| success_predicates | `object_follows_gripper` |
| failure_predicates | `unreachable`, `collision` |
| recovery | `request_semantic_replan` |
| expected_reachable | `False` (의도적으로 도달 불가능하게 설계) |

| Initial | Final |
|---|---|
| ![](docs/images/09_unreachable_clutter_initial.png) | ![](docs/images/09_unreachable_clutter_final.png) |

실행 검증: 장애물 벽 뒤(x=0.67) 블록에 대해 `check_side_grasp_reachability`를 실제로
호출 — `unreachable_detected=True`, `reason="pregrasp IK failed"`,
`recovery=request_semantic_replan`. 이 시나리오는 성공 동작이 아니라 **실패를 올바르게
감지하고 알맞은 recovery predicate로 grounding하는지**를 검증하는 케이스다.

## 4. 요약 — 실행 검증 결과 (`outputs/mujoco_scenario_execution/execution_report.md`)

| Scenario | Result | Evidence |
|---|---|---|
| `push_to_zone` | PASS | target_zone_reached=True |
| `place_inside_tray` | PASS | inside_target=True |
| `stack_blocks` | PASS | stack_stable=True |
| `press_button` | PASS | button_activated=True, button_travel_m=0.0259 |
| `open_drawer` | PASS | drawer_open=True, drawer_travel_m=0.2603 |
| `peg_insertion` | PASS | inserted_depth_reached=True |
| `wipe_surface` | PASS | surface_coverage_reached=True, coverage_ratio=1.0000 |
| `unreachable_clutter` | PASS | unreachable_detected=True, recovery=request_semantic_replan |

## 5. 재현 명령

```powershell
cd Project
python -m venv .venv-mujoco
.\.venv-mujoco\Scripts\pip.exe install -r requirements-mujoco.txt

# 1. 기본 장면 4카메라 뷰
.\.venv-mujoco\Scripts\python.exe sim\mujoco_colored_blocks_demo.py

# 2. GRASP_AND_LIFT baseline (side-grasp, 실제 팔 IK)
.\.venv-mujoco\Scripts\python.exe sim\grasp_executor.py --all

# 3. 8개 시나리오 초기 상태 + ESA 라벨 생성
.\.venv-mujoco\Scripts\python.exe sim\mujoco_task_scenarios.py --output .\dataset_scenarios --episodes-per-scenario 20

# 4. 8개 시나리오 목표 상태 oracle 검증 (predicate가 실제로 켜지는지)
.\.venv-mujoco\Scripts\python.exe sim\mujoco_scenario_execution_check.py

# 5. Qwen 환경에서 RGB + 텍스트 -> 완전한 ESA -> MuJoCo 실행
python scripts\run_mujoco_vlm_executor.py --scenario press_button `
  --instruction "패널의 초록색 버튼을 눌러라" --execute
```

## 6. 현재 한계

- **실제 팔로 물체를 옮기거나 조작하는 방식은 `GRASP_AND_LIFT`(side-grasp), `PLACE_ON`(쌓기),
  `PLACE_INSIDE`(트레이), `PRESS`(버튼)에 구현되어 있다** (`sim/arm_controller.py` +
  `sim/motion_handlers.py`, `executor/mujoco_handlers.py`의
  `backend_kind="robot_arm_controller"` handler). grasp 계열은 들어올림 → 목표 위로 이동 →
  내리기 → 놓기를 실제 IK로 수행하며, `tests/test_mujoco_action_executor.py`의
  `test_typed_place_on_esa_drives_robot_arm_controller`,
  `test_typed_place_inside_esa_drives_robot_arm_controller`,
  `test_typed_press_esa_drives_robot_arm_controller`로 회귀 검증한다.
  `place_inside_tray` 시나리오는 고정 좌표상 red_block이 blue_block의 기본 -x grasp 접근을
  막고 있어 그 정확한 배치에서는 `unreachable`을 정직하게 반환한다 (버그가 아니라 실제
  기하학적 한계 — 방해 블록을 치우면 성공).
- PRESS는 ESA의 approach 방향(top-down)을 하드 제약이 아니라 **탐색 가능한 의미적
  목표**로 취급해서 풀었다. `solve_tcp_ik`로 확인해보니 정확한 top-down(0,0,-1)은 이 팔의
  작업공간 어디서도 IK 자체가 안 풀렸는데, `sim/arm_controller.py`의
  `cone_candidate_rotations`(top-down 기준 45도 이내 tilt 후보 생성) +
  `find_trackable_pose`(IK로 풀리는지뿐 아니라 실제로 몰아봐서 서보가 그 자세에 도달하는지까지
  확인)로 물리적으로 도달 가능한 tilt를 찾아 그 각도로 누른다. IK reachable만으로는 부족했다 —
  reachable이라고 나온 자세도 서보가 실제로 못 따라가는 경우가 있었다.
- `PUSH`/`INSERT`/`OPEN`/`WIPE`는 `sim/motion_handlers.py`에 실제 팔 버전을 구현했지만
  아직 신뢰도가 낮아 `executor/mujoco_handlers.py`에는 연결하지 않고 oracle을 그대로 쓴다
  (3.1/3.5/3.6/3.7). 원인은 `sim/motion_handlers.py` 모듈 docstring에 기록:
  - PUSH는 대각선+장애물 경로 계획 부재
  - INSERT는 얇은 peg가 팔이 지나가기만 해도 넘어짐
  - OPEN은 처음엔 회전(roll) 문제로 의심했으나, roll을 바꿔도(identity 포함) 재현되는 것을
    확인해 기각했다. 실제 원인은 손잡이가 캐비닛 상판과 서랍 앞판 사이 좁은 틈에 있어서,
    목표 자세 자체는 충돌이 없는데(`arm_environment_collisions`로 확인) 거기까지 가는
    **경로 도중** 팔이 서랍 앞판에 걸리는 것 — PRESS를 푼 tilt/roll 탐색으로는 못 풀고,
    진짜 충돌회피 경로계획이 필요하다.
  - WIPE는 grasp는 성공하지만 패널까지 옮기는 carry 단계의 정확도가 부족하다.
- ESA 검증·dispatch·predicate 감시·bounded recovery 공통 상태기와 MuJoCo handler adapter는
  구현되어 있다. `scripts/run_mujoco_vlm_executor.py`는 RGB + 사용자 명령을 Qwen에 전달해
  완전한 ESA를 생성하고 이 상태기로 연결한다.

## 7. GPU가 약한 PC: 원격 Qwen + 로컬 MuJoCo

원격 GPU에서는 `scripts/serve_qwen_esa.py`를 실행하고 로컬에서는 endpoint만 지정한다.

```powershell
$env:QWEN_ESA_API_KEY = "원격 서버와 같은 키"
.\.venv-mujoco\Scripts\python.exe scripts\run_mujoco_vlm_executor.py `
  --vlm-endpoint https://YOUR-QWEN-TUNNEL `
  --scenario press_button `
  --instruction "패널의 초록색 버튼을 눌러라" `
  --execute
```

서버 설치와 HTTPS tunnel 보안 주의사항은 `vlm/README.md`에 정리되어 있다.
