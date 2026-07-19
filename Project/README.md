# RFM ESA: Shared VLM Backbone + Typed Action Decoder

이 프로젝트는 RGB 이미지, 자연어 명령, 로봇 상태를 입력받아 로봇이 실행할 수 있는
`ExecutableSemanticAction`(ESA)을 예측하는 연구용 파이프라인입니다.

Frozen `Qwen2.5-VL-3B`에서 멀티모달 feature를 추출하고, 작은 ESA Query Decoder가
대상 객체, 행동 종류, 접촉 방식, 접근 기하, 힘 전략, 성공·실패 조건과 복구 전략을
typed output으로 예측합니다. 최종 출력은 Pydantic 스키마와 논리 규칙으로 검증한 뒤
JSON/YAML 형태로 Motion Executor에 전달할 수 있습니다.

## 프로젝트 컨셉

이 프로젝트는 VLM이 자연어를 곧바로 모터 명령으로 변환하도록 만들지 않습니다. 대신
시각·언어 추론과 물리 실행 사이에 검증 가능한 중간 표현인
`ExecutableSemanticAction`(ESA)을 둡니다.

> VLM은 **무엇을 해야 하는지** 해석하고, Action Executor는 **어떻게 실행할지**
> 결정하며, predicate는 **실제로 성공했는지** 판단합니다.

예를 들어 사용자가 “앞의 파란 블록을 집어 주세요”라고 입력하면 시스템은 단순한
`grasp` 문자열이 아니라 다음 내용을 포함한 행동 계약을 만듭니다.

- 어떤 객체가 대상인지
- 어떤 행동과 접촉 방식을 사용할지
- 어느 방향과 거리에서 접근할지
- 어떤 힘 전략을 적용할지
- 어떤 상태가 되면 성공인지
- 어떤 현상을 실패로 판단할지
- 실패했을 때 어떤 복구 전략을 사용할지

이를 통해 VLM의 확률적인 출력과 로봇의 결정론적인 안전·실행 계층을 분리할 수 있습니다.
존재하지 않는 객체, ontology 밖의 행동, 논리적으로 모순된 predicate는 물리 실행 전에
로컬 validator가 거부합니다.

## 목표

최종 목표는 작업이 추가될 때마다 조건문을 작성하는 전용 로봇 프로그램이 아니라,
새로운 물체·명령·환경·로봇으로 확장 가능한 Robot Foundation Model 실행 구조를 만드는
것입니다. 이를 위해 다음 목표를 함께 다룹니다.

1. 자연어와 시각 장면을 grounded된 typed action으로 변환합니다.
2. 의미 추론을 특정 로봇이나 시뮬레이터의 제어 명령과 분리합니다.
3. 성공·실패 조건과 recovery를 행동 표현에 명시합니다.
4. 같은 ESA를 MuJoCo handler와 향후 실제 로봇 adapter에서 재사용합니다.
5. 생성형 VLM baseline과 학습형 ESA Query Decoder를 비교할 수 있는 기반을 만듭니다.

## 방법론

현재 프로젝트에는 서로 보완적인 두 ESA 생성 경로가 있습니다.

- **생성형 baseline:** Qwen2.5-VL이 RGB 장면과 자연어 명령을 보고 완전한 ESA JSON을
  생성합니다. 현재 웹 데모가 사용하는 온라인 경로입니다.
- **학습형 decoder:** frozen VLM hidden state, object token, robot-state token을 공유하고
  작은 learnable-query decoder가 ESA의 각 typed field를 예측합니다. 데이터 캐싱과
  학습 코드는 구현되어 있으며, 실제 배포용 checkpoint 학습은 이후 실험 단계입니다.

두 경로의 출력은 모두 동일한 ontology, Pydantic schema와 논리 validator를 통과한 뒤
공통 Action Executor로 전달됩니다. Executor는
`VALIDATING → RESOLVING → PLANNING → EXECUTING → VERIFYING` 상태를 거치며,
실패하면 ESA에 지정된 recovery를 제한된 횟수만 시도합니다.

```text
MuJoCo RGB-D + 자연어 명령
              |
              v
   Qwen 생성형 baseline 또는 ESA Query Decoder
              |
              v
       Executable Semantic Action
              |
              v
     Schema · Ontology · Logic 검증
              |
              v
       Action Executor 상태기
              |
              v
    ActionType별 MuJoCo Handler
              |
              v
 물리 실행 · Predicate 검증 · Recovery
```

## 현재까지 구현한 내용

- RGB-D, instance segmentation과 camera-to-robot-base 변환 기반 객체 후보 추출
- ESA ontology, typed Pydantic schema, compiler와 논리 validator
- simulator-neutral Action Executor, handler registry와 bounded recovery 상태기
- Qwen2.5-VL-3B 4-bit 생성형 ESA baseline
- 원격 Qwen HTTP 서버, API key 인증과 로컬 재검증 client
- Google Colab GPU 노트북, 임시 HTTPS tunnel과 연결 파일 자동화
- 로컬 MuJoCo 웹 콘솔, 자연어 명령 입력과 ESA/predicate 결과 표시
- MuJoCo 물리 step 기반 20fps H.264 실행 영상 녹화 및 웹 재생
- grasp, stack, tray placement, button press용 실제 IK/로봇 팔 handler
- push, drawer, insertion, wipe 등의 환경·predicate 검증 시나리오
- RGB-D 학습 데이터 생성, VLM feature cache와 ESA Query Decoder 학습 코드
- 스키마, 원격 통신, executor, MuJoCo controller와 영상 API 회귀 테스트

현재 실제 `robot_arm_controller`가 연결된 주요 행동은 `GRASP_AND_LIFT`, `PLACE_ON`,
`PLACE_INSIDE`, `PRESS`입니다. `PUSH`, `OPEN`, `INSERT`, `WIPE`는 실제 팔 controller의
초기 구현이 존재하지만 아직 충분히 안정적이지 않아 온라인 executor에서는 일부
`kinematic_or_force_oracle`을 사용합니다. 웹 결과의 `backend_kind`에서 두 실행 방식을
구분할 수 있습니다.

## 연구 방향

현재 Qwen JSON 생성 경로는 전체 시스템을 실제로 연결하기 위한 online baseline입니다.
장기적으로는 학습된 ESA Query Decoder, 충돌 인식 trajectory planner, force/tactile
feedback 기반 closed-loop controller, 실패 원인별 recovery policy와 실제 로봇 adapter로
확장할 계획입니다. 따라서 이 저장소는 완성된 범용 로봇 제품이라기보다, 의미 추론과
물리 실행 사이의 인터페이스를 연구하고 검증하는 진행형 연구 프로젝트입니다.

## 브라우저에서 MuJoCo 명령 실행

원격 Qwen 서버를 로컬 MuJoCo와 연결한 뒤 흰색 웹 UI에서 장면을 보고 자연어
명령을 실행할 수 있습니다. API 키는 로컬 Python 서버에만 머물며 브라우저에는
노출되지 않습니다.

Colab 노트북을 모두 실행해 `qwen_esa_connection.json`을 다운로드한 뒤 다음 한 명령을
실행하면 endpoint 검증, 로컬 서버 시작과 브라우저 열기가 자동으로 진행됩니다.

```powershell
cd Project
powershell -ExecutionPolicy Bypass -File scripts\start_mujoco_from_colab.ps1
```

브라우저에서 `http://localhost:8080`을 엽니다. 실행 방법과 현재의 프레임 표시 및
handler 제약은 [`webapp/README.md`](webapp/README.md)에 정리되어 있습니다.

## 현재 구현 범위

- Qwen2.5-VL-3B frozen/4-bit feature 추출
- VLM hidden-state 디스크 캐싱
- 객체 mask ROI, 3D 위치·크기, category 기반 object token 생성
- RGB-D 역투영, camera→robot-base 좌표 변환, geometry 신뢰도 및 point cloud 생성
- 관절 상태 기반 robot token 생성
- 11개 learnable query와 typed prediction head
- 객체 pointer, 분류, 회귀, multi-label loss
- 필드별 partial supervision mask
- ESA Pydantic 스키마, tensor compiler, 논리 validator
- toy dataset 및 MuJoCo 기반 RGB-D/instance-segmentation 데이터 생성
- 경량 MuJoCo manipulator 장면과 offscreen 렌더링
- ESA 검증·dispatch·predicate 감시·bounded recovery 상태기
- 원격 Qwen + 로컬 MuJoCo 온라인 실행
- 브라우저 작업 콘솔과 H.264 실행 영상 저장·재생
- 단위 테스트와 end-to-end smoke test

ESA-to-MuJoCo 공통 실행 경로와 grasp/place/press 계열의 실제 IK controller가 포함됩니다.
나머지 일부 작업은 아직 환경 검증용 oracle이며, 학습 기반 trajectory와 force/tactile
closed-loop policy는 후속 구현 범위입니다.

## 아키텍처

```text
RGB + instruction
        |
        v
Qwen2.5-VL-3B (frozen, NF4 4-bit)
        |
        +-- multimodal hidden states -------------------+
        |                                               |
object masks + pose + size + category                   |
        |                                               |
        v                                               |
ObjectTokenEncoder                                      |
                                                        v
robot joint state -> RobotStateEncoder -> ESA Query Decoder
                                              |
                                              +-- target/effect object pointer
                                              +-- action/part/contact/force classes
                                              +-- approach direction/distance/orientation
                                              +-- success/failure predicates
                                              +-- recovery strategy
                                              |
                                              v
                                    compile_esa + validate_esa
                                              |
                                              v
                                   ExecutableSemanticAction
                                              |
                                              v
                                  ActionExecutor state machine
                                              |
                                              v
                              ActionType별 MuJoCo handler registry
```

Backbone feature는 학습 전에 한 번만 계산합니다. 반복 학습에서는 Qwen을 GPU에 올리지
않고 Object/Robot Encoder와 ESA Decoder만 학습하므로 8GB VRAM 환경에서도 실험할 수
있도록 설계했습니다.

## 디렉터리 구조

```text
Project/
├── configs/                 모델, 데이터셋, 학습 설정
├── data/                    episode loader, feature cache, batch collate
├── esa/                     ontology, Pydantic schema, compiler, validator
├── executor/                공통 실행 상태기, MuJoCo handler adapter
├── models/                  Qwen wrapper, object/robot encoder, decoder, loss
├── scripts/                 캐싱, 학습, toy data, smoke test, 데이터 확인 도구
├── perception/              RGB-D 역투영, 좌표 변환, object observation
├── sim/                     MuJoCo 장면, RGB-D 데이터 생성, legacy Isaac 도구
├── notebooks/               실제 Qwen 원격 실행용 Google Colab 노트북
├── vlm/                     원격 Qwen client와 배포 문서
├── webapp/                  로컬 웹 API, 작업 UI와 MP4 재생기
├── tests/                   pytest 단위·회귀 테스트
└── requirements.txt
```

주요 파일:

- `models/qwen_backbone.py`: frozen Qwen2.5-VL feature extractor
- `models/object_encoder.py`: masked ROI pooling 기반 object token
- `perception/rgbd_geometry.py`: calibrated RGB-D의 metric object geometry 추정
- `perception/object_observation.py`: instance mask를 decoder용 object record로 변환
- `models/esa_decoder.py`: learnable query Transformer decoder와 typed heads
- `models/training_step.py`: padding, encoder, decoder, label, loss 통합 경로
- `esa/schema.py`: 최종 `ExecutableSemanticAction` 계약
- `executor/state_machine.py`: validation, dispatch, predicate와 recovery 공통 상태기
- `executor/mujoco_handlers.py`: 실제 팔 controller 및 작업별 oracle adapter registry
- `scripts/serve_qwen_esa.py`: GPU에서 Qwen 가중치를 유지하는 원격 ESA 서버
- `scripts/serve_mujoco_web.py`: 로컬 MuJoCo 웹 작업 서버
- `sim/mujoco_video_recorder.py`: 물리 step 기반 H.264 실행 영상 녹화기
- `data/esa_dataset.py`: episode 디스크 포맷 loader
- `sim/mujoco_esa_datagen.py`: 기본 MuJoCo RGB-D 다중 객체 데이터 생성
- `sim/mujoco_colored_blocks_demo.py`: 경량 manipulator 다중 시점 렌더링

## 환경 구성

권장 환경은 Python 3.11입니다. MuJoCo 데이터 생성은 CPU와 offscreen renderer만으로
실행할 수 있고, Qwen feature caching과 Decoder 학습 머신에서만 CUDA PyTorch가 필요합니다.

```powershell
cd Project
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

시뮬레이션 전용 최소 환경은 `requirements-mujoco.txt`를 사용합니다. Qwen feature caching에는
`transformers`, `bitsandbytes`, `qwen-vl-utils`와 모델 다운로드가 필요합니다. 단위 테스트와
더미 smoke test, MuJoCo scene 생성은 Qwen 모델 다운로드 없이 실행할 수 있습니다.

## 빠른 검증

프로젝트 루트(`Project/`)에서 실행합니다.

```powershell
python -m pytest tests -q
python scripts/smoke_test_decoder.py
python scripts/smoke_test_pipeline.py
python scripts/smoke_test_train_config.py
.\.venv-mujoco\Scripts\python.exe sim\smoke_test_mujoco.py
.\.venv-mujoco\Scripts\python.exe sim\mujoco_grasp_physics_check.py
python scripts/smoke_test_mujoco_training_bridge.py --dataset ./dataset
```

자동화된 테스트 스위트는 다음 내용을 검증합니다.

- ESA 스키마와 논리 일관성 규칙
- Decoder 출력 shape와 backward pass
- padded object가 attention과 pointer 결과에 유입되지 않는지 여부
- partial-label loss
- bf16 Qwen cache와 fp32 decoder 간 dtype 변환
- episode writer/loader round trip
- 원격 Qwen 프로토콜과 API key 인증
- Action Executor 상태 전이와 MuJoCo handler dispatch
- 실제 팔 controller의 predicate 결과
- MP4 녹화와 웹 상태·영상 API

## 데이터셋 포맷

```text
dataset/
└── episodes/
    └── ep_0000/
        ├── rgb.png
        ├── instruction.txt
        ├── robot_state.json
        ├── objects.json
        ├── masks/
        │   └── object_1.png
        └── esa_label.json
```

`objects.json`의 객체 순서는 decoder의 pointer 후보 순서가 됩니다. 학습 시 대상 없음과
모호함을 표현하는 `NONE` token이 자동으로 마지막에 추가됩니다.

`esa_label.json` 예시:

```json
{
  "action_type": "grasp_and_lift",
  "target_object_id": "apple_1",
  "functional_region": {"semantic_part": "lateral_surface"},
  "desired_effect": {"predicate": "held_by", "object": "gripper_1"},
  "contact": {"mode": "bilateral"},
  "approach": {
    "direction_object_frame": [-1.0, 0.0, 0.0],
    "precontact_distance_m": 0.08,
    "orientation_6d": [1, 0, 0, 0, 1, 0]
  },
  "force": {"objective": "minimum_stable_force"},
  "success_predicates": ["object_follows_gripper"],
  "failure_predicates": ["object_dropped"],
  "recovery": {"default": "open_and_regrasp"},
  "available_labels": {
    "target": true,
    "action": true,
    "part": true,
    "effect_predicate": true,
    "effect_object": false,
    "contact": true,
    "force": true,
    "recovery": true,
    "geometry": false,
    "predicates": true
  }
}
```

`available_labels[field]`가 `false`인 필드는 해당 sample의 loss에서 제외됩니다. 이를 통해
geometry나 force label이 없는 공개 데이터셋도 나머지 field 학습에 사용할 수 있습니다.

자세한 포맷은 `data/README.md`를 참고하세요.

## 데이터 생성

### Toy dataset

모델 다운로드나 외부 simulator 없이 데이터 경로를 검증할 수 있습니다.

```powershell
python scripts/make_toy_dataset.py --root ./dataset --num-episodes 40
```

### MuJoCo RGB-D 다중 객체 데이터 (기본)

Manipulator가 테이블 위의 색이 다른 블록을 바라보는 장면에서 RGB, metric depth와 geom instance
segmentation을 렌더링합니다. 객체 좌표는 simulator pose를 복사하지 않고 mask+depth를
역투영하여 `robot_base` 좌표로 계산합니다.

```powershell
.\.venv-mujoco\Scripts\python.exe sim\mujoco_esa_datagen.py `
  --num-episodes 50 --output ./dataset --width 320 --height 240
```

각 episode는 블록 위치와 target 색을 변경하며 `rgb.png`, `depth.npy`, instance mask,
point cloud, camera calibration과 ESA label을 저장합니다. 접근 방향은 gripper closing axis가
블록의 양쪽 면을 감싸는 horizontal side-grasp 휴리스틱이며 `available_labels.geometry=false`입니다.

명령 대상 블록은 저장 전에 TCP side-grasp pose의 bounded Jacobian IK, joint limit과
pregrasp collision 검사를 통과해야 합니다. 실패한 배치는 자동으로 재샘플링하며 계산된
pregrasp/grasp joint pose와 오차를 `objects.json.reachability`에 기록합니다. Gripper pad는
고마찰 6D contact, 양쪽 touch sensor와 force-limited actuator를 사용합니다.

### MuJoCo 장면 미리보기

같은 장면을 네 카메라 시점에서 렌더링합니다.

```powershell
.\.venv-mujoco\Scripts\python.exe sim\mujoco_colored_blocks_demo.py
```

출력은 `outputs/mujoco_colored_blocks/`에 저장됩니다.

### 다중 작업 ESA 시나리오

향후 ESA 모델의 multi-task 학습과 평가를 위해 다음 8개 초기 상태 환경을 생성할 수 있습니다.

| Scenario | Action | 핵심 supervision |
|---|---|---|
| `push_to_zone` | `PUSH` | 목표 영역, sliding contact, workspace failure |
| `place_inside_tray` | `PLACE_INSIDE` | effect-object pointer, inside/release |
| `stack_blocks` | `PLACE_ON` | 정렬, stack stability |
| `press_button` | `PRESS` | button part, activation, force limit |
| `open_drawer` | `OPEN` | handle part, pull contact |
| `peg_insertion` | `INSERT` | hole pointer, alignment, jam |
| `wipe_surface` | `WIPE` | sliding contact, surface coverage |
| `unreachable_clutter` | `GRASP_AND_LIFT` | obstacle, unreachable, semantic replan |

```powershell
.\.venv-mujoco\Scripts\python.exe sim\mujoco_task_scenarios.py `
  --output ./dataset_scenarios `
  --episodes-per-scenario 20
```

각 episode는 RGB, depth, object별 instance mask/point cloud, instruction, typed ESA label과
scenario ID를 포함합니다. 이 환경은 모델 학습·평가용 초기 상태 fixture이며, 각 action의
완성된 trajectory controller는 Motion Executor에서 별도로 구현합니다.

전체 scenario 검증:

```powershell
.\.venv-mujoco\Scripts\python.exe sim\smoke_test_mujoco_scenarios.py
```

환경이 목표 상태까지 실제로 전이되고 predicate가 활성화되는지 확인하는 oracle 검증:

```powershell
.\.venv-mujoco\Scripts\python.exe sim\mujoco_scenario_execution_check.py
```

결과 이미지, `execution_results.json`과 `execution_report.md`는
`outputs/mujoco_scenario_execution/`에 저장됩니다. 이 검증의 object transport는 환경
진행 가능성을 분리 확인하는 collision-free kinematic oracle이며, 최종 robot-arm trajectory
controller의 성공을 의미하지는 않습니다.

### ESA를 MuJoCo handler로 실행

`compile_esa()`가 반환한 typed 객체는 직렬화 없이 그대로 공통 실행기에 전달합니다.

```python
from esa.compiler import compile_esa
from executor.mujoco_handlers import build_mujoco_action_executor

esa = compile_esa(outputs, object_ids, part_vocabulary)
executor = build_mujoco_action_executor(model, data, max_recovery_attempts=1)
result = executor.execute(esa)
```

ESA의 object ID와 MJCF body 이름이 다르면 `object_body_aliases`를 넘깁니다. 기본 scene의
`square_hole → square_hole_fixture` 같은 차이는 기본 alias에 포함되어 있습니다.

공통 상태기는 `VALIDATING → RESOLVING → PLANNING → EXECUTING → VERIFYING` 순서로 진행하고,
실패하면 ESA의 기본 recovery를 제한된 횟수만 시도합니다. 결과의 `backend_kind`는 실제 팔을
구동한 `robot_arm_controller`와 환경 검증용 `kinematic_or_force_oracle`을 구분합니다.

### 비전 + 텍스트 온라인 실행

MuJoCo RGB-D/instance segmentation에서 object 후보를 만들고, Qwen2.5-VL에 RGB와 사용자
명령을 함께 전달해 완전한 ESA를 생성한 뒤 ActionExecutor로 연결할 수 있습니다.

```powershell
python scripts/run_mujoco_vlm_executor.py `
  --scenario press_button `
  --instruction "패널의 초록색 버튼을 눌러라" `
  --execute
```

`--execute`를 빼면 ESA 생성·검증까지만 수행합니다. 입력 이미지, VLM 원문, `esa.json`,
실행 결과와 최종 이미지는 기본적으로 `outputs/mujoco_vlm_executor/`에 저장됩니다. 이 경로는
Qwen의 JSON generation을 사용하는 online baseline이며, 학습된 ESA Query Decoder checkpoint
경로와는 별개입니다. Qwen 실행 환경에는 PyTorch, Transformers, Accelerate와 4-bit 사용 시
bitsandbytes가 필요합니다.

GPU가 약한 로컬 PC에서는 Qwen만 원격 GPU에서 실행할 수 있습니다.

```powershell
$env:QWEN_ESA_API_KEY = "원격 서버와 같은 긴 임의 문자열"
.\.venv-mujoco\Scripts\python.exe scripts\run_mujoco_vlm_executor.py `
  --vlm-endpoint https://YOUR-QWEN-TUNNEL `
  --scenario press_button `
  --instruction "패널의 초록색 버튼을 눌러라" `
  --execute
```

원격 서버는 `scripts/serve_qwen_esa.py`이며 자세한 설치·보안·프로토콜 설명은
`vlm/README.md`를 참고합니다.

### 생성 데이터 확인

PNG 파일로 dataset mask와 bounding box를 확인하려면 다음 명령을 사용할 수 있습니다.

```powershell
python scripts/visualize_dataset.py --root ./dataset --out ./dataset_preview.png --num 4
```

## Feature cache 생성

`configs/dataset.yaml`의 `dataset_root`와 `cache_dir`을 확인한 뒤 실행합니다.

```powershell
python scripts/cache_vlm_features.py `
  --config configs/dataset.yaml `
  --model-config configs/model.yaml
```

Qwen, 이미지, 명령, `min_pixels`/`max_pixels` 설정을 변경하면 cache를 다시 만들어야 합니다.
기존 cache를 덮어쓰려면 `--overwrite`를 사용합니다.

## ESA Decoder 학습

Feature cache 생성 후 실행합니다.

```powershell
python scripts/train_esa.py `
  --dataset-config configs/dataset.yaml `
  --model-config configs/model.yaml `
  --train-config configs/train.yaml
```

기본 설정:

- VLM hidden dimension: 2048
- Decoder hidden dimension: 512
- Transformer decoder: 4 layers, 8 heads
- Batch size: 4
- Gradient accumulation: 8
- Effective batch size: 32
- Epochs: 30
- Optimizer: AdamW, learning rate `1e-4`

Checkpoint는 기본적으로 `checkpoints/esa_decoder_epochXXX.pt`에 저장되며 Object Encoder,
Robot Encoder, ESA Decoder state와 decoder config를 포함합니다.

## MuJoCo 시뮬레이션

Manipulator와 RGB 장면을 빠르게 확인할 수 있는 독립적인 MuJoCo 예제가 있습니다.
테이블 위에 색이 다른 블록 네 개와 넓은 parallel gripper를 가진 6축 manipulator를 배치하고 네 카메라 시점을
offscreen으로 렌더링한다.

```powershell
python -m venv .venv-mujoco
.\.venv-mujoco\Scripts\pip.exe install -r requirements-mujoco.txt
.\.venv-mujoco\Scripts\python.exe sim\mujoco_colored_blocks_demo.py
```

결과는 `outputs/mujoco_colored_blocks/`에 저장된다. 장면 정의는
`sim/mujoco_assets/colored_blocks_scene.xml`에 있어 블록의 위치·색상과 로봇 자세를 직접
변경할 수 있다.

### Legacy Isaac 도구

기존 `sim/isaac_*.py`, `sim/esa_camera_cfg.py`, `sim/datagen_multi_object.py`와 MCP launcher는
과거 실험 재현을 위한 optional legacy 코드입니다. 기본 설치·데이터 생성·테스트에서는
호출하지 않으며 신규 simulator 기능은 MuJoCo 경로에 구현합니다.

Claude Code와 Codex가 같은 extension server에 연결할 수 있지만, 장면을 변경하는 명령은
동시에 보내지 않는 것이 안전합니다.

## 설정 파일

- `configs/model.yaml`: backbone 해상도, 4-bit 여부, encoder/decoder dimension
- `configs/dataset.yaml`: dataset/cache 경로, robot state field, category vocabulary
- `configs/train.yaml`: batch, gradient accumulation, optimizer, epoch, checkpoint

모든 상대 경로는 `Project/`에서 실행하는 것을 기준으로 합니다.

## 현재 한계와 다음 단계

- 생성형 Qwen baseline과 별개로, 배포 가능한 ESA Query Decoder checkpoint 학습이 필요함
- approach geometry는 휴리스틱이며 학습 mask에서 제외됨
- force/contact는 material prior와 규칙 기반 label 중심
- 단순 블록 이외의 복잡한 mesh·material distractor 데이터가 아직 제한적
- Qwen backbone은 완전 고정되어 있으며 LoRA 경로는 아직 없음
- push/open/insert/wipe의 실제 팔 controller는 충돌 회피와 접촉 안정성 개선이 필요함
- Colab Quick Tunnel은 세션이 종료되면 endpoint가 함께 종료되는 개발용 구성임

다음 단계는 obstacle-aware trajectory planning, contact/force signal, 실패·복구 episode,
학습된 ESA checkpoint와 실제 로봇 adapter 순으로 확장하는 것입니다.
