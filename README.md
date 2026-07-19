# RFM: Executable Semantic Action 기반 Robot Foundation Model

이 저장소는 이미지와 자연어 명령을 로봇이 검증하고 실행할 수 있는
`ExecutableSemanticAction`(ESA)으로 변환한 뒤, MuJoCo에서 실제 행동과 결과를
검증하는 Robot Foundation Model 연구 프로젝트입니다.

> VLM은 **무엇을 해야 하는지** 해석하고, Action Executor는 **어떻게 실행할지**
> 결정하며, predicate는 **실제로 성공했는지** 판단합니다.

사용자는 웹사이트에서 MuJoCo 장면을 보며 “앞의 파란 블록을 집어 주세요”와 같은
명령을 입력할 수 있습니다. 원격 Qwen은 장면과 명령을 ESA로 변환하고, 로컬
Action Executor는 이를 검증한 뒤 로봇 팔 controller를 실행합니다. 실행 과정은
H.264 MP4로 녹화되어 웹사이트에서 재생할 수 있습니다.

## 프로젝트가 해결하려는 문제

자연어 명령에는 로봇 제어에 필요한 정보가 모두 들어 있지 않습니다. 로봇은 대상 객체,
접근 방향, 접촉 방식, 힘, 성공 조건과 실패 시 복구 방법을 추가로 결정해야 합니다.
하지만 VLM의 자연어 출력을 모터 명령으로 직접 사용하면 다음 문제가 발생할 수 있습니다.

- 존재하지 않는 객체나 행동을 생성할 수 있습니다.
- 행동의 성공과 실패를 물리적으로 판단하기 어렵습니다.
- 특정 로봇의 제어 명령에 의미 추론이 강하게 결합됩니다.
- 실패 원인과 복구 전략이 명시되지 않습니다.

이 프로젝트에서는 시각·언어 추론과 물리 실행 사이에 typed ESA를 두어 이 문제를
해결합니다. ESA는 ontology, Pydantic schema와 논리 validator를 통과해야 실제
controller로 전달됩니다.

## Executable Semantic Action

ESA에는 다음 정보가 포함됩니다.

- 대상 객체와 모델 신뢰도
- 행동 종류와 기능적 접촉 부위
- 접촉 방식과 유지 조건
- 접근 방향, 거리와 자세
- 힘과 compliance 전략
- 원하는 상태 변화
- 성공·실패 predicate
- 실패 시 recovery 전략

예를 들어 블록을 집는 명령은 다음과 같은 실행 계약으로 표현됩니다.

```json
{
  "target": "blue_block",
  "action_type": "grasp_and_lift",
  "contact": "pinch",
  "approach_direction": [-1, 0, 0],
  "force": "minimum_stable_force",
  "success_predicates": [
    "bilateral_contact",
    "object_follows_gripper",
    "lift_height_above_threshold"
  ],
  "failure_predicates": [
    "object_dropped",
    "wrong_contact",
    "collision"
  ],
  "recovery": "retry_same_pose"
}
```

## 전체 구조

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
              |
              v
         실행 결과와 MP4 영상
```

현재 시스템은 두 가지 ESA 생성 방법을 지원합니다.

1. **Qwen 생성형 baseline**은 Qwen2.5-VL이 이미지와 명령을 보고 완전한 ESA JSON을
   생성합니다. 현재 온라인 웹 데모에서 사용하는 경로입니다.
2. **학습형 ESA Query Decoder**는 frozen VLM feature, object token과 robot-state token을
   이용해 ESA의 typed field를 예측합니다. 데이터 생성·캐싱·학습 코드는 구현되어 있으며
   실제 배포용 checkpoint 학습은 후속 실험 단계입니다.

## 원격 Qwen과 로컬 MuJoCo

고성능 GPU가 없는 PC에서도 사용할 수 있도록 시스템을 분리했습니다.

### 원격 Google Colab GPU

- Qwen2.5-VL-3B-Instruct 실제 가중치 로딩
- 4-bit 양자화 추론
- 이미지와 자연어 명령 처리
- 인증된 ESA 생성 API 제공
- HTTPS Quick Tunnel과 연결 파일 생성

### 로컬 PC

- MuJoCo RGB-D 및 instance segmentation 렌더링
- 객체 후보와 3D geometry 추출
- 원격 Qwen 호출 및 반환 ESA 재검증
- Action Executor와 작업별 controller 실행
- predicate 기반 성공·실패 판단
- 실행 영상 녹화 및 웹 인터페이스 제공

## 현재 구현 범위

- ESA ontology, Pydantic schema, compiler와 논리 validator
- simulator-neutral Action Executor와 bounded recovery 상태기
- RGB-D·segmentation 기반 객체 관측과 좌표 변환
- Qwen2.5-VL-3B 생성형 ESA baseline
- 원격 Qwen HTTP 서버와 API key 인증 client
- Google Colab GPU 실행 및 로컬 자동 연결
- 자연어 작업 명령을 받는 로컬 웹 콘솔
- 20fps H.264 MuJoCo 실행 영상 녹화와 웹 재생
- 다중 작업 MuJoCo 장면과 성공·실패 predicate
- 학습 데이터 생성, VLM feature cache와 ESA Query Decoder 학습 코드
- 단위·통합·원격 통신·웹·영상 회귀 테스트

실제 IK 기반 `robot_arm_controller`가 연결된 주요 행동은 다음과 같습니다.

- `GRASP_AND_LIFT`
- `PLACE_ON`
- `PLACE_INSIDE`
- `PRESS`

`PUSH`, `OPEN`, `INSERT`, `WIPE`는 실제 팔 controller의 초기 구현이 있지만 아직 충분히
안정적이지 않아 온라인 executor 일부에서 `kinematic_or_force_oracle`을 사용합니다.
웹 결과의 `backend_kind`에서 실제 팔과 oracle 실행을 구분할 수 있습니다.

## 빠른 실행

### 1. 로컬 MuJoCo 환경

```powershell
cd Project
python -m venv .venv-mujoco
.\.venv-mujoco\Scripts\pip.exe install -r requirements-mujoco.txt
```

### 2. 원격 Qwen

[Colab 노트북](Project/notebooks/qwen_remote_colab.ipynb)을 Google Colab에 업로드한 뒤
T4 GPU 런타임에서 `런타임 → 모두 실행`을 선택합니다. 실제 모델과 tunnel 준비가 끝나면
`qwen_esa_connection.json`이 자동으로 다운로드됩니다.

### 3. 웹 콘솔 자동 실행

```powershell
cd Project
powershell -ExecutionPolicy Bypass -File scripts\start_mujoco_from_colab.ps1
```

실행기가 Downloads 폴더에서 연결 파일을 찾고 Qwen health를 검증한 뒤, 로컬 MuJoCo
서버와 `http://localhost:8080` 브라우저를 자동으로 실행합니다.

## 저장소 구조

```text
RFM_For_All/
├── Document/RFM_For_All/   연구 배경과 설계 문서
└── Project/
    ├── configs/            모델·데이터·학습 설정
    ├── data/               데이터셋과 feature cache
    ├── esa/                ontology, schema, compiler, validator
    ├── executor/           공통 상태기와 MuJoCo handler
    ├── models/             Qwen wrapper와 ESA Query Decoder
    ├── perception/         RGB-D geometry와 object observation
    ├── sim/                MuJoCo 장면, controller와 task predicate
    ├── notebooks/          원격 Qwen Colab 노트북
    ├── vlm/                원격 Qwen client와 문서
    ├── webapp/             로컬 웹 API와 작업 UI
    └── tests/              단위·통합·회귀 테스트
```

## 문서

- [프로젝트 구현 및 실행 가이드](Project/README.md)
- [MuJoCo 환경과 작업별 검증 결과](Project/sim/ENVIRONMENTS.md)
- [원격 Qwen 구성](Project/vlm/README.md)
- [웹 작업 콘솔](Project/webapp/README.md)
- [Robot Foundation Model 설계 배경](Document/RFM_For_All/01.%20의미%20기반%20행동%20표현을%20갖는%20Robot%20Foundation%20Model.md)
- [Motion Executor 설계](Document/RFM_For_All/04.%20Motion%20Executor.md)

## 현재 한계와 연구 방향

이 저장소는 완성된 범용 로봇 제품이 아니라, 의미 추론과 물리 실행 사이의 인터페이스를
연구하고 검증하는 진행형 프로젝트입니다.

- 생성형 baseline과 별개로 학습된 ESA Query Decoder checkpoint가 필요합니다.
- approach geometry와 force/contact label 일부는 아직 규칙 기반입니다.
- push/open/insert/wipe에는 충돌 회피와 접촉 안정성 개선이 필요합니다.
- Colab Quick Tunnel은 세션과 함께 종료되는 개발용 endpoint입니다.
- 복잡한 물체·재질·환경과 실제 로봇 데이터가 더 필요합니다.

향후에는 obstacle-aware trajectory planning, force/tactile feedback을 사용하는
closed-loop controller, 실패 원인별 recovery policy, 학습 기반 action policy와 실제
로봇 adapter로 확장할 계획입니다.

궁극적으로는 자연어를 이해하는 것에 그치지 않고, 수행할 행동을 구조적으로 설명하고,
실행 전에 검증하며, 결과를 관찰하고, 실패에서 복구할 수 있는 로봇 시스템을 만드는 것이
이 프로젝트의 목표입니다.
