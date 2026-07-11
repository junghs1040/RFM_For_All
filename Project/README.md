# RFM ESA: Shared VLM Backbone + Typed Action Decoder

이 프로젝트는 RGB 이미지, 자연어 명령, 로봇 상태를 입력받아 로봇이 실행할 수 있는
`ExecutableSemanticAction`(ESA)을 예측하는 연구용 파이프라인입니다.

Frozen `Qwen2.5-VL-3B`에서 멀티모달 feature를 추출하고, 작은 ESA Query Decoder가
대상 객체, 행동 종류, 접촉 방식, 접근 기하, 힘 전략, 성공·실패 조건과 복구 전략을
typed output으로 예측합니다. 최종 출력은 Pydantic 스키마와 논리 규칙으로 검증한 뒤
JSON/YAML 형태로 Motion Executor에 전달할 수 있습니다.

## 현재 구현 범위

- Qwen2.5-VL-3B frozen/4-bit feature 추출
- VLM hidden-state 디스크 캐싱
- 객체 mask ROI, 3D 위치·크기, category 기반 object token 생성
- 관절 상태 기반 robot token 생성
- 11개 learnable query와 typed prediction head
- 객체 pointer, 분류, 회귀, multi-label loss
- 필드별 partial supervision mask
- ESA Pydantic 스키마, tensor compiler, 논리 validator
- toy dataset 및 Isaac Lab 기반 RGB-D/segmentation 데이터 생성
- Isaac Sim MCP 확장 headless 실행기
- 단위 테스트와 end-to-end smoke test

아직 Motion Executor, 실제 grasp trajectory, force/tactile supervision, distractor가 포함된
다중 객체 장면은 구현 범위에 포함되지 않습니다.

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
├── models/                  Qwen wrapper, object/robot encoder, decoder, loss
├── scripts/                 캐싱, 학습, toy data, smoke test, 데이터 확인 도구
├── sim/                     Isaac Lab 데이터 생성 및 MCP 실행기
├── tests/                   pytest 단위·회귀 테스트
└── requirements.txt
```

주요 파일:

- `models/qwen_backbone.py`: frozen Qwen2.5-VL feature extractor
- `models/object_encoder.py`: masked ROI pooling 기반 object token
- `models/esa_decoder.py`: learnable query Transformer decoder와 typed heads
- `models/training_step.py`: padding, encoder, decoder, label, loss 통합 경로
- `esa/schema.py`: 최종 `ExecutableSemanticAction` 계약
- `data/esa_dataset.py`: episode 디스크 포맷 loader
- `sim/isaac_esa_datagen.py`: 단일 물체 Isaac Lab 데이터 생성
- `sim/datagen_multi_object.py`: 한 세션에서 여러 도형 종류를 순차 생성

## 환경 구성

권장 환경은 Python 3.11, CUDA 지원 PyTorch, Isaac Sim 5.0과 Isaac Lab이 설치된
`env_isaaclab` Conda 환경입니다.

```powershell
cd Project
conda activate env_isaaclab
pip install -r requirements.txt
```

Isaac Sim/Isaac Lab은 `requirements.txt`에 포함되지 않으며 별도로 설치해야 합니다.
Qwen feature caching에는 `transformers`, `bitsandbytes`, `qwen-vl-utils`와 모델 다운로드가
필요합니다. 단위 테스트와 더미 smoke test는 Qwen 모델 다운로드 없이 실행할 수 있습니다.

## 빠른 검증

프로젝트 루트(`Project/`)에서 실행합니다.

```powershell
python -m pytest tests -q
python scripts/smoke_test_decoder.py
python scripts/smoke_test_pipeline.py
python scripts/smoke_test_train_config.py
```

현재 테스트 스위트는 20개 항목을 수집하며 다음을 검증합니다.

- ESA 스키마와 논리 일관성 규칙
- Decoder 출력 shape와 backward pass
- padded object가 attention과 pointer 결과에 유입되지 않는지 여부
- partial-label loss
- bf16 Qwen cache와 fp32 decoder 간 dtype 변환
- episode writer/loader round trip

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

모델 다운로드와 Isaac Sim 없이 데이터 경로를 검증할 수 있습니다.

```powershell
python scripts/make_toy_dataset.py --root ./dataset --num-episodes 40
```

### Isaac Lab 단일 물체 데이터

RGB, depth, instance segmentation, simulator ground-truth pose를 사용해 정적
perception/grounding episode를 생성합니다.

```powershell
python sim/isaac_esa_datagen.py `
  --num-episodes 50 `
  --output ./dataset `
  --headless
```

현재 이 경로에는 실제 grasp 정책이 없습니다. 접근 방향은 top-down 휴리스틱이며
`available_labels.geometry=false`로 저장됩니다.

### 여러 도형 종류 데이터

Isaac Sim을 한 번만 시작하고 도형 종류별로 환경을 재생성합니다.

```powershell
python sim/datagen_multi_object.py `
  --headless `
  --episodes 3 `
  --objects sphere cone cylinder capsule `
  --output ./dataset_multi
```

출력은 `dataset_multi/<object_type>/episodes/`로 분리됩니다. 이 스크립트의
“multi-object”는 여러 종류를 한 세션에서 순차 생성한다는 뜻이며, 한 장면에 여러 객체와
distractor를 동시에 배치하는 구현은 아닙니다.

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

## Isaac Sim MCP 실행

MCP는 학습 파이프라인과 독립적인 개발·제어 도구입니다. `../isaac-sim-mcp` 확장을
Isaac Sim 5.0에 로드하고 `localhost:8766` socket server를 시작합니다.

```powershell
python sim/launch_isaac_mcp.py --headless
```

다른 위치에 MCP 저장소가 있다면 다음과 같이 지정합니다.

```powershell
python sim/launch_isaac_mcp.py `
  --headless `
  --ext-folder C:/path/to/isaac-sim-mcp
```

로그에 아래 문구가 나타나면 준비된 상태입니다.

```text
Isaac Sim MCP server started on localhost:8766
```

Claude Code와 Codex가 같은 extension server에 연결할 수 있지만, 장면을 변경하는 명령은
동시에 보내지 않는 것이 안전합니다.

## 설정 파일

- `configs/model.yaml`: backbone 해상도, 4-bit 여부, encoder/decoder dimension
- `configs/dataset.yaml`: dataset/cache 경로, robot state field, category vocabulary
- `configs/train.yaml`: batch, gradient accumulation, optimizer, epoch, checkpoint

모든 상대 경로는 `Project/`에서 실행하는 것을 기준으로 합니다.

## 현재 한계와 다음 단계

- 정적 scene 기반 데이터로 실제 grasp 성공·실패 trajectory가 없음
- approach geometry는 휴리스틱이며 학습 mask에서 제외됨
- force/contact는 material prior와 규칙 기반 label 중심
- 여러 객체가 동시에 등장하는 target grounding/distractor 데이터가 없음
- Qwen backbone은 완전 고정되어 있으며 LoRA 경로는 아직 없음
- ESA를 로봇 제어 명령으로 변환하는 Motion Executor가 아직 연결되지 않음

권장 다음 단계는 distractor가 있는 multi-object scene, 실제 pick policy trajectory,
contact/force signal, 실패·복구 episode, Motion Executor 순으로 확장하는 것입니다.
