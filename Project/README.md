# Shared VLM Backbone + ESA Decoder (Qwen2.5-VL-3B)

`Document/RFM_For_All/03.2`의 **"Shared VLM Backbone + ESA 전용 decoder"** 구조를 구현한 코드다.

frozen **Qwen2.5-VL-3B**이 장면·명령을 이해해 multimodal hidden state를 만들고, 그 위에
작은 **ESA Query Decoder**가 **Executable Semantic Action(ESA)** — 대상 객체, 기능적 부위,
목표 상태 전이, 접촉/힘 전략, 성공·실패·복구 조건 — 을 typed output으로 생성한다.

```
RGB + 명령 + robot state
        │
        ▼
  Qwen2.5-VL-3B (frozen, 4bit)        ← models/qwen_backbone.py
        │  multimodal hidden states
        ├───────────────┬───────────────┐
        ▼               ▼               ▼
  vision patch grid   object tokens   robot token
        │        (models/object_encoder.py, robot_state_encoder.py)
        └───────────────┴───────────────┘
                        ▼
             ESA Query Decoder            ← models/esa_decoder.py
       (learnable query + cross-attention + typed heads)
                        ▼
             Typed ESA Compiler           ← esa/compiler.py + esa/validator.py
                        ▼
          ExecutableSemanticAction (YAML/JSON)  → Motion Executor(별도)
```

## 왜 이 구조인가 (RTX 3070 8GB 목표)

- **Backbone은 완전히 얼린다.** ESA decoder만 학습하므로 로봇 데이터가 적어도 되고,
  VRAM 부담이 작다 (`03.2.md` 6절 1단계).
- **Feature caching.** 이미지+명령은 학습 중 바뀌지 않으므로 Qwen forward를 1회만 하고
  hidden state를 디스크에 캐싱한다. 학습 루프(`train_esa.py`)는 Qwen을 아예 로드하지 않아
  8GB에서도 decoder를 빠르게 반복 학습할 수 있다 (`03.2.md` 9.1절).
- **4bit(nf4) 양자화.** 캐싱/추론 시 Qwen2.5-VL-3B 가중치를 ~2GB로 줄인다.

## 디렉토리 구조

```
Project/
├── esa/                     # ESA 표현 계층 (시뮬레이터/토치 독립)
│   ├── ontology.py          #   discrete class enum + part vocabulary + consistency rule
│   ├── schema.py            #   ExecutableSemanticAction (pydantic)
│   ├── validator.py         #   논리 일관성 검사
│   └── compiler.py          #   decoder tensor 출력 -> ESA 객체 조립
├── models/
│   ├── qwen_backbone.py     # Qwen2.5-VL-3B frozen wrapper (4bit, hidden state 추출)
│   ├── object_encoder.py    # object token (masked ROI pooling + pose/size/category)
│   ├── robot_state_encoder.py
│   ├── esa_decoder.py       # learnable query + Transformer decoder + typed heads
│   ├── losses.py            # multi-task loss (partial-label masking 지원)
│   └── training_step.py     # batch 학습 step 공통 로직
├── data/
│   ├── esa_dataset.py       # EsaEpisodeDataset / CachedEsaDataset
│   ├── feature_cache.py     # frozen VLM hidden state 캐싱
│   ├── collate.py           # 가변 길이 padding + label 조립
│   └── README.md            # 디스크 포맷 스펙
├── sim/
│   ├── isaac_esa_datagen.py # Isaac Lab 데이터 생성 루프 (스캐폴드)
│   └── esa_label_utils.py   # 자동 label 추출 순수 함수 (테스트 가능)
├── scripts/
│   ├── make_toy_dataset.py         # 파이프라인 검증용 toy 데이터
│   ├── smoke_test_decoder.py       # decoder 단독 forward/backward/compile
│   ├── smoke_test_pipeline.py      # dataset->collate->decoder->loss 수렴 확인
│   ├── smoke_test_train_config.py  # configs/*.yaml 배선 검증
│   ├── cache_vlm_features.py       # [1] Qwen feature 캐싱
│   └── train_esa.py                # [2] ESA decoder 학습
├── configs/                 # model.yaml / dataset.yaml / train.yaml
└── tests/                   # pytest (17 tests)
```

## 빠른 시작

기존 `env_isaaclab` conda 환경 재사용 (torch cu128 + transformers 4.55 + Isaac Sim 이미 설치됨):

```bash
conda activate env_isaaclab
pip install pydantic bitsandbytes qwen-vl-utils   # 부족한 것만
```

### 1. 시뮬레이터 없이 파이프라인 검증 (Qwen 다운로드 불필요)

```bash
python scripts/smoke_test_decoder.py        # decoder 단독
python scripts/smoke_test_pipeline.py        # 전체 파이프라인 + loss 수렴
python scripts/smoke_test_train_config.py    # configs 배선
python -m pytest tests/ -q                    # 단위 테스트 17개
```

### 2. 실제 학습 (Qwen2.5-VL-3B)

```bash
# (a) 데이터 준비: 아래 3의 Isaac Lab 또는 make_toy_dataset.py로 dataset/ 생성
python scripts/make_toy_dataset.py --root ./dataset --num-episodes 40

# (b) frozen Qwen으로 feature 캐싱 (처음 1회, GPU 필요 — 4bit로 ~2GB)
python scripts/cache_vlm_features.py --config configs/dataset.yaml --model-config configs/model.yaml

# (c) ESA decoder 학습 (Qwen 로드 안 함, 8GB에서 가벼움)
python scripts/train_esa.py
```

### 3. Isaac Lab으로 학습 데이터 생성 (동작 검증됨)

`env_isaaclab` 환경에서 실제로 실행되는 것을 확인했다 (RTX 3070, 헤드리스).
먼저 렌더링/카메라 파이프라인만 스모크 테스트한 뒤 데이터를 생성한다:

```bash
# (a) 카메라 파이프라인 스모크 (RGB/depth/instance-seg 1프레임 읽고 미리보기 저장)
#     ⚠️ conda run은 출력을 버퍼링하므로 env python을 직접 -u로 부르는 것을 권장
"$CONDA/envs/env_isaaclab/python.exe" -u sim/smoke_test_isaac_camera.py --headless --out ./_isaac_smoke

# (b) perception/grounding 데이터 생성 (물체 위치 무작위화, pick 정책 불필요)
"$CONDA/envs/env_isaaclab/python.exe" -u sim/isaac_esa_datagen.py --num-episodes 50 --output ./dataset --headless
```

핵심 구조: 기존 `Isaac-Lift-Cube-Franka-v0` scene에 `sim/esa_camera_cfg.py`로
**RGB-D + instance segmentation 카메라**(`add_esa_camera`)와 **semantic 태그**
(`tag_scene_semantics`)를 추가한다.

> **중요(실측으로 확인한 함정)**: 객체에 `spawn.semantic_tags`가 없으면
> `instance_segmentation_fast`의 `idToLabels`가 `{BACKGROUND, UNLABELLED}`뿐이라
> 객체를 구분할 수 없다. `tag_scene_semantics`로 `[("class","cube")]`를 붙여야
> `idToLabels`에 `.../Object`, `.../Robot`이 나타나 object별 mask를 뽑을 수 있다.

`sim/isaac_esa_datagen.py`가 하는 일 (문서 03.2 Stage A: robot trajectory 불필요):
- `camera.data.output["instance_segmentation_fast"]`에서 `.../Object` instance id로 target mask 추출
- `camera.data.output["distance_to_image_plane"]` + intrinsics로 size 근사 (`esa_label_utils.depth_to_point_cloud`)
- `scene["object"].data.root_pos_w`(sim ground truth)를 robot base 기준으로 변환해 center_3d
- 자동 ESA 라벨(target/action/effect/contact/force/success) 조립 후 `write_episode`로 저장

생성된 데이터는 `EsaEpisodeDataset` → `build_batch_labels`까지 라운드트립을 검증했다
(target pointer가 cube를 정확히 가리키고, mask 비어있지 않음 확인).

**아직 heuristic인 부분**: 정적 씬이라 `approach.direction_object_frame`은 top-down 고정값이고
`available_labels.geometry=false`로 학습에서 제외된다. 실제 접근 방향(문서 Stage C)은
pick 정책을 붙여 EE 궤적에서 `approach_direction_from_trajectory`로 유도할 때 활성화한다.
pointer 학습에 물체를 늘리려면 scene에 distractor + domain randomization을 추가한다.

## 데이터셋·시뮬레이터 전략 요약 (`03.2.md` 14~19절)

ESA는 raw action만 있는 기존 데이터셋으로는 부족하고, 5가지 경로를 **혼합**한다:

| 경로 | 얻는 것 | 이 repo에서 |
|---|---|---|
| **A. Teleoperation** | 실제 force/tactile, 실패·복구 | (향후) Isaac Lab teleop |
| **B. 자동 라벨 추출** | approach dir, contact mode, phase, success | `sim/esa_label_utils.py` |
| **C. VLM pseudo-label** | action type, part 이름, effect, paraphrase | (향후) Qwen structured output |
| **D. Simulation** | mask, depth, pose, contact force, feasibility | `sim/isaac_esa_datagen.py` |
| **E. 공개 데이터셋** | target, instruction, approach (partial) | loss masking으로 결합 |

핵심 원칙 (`03.2.md` 32절):
- **실패 데이터를 버리지 않는다** — success/failure predicate·recovery 학습에 필수.
- **정확한 force 값은 라벨하지 않는다** — 전략 class만. 실제 힘은 controller가 결정.
- **문자열이 아니라 pointer로 grounding** — target은 scene object_id를 직접 가리킨다.
- **Simulation은 geometry/structure pretraining, 실제 force는 real data로 보정.**

## 다음 단계 (문서 로드맵 대비)

- [x] ESA schema/decoder/loss + frozen Qwen backbone + feature cache (03.2 Stage B)
- [x] 학습 파이프라인 + toy 검증
- [ ] Isaac Lab 카메라 태스크 완성 → 실제 데이터 생성 (03.2 Stage C: geometry)
- [ ] Qwen pseudo-annotation으로 part/effect label 보강 (경로 C)
- [ ] LoRA 적응 (03.2 Stage E) — 별도 backbone wrapper 필요
- [ ] Motion Executor 연결 (`Document/RFM_For_All/04. Motion Executor.md`)
```

참고: `Document/RFM_For_All/`의 01~04 노트가 설계 근거다. 특히 `03.2`가 이 구현의 명세.
