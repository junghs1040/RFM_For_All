# ESA 데이터셋 디스크 포맷

`data/esa_dataset.py`(`EsaEpisodeDataset`)가 읽는 포맷. `sim/esa_label_utils.py`의
`write_episode()`와 `scripts/make_toy_dataset.py`가 이 포맷으로 저장한다.

```
dataset_root/
└── episodes/
    ├── ep_0000/
    │   ├── rgb.png              # RGB 관측 (외부 카메라)
    │   ├── instruction.txt      # 자연어 명령 한 줄
    │   ├── robot_state.json     # {"joint_1": .., ..., "gripper_width": ..}
    │   ├── objects.json         # 장면 객체 목록 (아래 스키마)
    │   ├── masks/
    │   │   ├── apple_1.png       # 0/255 binary mask, rgb.png와 동일 해상도
    │   │   └── ...
    │   └── esa_label.json        # 정답 ESA (아래 스키마)
    └── ep_0001/ ...
```

## objects.json

```json
[
  {
    "object_id": "apple_1",
    "category_id": 1,
    "mask_path": "masks/apple_1.png",
    "center_3d": [0.42, -0.18, 0.76],
    "size_xyz": [0.07, 0.07, 0.07]
  }
]
```

`object_id`는 ESA target pointer의 선택지가 된다. 학습 시 `"NONE"` token이 자동으로
목록 끝에 추가되므로(대상 없음/모호함 표현), objects.json에는 실제 객체만 넣는다.

## esa_label.json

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
  "success_predicates": ["object_follows_gripper", "bilateral_contact"],
  "failure_predicates": ["persistent_slip"],
  "recovery": {"default": "increase_force"},
  "available_labels": {
    "target": true, "action": true, "part": true,
    "effect_predicate": true, "effect_object": false,
    "contact": true, "force": true, "recovery": true,
    "geometry": true, "predicates": true
  }
}
```

- 문자열 enum 이름은 `esa/ontology.py`의 클래스 name(소문자)과 일치해야 한다.
- `available_labels`: 해당 필드의 정답이 없으면 `false`로 두면 loss에서 제외된다
  (공개 데이터셋 등 partial supervision, `03.2.md` 19절). 키를 생략하면 기본 `true`.
- Label 품질 tier(gold/silver/bronze, `03.2.md` 20절)를 쓰려면 나중에
  `label_quality_weight` 필드를 추가하고 `models/losses.py`에서 sample weight로 반영하면 된다.
