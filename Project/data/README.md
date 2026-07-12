# ESA 데이터셋 디스크 포맷

`data/esa_dataset.py`(`EsaEpisodeDataset`)가 읽는 포맷. `sim/esa_label_utils.py`의
`write_episode()`와 `scripts/make_toy_dataset.py`가 이 포맷으로 저장한다.

```
dataset_root/
└── episodes/
    ├── ep_0000/
    │   ├── rgb.png              # RGB 관측 (외부 카메라)
    │   ├── depth.npy            # RGB에 정렬된 float32 depth (metres, 선택)
    │   ├── camera.json          # intrinsic + camera→robot_base calibration (선택)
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
    "size_xyz": [0.07, 0.07, 0.07],
    "coordinate_frame": "robot_base",
    "position_uncertainty": 0.004,
    "depth_valid_ratio": 0.96,
    "visibility": 0.9,
    "geometry_confidence": 0.87,
    "point_cloud_path": "point_clouds/apple_1.npy",
    "reachability": {
      "reachable": true,
      "collision_free_pregrasp": true,
      "pregrasp_qpos": [0.0, -0.3, 1.2, 0.0, -0.9, 0.0],
      "grasp_qpos": [0.0, -0.2, 0.9, 0.0, -0.7, 0.0],
      "position_error_m": 0.002,
      "reason": ""
    }
  }
]
```

`object_id`는 ESA target pointer의 선택지가 된다. 학습 시 `"NONE"` token이 자동으로
목록 끝에 추가되므로(대상 없음/모호함 표현), objects.json에는 실제 객체만 넣는다.

`center_3d`와 `size_xyz`는 RGB-D mask를 역투영한 visible point cloud에서 계산한다.
실행계와 연결되는 데이터는 `coordinate_frame="robot_base"`를 사용해야 하며, 좌표계가
불명확한 값을 추정해서 채우면 안 된다. `point_cloud_path`와 품질 필드는 선택 사항이고,
기존 데이터에서 생략하면 완전한 관측(`confidence=1`)으로 하위 호환 로드된다.
MuJoCo 생성 데이터의 `reachability`는 6-DoF TCP pose IK, joint limit과 pregrasp contact
검사를 통과한 결과다. 학습 입력이 아니라 실행기와 데이터 품질 검증용 metadata로 사용한다.

## camera.json

```json
{
  "intrinsics": {"fx": 190.0, "fy": 190.0, "cx": 112.0, "cy": 112.0},
  "depth_unit_m": 1.0,
  "depth_aligned_to_rgb": true,
  "optical_frame": "camera_optical",
  "output_frame": "robot_base",
  "camera_to_output": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
}
```

실물 카메라에서는 hand-eye calibration 결과를 `camera_to_output`에 넣는다. RGB와 depth가
정렬되지 않은 장치는 SDK에서 depth-to-color alignment를 수행한 후 이 포맷으로 변환한다.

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

MuJoCo multi-task dataset은 위 필드에 `scenario_id`와 `expected_reachable` metadata를
추가한다. 학습 label builder는 모르는 metadata를 무시하므로 기존 single-task dataset과
동일하게 사용할 수 있다. Dataset root의 `scenario_manifest.json`은 episode와 scenario의
대응 관계를 기록한다.
