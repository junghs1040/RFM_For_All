"""데이터셋의 esa_label.json 의미 필드를 Qwen 추론 결과로 채운다 (하드코딩 라벨 대체).

2단계 데이터 엔진의 2단계에 해당한다:
    [1] sim/mujoco_esa_datagen.py : 렌더 + 기하/target 라벨 (.venv-mujoco)
    [2] 이 스크립트                : 의미 필드를 VLM이 상황별로 추론해 덮어씀 (env_isaaclab)

의미 필드(action_type/contact/force/desired_effect/success·failure/recovery/part)만
교체하고, instruction·target_object_id·approach(기하) 같은 sim/센서 라벨은 보존한다.
schema+validator를 통과한 결과만 반영하며(--overwrite-invalid로 완화 가능),
기존 라벨을 덮어쓰기 전에 esa_label.json.bak을 남긴다.

실행 (env_isaaclab):
    python scripts/generate_esa_labels.py --dataset dataset --limit 5
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

# 병합 시 sim/센서 라벨로 보존할 키 (VLM이 건드리면 안 되는 계량·정체성 필드).
_PRESERVED_KEYS = {"instruction", "target_object_id", "approach"}


def _update_available_labels(existing: dict) -> dict:
    """available_labels에 의미 필드가 VLM으로 채워졌음을 반영한다."""

    avail = dict(existing.get("available_labels", {}))
    avail.update(
        {
            "action": True,
            "part": True,
            "contact": True,
            "force": True,
            "effect_predicate": True,
            "recovery": True,
            "predicates": True,
        }
    )
    return avail


def _merge(existing: dict, semantic: dict) -> dict:
    """기존 라벨 위에 VLM 의미 필드를 병합. 보존 키는 유지."""

    merged = dict(existing)
    for key, value in semantic.items():
        if key in _PRESERVED_KEYS:
            continue
        merged[key] = value
    merged["available_labels"] = _update_available_labels(existing)
    merged["semantic_source"] = "qwen2.5-vl-3b"
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="VLM으로 ESA 의미 라벨 생성")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--limit", type=int, default=0, help="처리할 최대 에피소드 수 (0=전체)")
    parser.add_argument("--overwrite-invalid", action="store_true",
                        help="검증 실패한 생성 결과도 반영 (기본: 실패 시 기존 라벨 유지)")
    parser.add_argument("--dry-run", action="store_true", help="파일에 쓰지 않고 결과만 출력")
    parser.add_argument("--no-4bit", action="store_true")
    args = parser.parse_args()

    episodes_dir = args.dataset / "episodes"
    if not episodes_dir.exists():
        raise FileNotFoundError(f"{episodes_dir} 가 없습니다.")

    episode_dirs = sorted(p for p in episodes_dir.iterdir() if p.is_dir())
    if args.limit:
        episode_dirs = episode_dirs[: args.limit]

    # 무거운 import는 인자 검증 후에.
    from models.qwen_esa_generator import QwenESAGenerator

    generator = QwenESAGenerator(load_in_4bit=not args.no_4bit)

    n_valid = n_invalid = n_written = 0
    for ep_dir in episode_dirs:
        label_path = ep_dir / "esa_label.json"
        existing = json.loads(label_path.read_text(encoding="utf-8"))
        image = Image.open(ep_dir / "rgb.png").convert("RGB")
        instruction = (ep_dir / "instruction.txt").read_text(encoding="utf-8").strip()

        result = generator.generate(image, instruction)
        status = "valid" if result.valid else "INVALID"
        print(f"[{ep_dir.name}] {status}  "
              f"action={result.semantic_fields.get('action_type', '?')}  "
              f"contact={result.semantic_fields.get('contact', {}).get('mode', '?')}  "
              f"force={result.semantic_fields.get('force', {}).get('objective', '?')}")
        if result.errors:
            for e in result.errors:
                print(f"    ! {e}")

        if result.valid:
            n_valid += 1
        else:
            n_invalid += 1
            if not args.overwrite_invalid:
                print("    -> 검증 실패, 기존 라벨 유지 (건너뜀)")
                continue
        if not result.semantic_fields:
            continue

        merged = _merge(existing, result.semantic_fields)
        if args.dry_run:
            continue
        shutil.copyfile(label_path, label_path.with_suffix(".json.bak"))
        label_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        n_written += 1

    print(f"\n요약: valid={n_valid} invalid={n_invalid} written={n_written} "
          f"(dry_run={args.dry_run})")


if __name__ == "__main__":
    main()
