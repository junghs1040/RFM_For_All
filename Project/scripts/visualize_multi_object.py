"""여러 object_type 데이터셋을 한 장의 PNG로 비교 시각화한다.

dataset_multi/<object_type>/episodes/ 구조를 읽어, 물체 종류별로 한 행씩
[RGB | mask 오버레이] 를 보여준다. object 교체가 실제로 반영됐는지 눈으로 비교하는 용도.

실행:
    python scripts/visualize_multi_object.py --root ./dataset_multi --out ./multi_object_preview.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _first_episode(obj_dir: Path) -> Path | None:
    eps = sorted((obj_dir / "episodes").glob("ep_*"))
    return eps[0] if eps else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./dataset_multi")
    parser.add_argument("--out", type=str, default="./multi_object_preview.png")
    args = parser.parse_args()

    root = Path(args.root)
    obj_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "episodes").exists())

    rows = [(d.name, _first_episode(d)) for d in obj_dirs]
    rows = [(name, ep) for name, ep in rows if ep is not None]
    n = len(rows)
    if n == 0:
        raise SystemExit(f"{root} 에 에피소드가 없습니다.")

    fig, axes = plt.subplots(n, 2, figsize=(6, 3 * n))
    if n == 1:
        axes = axes[None, :]

    for row, (obj_name, ep) in enumerate(rows):
        rgb = np.array(Image.open(ep / "rgb.png").convert("RGB"))
        objects = json.loads((ep / "objects.json").read_text(encoding="utf-8"))
        obj = objects[0]
        mask = np.array(Image.open(ep / obj["mask_path"]).convert("L")) > 127
        c3d = [round(v, 3) for v in obj["center_3d"]]

        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{obj_name}  (RGB)", fontsize=11)

        overlay = rgb.copy()
        overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title(f"mask {int(mask.sum())}px | center={c3d}", fontsize=9)

        for col in range(2):
            axes[row, col].axis("off")

    fig.suptitle("ESA datagen: object type 비교 (앞에 놓인 물체 교체 테스트)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    print(f"saved -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
