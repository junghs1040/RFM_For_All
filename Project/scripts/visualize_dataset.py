"""생성된 ESA 데이터셋을 한 장의 PNG로 시각화한다.

각 에피소드 행마다: [RGB | mask 오버레이 | target center 마커] 를 보여주고,
esa_label의 핵심 필드(target, action, center_3d)를 캡션으로 단다.

실행:
    python scripts/visualize_dataset.py --root ./dataset --out ./dataset_preview.png --num 4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="./dataset")
    parser.add_argument("--out", type=str, default="./dataset_preview.png")
    parser.add_argument("--num", type=int, default=4)
    args = parser.parse_args()

    episodes_dir = Path(args.root) / "episodes"
    ep_ids = sorted(p.name for p in episodes_dir.iterdir() if p.is_dir())[: args.num]

    n = len(ep_ids)
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    if n == 1:
        axes = axes[None, :]

    for row, ep_id in enumerate(ep_ids):
        ep = episodes_dir / ep_id
        rgb = np.array(Image.open(ep / "rgb.png").convert("RGB"))
        label = json.loads((ep / "esa_label.json").read_text(encoding="utf-8"))
        objects = json.loads((ep / "objects.json").read_text(encoding="utf-8"))
        obj = objects[0]
        mask = np.array(Image.open(ep / obj["mask_path"]).convert("L")) > 127

        # 1열: RGB
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"{ep_id}  RGB", fontsize=10)

        # 2열: mask 오버레이 (target을 빨강 반투명으로)
        overlay = rgb.copy()
        overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        axes[row, 1].imshow(overlay)
        axes[row, 1].set_title(f"target mask: {obj['object_id']} ({int(mask.sum())}px)", fontsize=10)

        # 3열: mask 중심 + bbox
        axes[row, 2].imshow(rgb)
        ys, xs = np.nonzero(mask)
        if len(xs):
            cx, cy = xs.mean(), ys.mean()
            axes[row, 2].plot(cx, cy, "y+", markersize=15, markeredgewidth=2)
            axes[row, 2].add_patch(
                plt.Rectangle(
                    (xs.min(), ys.min()),
                    xs.max() - xs.min(),
                    ys.max() - ys.min(),
                    fill=False,
                    edgecolor="lime",
                    linewidth=1.5,
                )
            )
        c3d = [round(v, 3) for v in obj["center_3d"]]
        axes[row, 2].set_title(
            f"{label['action_type']} | center_3d={c3d}", fontsize=8
        )

        for col in range(3):
            axes[row, col].axis("off")

    instruction = json.loads((episodes_dir / ep_ids[0] / "esa_label.json").read_text(encoding="utf-8")).get(
        "instruction", ""
    )
    fig.suptitle(f"ESA dataset preview  |  instruction: {instruction}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(args.out, dpi=110, bbox_inches="tight")
    print(f"saved -> {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
