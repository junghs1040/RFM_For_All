"""Object Token Encoder (Document 03.2.md 4.2절).

장면의 각 객체를 하나의 token으로 만든다.
    h_i^obj = MLP(h_i^roi, pose_i, size_i, category_i)

h_i^roi는 VLM vision patch grid에서 object mask로 masked-average-pooling한 값이다.
마지막에는 항상 'NONE' object token을 하나 붙인다 (target이 없는 경우를 표현하기 위해,
03.2.md 10.1절 pointer_logits의 NONE class와 대응).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ObjectRecord:
    object_id: str
    category_id: int
    mask: torch.Tensor  # [H, W] float 0/1, 원본 이미지(rgb) 해상도 기준
    center_3d: tuple[float, float, float]
    size_xyz: tuple[float, float, float]
    coordinate_frame: str = "robot_base"
    position_uncertainty: float = 0.0
    depth_valid_ratio: float = 1.0
    visibility: float = 1.0
    geometry_confidence: float = 1.0
    point_cloud: torch.Tensor | None = None


class ObjectTokenEncoder(nn.Module):
    def __init__(
        self,
        vlm_patch_dim: int,
        hidden_dim: int = 512,
        num_categories: int = 64,
        category_embed_dim: int = 32,
    ) -> None:
        super().__init__()
        self.category_embedding = nn.Embedding(num_categories, category_embed_dim)
        self.none_token = nn.Parameter(torch.randn(hidden_dim) * 0.02)

        self.roi_proj = nn.Linear(vlm_patch_dim, hidden_dim)
        # 3D pose/size와 함께 RGB-D 측정 품질을 넣는다. 좌표가 불확실한 객체를
        # decoder가 확실한 metric observation과 동일하게 취급하지 않도록 하기 위함이다.
        self.pose_size_mlp = nn.Sequential(
            nn.Linear(10, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2 + category_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _masked_roi_pool(self, patch_grid: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """patch_grid: [grid_h, grid_w, D], mask: [H, W] (원본 해상도) -> [D]."""

        grid_h, grid_w, _ = patch_grid.shape
        mask_4d = mask.float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        weights = F.interpolate(mask_4d, size=(grid_h, grid_w), mode="area")[0, 0]  # [grid_h, grid_w]

        total = weights.sum()
        if total.item() < 1e-6:
            # mask가 patch grid 해상도에서 완전히 사라진 경우 (아주 작은 물체) -> 균등 평균으로 폴백
            weights = torch.ones_like(weights) / (grid_h * grid_w)
            total = weights.sum()

        weights = weights / total
        pooled = (patch_grid * weights.unsqueeze(-1)).sum(dim=(0, 1))  # [D]
        return pooled

    def forward(
        self,
        patch_grid: torch.Tensor,
        objects: list[ObjectRecord],
        device: torch.device,
    ) -> tuple[torch.Tensor, list[str]]:
        """patch_grid: [grid_h, grid_w, D_vlm] (단일 sample).

        반환: object_tokens [N_obj+1, hidden_dim], object_ids (마지막 원소는 "NONE").
        """

        tokens = []
        for obj in objects:
            roi = self._masked_roi_pool(patch_grid, obj.mask.to(device))
            roi_feat = self.roi_proj(roi)

            pose_size_quality = torch.tensor(
                [
                    *obj.center_3d,
                    *obj.size_xyz,
                    obj.depth_valid_ratio,
                    obj.visibility,
                    min(max(obj.position_uncertainty / 0.1, 0.0), 1.0),
                    obj.geometry_confidence,
                ],
                dtype=torch.float32,
                device=device,
            )
            pose_feat = self.pose_size_mlp(pose_size_quality)

            cat_feat = self.category_embedding(
                torch.tensor(obj.category_id, device=device)
            )

            fused = self.fuse(torch.cat([roi_feat, pose_feat, cat_feat], dim=-1))
            tokens.append(fused)

        tokens.append(self.none_token.to(device))
        object_ids = [obj.object_id for obj in objects] + ["NONE"]

        return torch.stack(tokens, dim=0), object_ids
