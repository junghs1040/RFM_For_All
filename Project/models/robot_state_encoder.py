"""Robot State Token Encoder (Document 03.2.md 4.3절).

관절 상태를 그대로 VLM language token으로 변환하지 않고 작은 MLP encoder를 사용한다.
초기 MVP에서는 pooled robot token 하나로 시작한다.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RobotStateEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 512) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, robot_state: torch.Tensor) -> torch.Tensor:
        """robot_state: [B, state_dim] -> [B, 1, hidden_dim] (단일 robot token)."""

        token = self.mlp(robot_state)
        return token.unsqueeze(1)
