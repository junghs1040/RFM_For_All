"""ESA Query Decoder (Document 03.2.md 5절, 03.2.1 Learnable query).

VLM token + Object token + Robot token을 memory로 두고,
ESA의 각 의미 필드에 대응하는 learnable query가 cross-attention으로 정보를 모은 뒤,
필드 성격에 맞는 typed head(pointer / classification / regression / multi-label)로 출력한다.

Query 순서는 고정이며 (target, action, part, effect_predicate, effect_object, contact,
approach, force, success, failure, recovery) forward()의 인덱싱과 반드시 일치해야 한다.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from esa.ontology import (
    ActionType,
    ContactMode,
    DesiredEffectPredicate,
    ForceStrategy,
    Predicate,
    RecoveryStrategy,
)

QUERY_NAMES = [
    "target",
    "action",
    "part",
    "effect_predicate",
    "effect_object",
    "contact",
    "approach",
    "force",
    "success",
    "failure",
    "recovery",
]
QUERY_INDEX = {name: i for i, name in enumerate(QUERY_NAMES)}


@dataclass
class ESADecoderConfig:
    vlm_dim: int
    object_dim: int
    robot_dim: int
    hidden_dim: int = 512
    num_layers: int = 4
    num_heads: int = 8
    dropout: float = 0.1
    num_parts: int = 9
    num_action_types: int = len(ActionType)
    num_contact_modes: int = len(ContactMode)
    num_force_modes: int = len(ForceStrategy)
    num_predicates: int = len(Predicate)
    num_recovery_modes: int = len(RecoveryStrategy)
    num_effect_predicates: int = len(DesiredEffectPredicate)


class ESADecoder(nn.Module):
    def __init__(self, cfg: ESADecoderConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.vlm_proj = nn.Linear(cfg.vlm_dim, cfg.hidden_dim)
        self.object_proj = nn.Linear(cfg.object_dim, cfg.hidden_dim)
        self.robot_proj = nn.Linear(cfg.robot_dim, cfg.hidden_dim)

        self.query_embed = nn.Embedding(len(QUERY_NAMES), cfg.hidden_dim)

        layer = nn.TransformerDecoderLayer(
            d_model=cfg.hidden_dim,
            nhead=cfg.num_heads,
            dim_feedforward=cfg.hidden_dim * 4,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.num_layers)

        # --- typed heads ---
        self.action_head = nn.Linear(cfg.hidden_dim, cfg.num_action_types)
        self.part_head = nn.Linear(cfg.hidden_dim, cfg.num_parts)
        self.effect_predicate_head = nn.Linear(cfg.hidden_dim, cfg.num_effect_predicates)
        self.contact_head = nn.Linear(cfg.hidden_dim, cfg.num_contact_modes)
        self.force_head = nn.Linear(cfg.hidden_dim, cfg.num_force_modes)
        self.success_head = nn.Linear(cfg.hidden_dim, cfg.num_predicates)
        self.failure_head = nn.Linear(cfg.hidden_dim, cfg.num_predicates)
        self.recovery_head = nn.Linear(cfg.hidden_dim, cfg.num_recovery_modes)

        self.approach_direction_head = nn.Linear(cfg.hidden_dim, 3)
        self.precontact_distance_head = nn.Linear(cfg.hidden_dim, 1)
        self.orientation_6d_head = nn.Linear(cfg.hidden_dim, 6)

        # pointer head 전용 projection (target / effect_object가 공유)
        self.pointer_query_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.pointer_key_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

    def _pointer_logits(
        self,
        query: torch.Tensor,
        object_tokens: torch.Tensor,
        object_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """query: [B, D], object_tokens: [B, N_obj, D] -> logits [B, N_obj]."""

        q = self.pointer_query_proj(query).unsqueeze(1)  # [B, 1, D]
        k = self.pointer_key_proj(object_tokens)  # [B, N_obj, D]
        logits = torch.sum(q * k, dim=-1) / (self.cfg.hidden_dim ** 0.5)

        if object_mask is not None:
            logits = logits.masked_fill(~object_mask, float("-inf"))
        return logits

    def forward(
        self,
        vlm_tokens: torch.Tensor,
        object_tokens: torch.Tensor,
        robot_tokens: torch.Tensor,
        object_mask: torch.Tensor | None = None,
        vlm_key_padding_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        vlm_tokens:    [B, N_vlm, D_vlm]
        object_tokens: [B, N_obj, D_obj]  (마지막 원소가 관례적으로 NONE object)
        robot_tokens:  [B, N_robot, D_robot]
        object_mask:   [B, N_obj] True=유효 object (padding이 있을 때만 필요)
        vlm_key_padding_mask: [B, N_vlm] True=padding(무시할 위치). PyTorch 관례를 따른다.
        """

        vlm = self.vlm_proj(vlm_tokens)
        objects = self.object_proj(object_tokens)
        robot = self.robot_proj(robot_tokens)

        memory = torch.cat([vlm, objects, robot], dim=1)

        # decoder memory에서 padding 위치(vlm padding + object padding)를 attention에서 제외한다.
        # object_mask(True=valid)의 padding 부분(~object_mask)도 반드시 마스킹해야,
        # 샘플마다 object 수가 다를 때 padded zero object token이 query 표현에 새어들지 않는다.
        # (이 누락은 object 수가 균일한 toy 데이터에서는 드러나지 않는 종류의 버그다.)
        b = memory.shape[0]
        n_vlm, n_obj, n_robot = vlm.shape[1], objects.shape[1], robot.shape[1]

        if vlm_key_padding_mask is not None:
            vlm_pad = vlm_key_padding_mask
        else:
            vlm_pad = torch.zeros(b, n_vlm, dtype=torch.bool, device=memory.device)

        if object_mask is not None:
            obj_pad = ~object_mask
        else:
            obj_pad = torch.zeros(b, n_obj, dtype=torch.bool, device=memory.device)

        robot_pad = torch.zeros(b, n_robot, dtype=torch.bool, device=memory.device)

        memory_key_padding_mask = None
        if vlm_pad.any() or obj_pad.any():
            memory_key_padding_mask = torch.cat([vlm_pad, obj_pad, robot_pad], dim=1)

        batch_size = memory.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(batch_size, -1, -1)

        z = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
        )

        def q(name: str) -> torch.Tensor:
            return z[:, QUERY_INDEX[name]]

        target_logits = self._pointer_logits(q("target"), objects, object_mask)
        effect_object_logits = self._pointer_logits(q("effect_object"), objects, object_mask)

        approach_direction = F.normalize(self.approach_direction_head(q("approach")), dim=-1)
        precontact_distance = F.softplus(self.precontact_distance_head(q("approach"))).squeeze(-1)

        return {
            "target_logits": target_logits,
            "effect_object_logits": effect_object_logits,
            "action_logits": self.action_head(q("action")),
            "part_logits": self.part_head(q("part")),
            "effect_predicate_logits": self.effect_predicate_head(q("effect_predicate")),
            "contact_logits": self.contact_head(q("contact")),
            "force_logits": self.force_head(q("force")),
            "success_logits": self.success_head(q("success")),
            "failure_logits": self.failure_head(q("failure")),
            "recovery_logits": self.recovery_head(q("recovery")),
            "approach_direction": approach_direction,
            "precontact_distance": precontact_distance,
            "orientation_6d": self.orientation_6d_head(q("approach")),
        }
