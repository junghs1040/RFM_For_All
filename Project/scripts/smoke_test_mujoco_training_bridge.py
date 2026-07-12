"""Verify that a MuJoCo-generated episode reaches decoder loss/backward unchanged."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from data.collate import esa_raw_collate_fn
from data.esa_dataset import EsaEpisodeDataset
from esa.ontology import DEFAULT_PART_VOCABULARY
from models.esa_decoder import ESADecoder, ESADecoderConfig
from models.object_encoder import ObjectTokenEncoder
from models.robot_state_encoder import RobotStateEncoder
from models.training_step import run_training_step
from scripts.make_toy_dataset import ROBOT_STATE_FIELDS
from scripts.smoke_test_pipeline import FAKE_VLM_DIM, build_fake_cached_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()

    dataset = EsaEpisodeDataset(args.dataset, ROBOT_STATE_FIELDS)
    if len(dataset) < 2:
        raise ValueError("smoke test needs at least two MuJoCo episodes")
    raw_samples = [dataset[i] for i in range(2)]
    expected_candidates = max(len(sample.objects) + 1 for sample in raw_samples)
    batch = esa_raw_collate_fn(
        [build_fake_cached_sample(sample, i) for i, sample in enumerate(raw_samples)]
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden_dim = 64
    object_encoder = ObjectTokenEncoder(FAKE_VLM_DIM, hidden_dim).to(device)
    robot_encoder = RobotStateEncoder(len(ROBOT_STATE_FIELDS), hidden_dim).to(device)
    decoder = ESADecoder(
        ESADecoderConfig(
            FAKE_VLM_DIM,
            hidden_dim,
            hidden_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_heads=4,
            num_parts=len(DEFAULT_PART_VOCABULARY),
        )
    ).to(device)

    outputs, _, loss, logs = run_training_step(
        batch,
        object_encoder,
        robot_encoder,
        decoder,
        DEFAULT_PART_VOCABULARY,
        device,
    )
    loss.backward()
    assert outputs["target_logits"].shape == (2, expected_candidates)
    print(f"MUJOCO -> DATASET -> DECODER OK (loss={logs['total']:.4f})")


if __name__ == "__main__":
    main()
