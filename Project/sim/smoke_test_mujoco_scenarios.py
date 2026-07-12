"""Generate and validate every registered MuJoCo ESA task scenario."""

from __future__ import annotations

import json
import importlib.util
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.mujoco_task_scenarios import SCENARIOS, generate_scenarios

_ontology_spec = importlib.util.spec_from_file_location(
    "esa_ontology_standalone", Path(__file__).resolve().parents[1] / "esa" / "ontology.py"
)
assert _ontology_spec and _ontology_spec.loader
_ontology = importlib.util.module_from_spec(_ontology_spec)
_ontology_spec.loader.exec_module(_ontology)
ActionType = _ontology.ActionType
ContactMode = _ontology.ContactMode
DesiredEffectPredicate = _ontology.DesiredEffectPredicate
ForceStrategy = _ontology.ForceStrategy
Predicate = _ontology.Predicate
RecoveryStrategy = _ontology.RecoveryStrategy


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "scenarios"
        generate_scenarios(root, list(SCENARIOS), 1, 160, 120)
        episodes = sorted((root / "episodes").iterdir())
        assert len(episodes) == len(SCENARIOS)
        for episode in episodes:
            label = json.loads((episode / "esa_label.json").read_text(encoding="utf-8"))
            objects = json.loads((episode / "objects.json").read_text(encoding="utf-8"))
            object_ids = {obj["object_id"] for obj in objects}
            ActionType[label["action_type"].upper()]
            ContactMode[label["contact"]["mode"].upper()]
            DesiredEffectPredicate[label["desired_effect"]["predicate"].upper()]
            ForceStrategy[label["force"]["objective"].upper()]
            RecoveryStrategy[label["recovery"]["default"].upper()]
            for name in label["success_predicates"] + label["failure_predicates"]:
                Predicate[name.upper()]
            assert label["target_object_id"] in object_ids
            effect_object = label["desired_effect"]["object"]
            assert effect_object == "NONE" or effect_object in object_ids

        unreachable_episode = next(
            episode
            for episode in episodes
            if json.loads((episode / "esa_label.json").read_text(encoding="utf-8"))["scenario_id"]
            == "unreachable_clutter"
        )
        unreachable_objects = json.loads(
            (unreachable_episode / "objects.json").read_text(encoding="utf-8")
        )
        red = next(obj for obj in unreachable_objects if obj["object_id"] == "red_block")
        assert red["reachability"]["reachable"] is False
        print(f"MUJOCO {len(SCENARIOS)}-SCENARIO SMOKE TEST OK")


if __name__ == "__main__":
    main()
