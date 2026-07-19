import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim.mujoco_scenario_execution_check import _step
from sim.mujoco_task_scenarios import SCENARIOS, _configure_scene
from sim.mujoco_video_recorder import record_simulation


def test_records_controller_steps_as_playable_mp4(tmp_path):
    scene = (
        Path(__file__).resolve().parents[1]
        / "sim"
        / "mujoco_assets"
        / "colored_blocks_scene.xml"
    )
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    _configure_scene(model, data, SCENARIOS["free_blocks"])
    output = tmp_path / "action.mp4"

    with record_simulation(model, data, output, width=160, height=120, fps=20):
        for _ in range(60):
            _step(model, data)

    reader = imageio.get_reader(output)
    try:
        assert reader.get_meta_data()["fps"] == 20.0
        assert reader.count_frames() >= 3
    finally:
        reader.close()
    assert output.stat().st_size > 1000
