# Simulation backend policy

The active/default backend is **MuJoCo**.

- `mujoco_esa_datagen.py`: RGB-D + instance-segmentation ESA dataset generation
- `mujoco_colored_blocks_demo.py`: multi-view scene preview
- `mujoco_reachability.py`: bounded TCP-pose IK and pregrasp collision checks
- `mujoco_grasp_physics_check.py`: bilateral contact, friction grasp and lift verification
- `mujoco_task_scenarios.py`: push, tray, stack, button, drawer, insertion, wipe and recovery datasets
- `smoke_test_mujoco_scenarios.py`: validates every scenario, ontology name and target/effect pointer
- `mujoco_scenario_execution_check.py`: oracle progression and executable predicate checks for all scenarios
- `mujoco_assets/`: versioned MJCF scenes and assets

New simulation work should be added to this MuJoCo path and should communicate with the rest of
the project through the simulator-neutral RGB-D interfaces in `perception/`.

Files named `isaac_*`, `esa_camera_cfg.py`, `datagen_multi_object.py`, and
`launch_isaac_mcp.py` are retained only for reproducing earlier experiments. They are optional,
are not installed by `requirements.txt`, and are not part of the default test/data workflow.
