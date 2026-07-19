"""Thread-local MP4 recording hook for MuJoCo action controllers."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import imageio.v2 as imageio
import mujoco

from sim.mujoco_esa_datagen import _camera


_LOCAL = threading.local()


class MujocoVideoRecorder:
    """Sample simulator states and encode them directly to H.264 MP4."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        output: Path,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 20,
    ) -> None:
        self.model = model
        self.data = data
        self.output = output
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.renderer = mujoco.Renderer(model, height=height, width=width)
        self.writer = imageio.get_writer(
            str(output),
            fps=fps,
            codec="libx264",
            pixelformat="yuv420p",
            macro_block_size=2,
        )
        timestep = max(float(model.opt.timestep), 1e-6)
        self.capture_every_steps = max(1, round(1.0 / (fps * timestep)))
        self._steps = 0
        self._last_capture_step = -1

    def capture(self, *, force: bool = False) -> None:
        if not force and self._steps % self.capture_every_steps:
            self._steps += 1
            return
        if force and self._last_capture_step == self._steps:
            return
        self.renderer.update_scene(self.data, camera=_camera())
        self.writer.append_data(self.renderer.render().copy())
        self._last_capture_step = self._steps
        self._steps += 1

    def close(self) -> None:
        try:
            self.writer.close()
        finally:
            self.renderer.close()


def record_simulation_step(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Capture one eligible frame when this thread has an active recorder."""

    recorder = getattr(_LOCAL, "recorder", None)
    if recorder is not None and recorder.model is model and recorder.data is data:
        recorder.capture()


@contextmanager
def record_simulation(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    output: Path,
    *,
    width: int = 640,
    height: int = 480,
    fps: int = 20,
) -> Iterator[MujocoVideoRecorder]:
    """Record controller steps on the current thread into one MP4 file."""

    if getattr(_LOCAL, "recorder", None) is not None:
        raise RuntimeError("a MuJoCo recorder is already active on this thread")
    recorder = MujocoVideoRecorder(
        model, data, output, width=width, height=height, fps=fps
    )
    _LOCAL.recorder = recorder
    try:
        recorder.capture(force=True)
        yield recorder
        recorder.capture(force=True)
    finally:
        _LOCAL.recorder = None
        recorder.close()
