"""Model exports loaded lazily so inference-only deployments stay minimal."""

from __future__ import annotations

from importlib import import_module

__all__ = [
    "ESADecoder",
    "ESADecoderConfig",
    "ObjectRecord",
    "ObjectTokenEncoder",
    "RobotStateEncoder",
]


_EXPORTS = {
    "ESADecoder": ("models.esa_decoder", "ESADecoder"),
    "ESADecoderConfig": ("models.esa_decoder", "ESADecoderConfig"),
    "ObjectRecord": ("models.object_encoder", "ObjectRecord"),
    "ObjectTokenEncoder": ("models.object_encoder", "ObjectTokenEncoder"),
    "RobotStateEncoder": ("models.robot_state_encoder", "RobotStateEncoder"),
}


def __getattr__(name: str):
    """Preserve the package API without importing training modules eagerly."""

    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value
