from __future__ import annotations

from typing import Any

from esa.schema import ExecutableSemanticAction
from esa.validator import validate_esa


def compile_esa(*args: Any, **kwargs: Any) -> ExecutableSemanticAction:
    """Lazy compiler import so schema/executor use does not require PyTorch."""

    from esa.compiler import compile_esa as _compile_esa

    return _compile_esa(*args, **kwargs)


__all__ = ["compile_esa", "ExecutableSemanticAction", "validate_esa"]
