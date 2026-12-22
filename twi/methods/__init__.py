from __future__ import annotations

from typing import Any, Dict, Optional

from ..backends.base import Backend
from .base import Method, Prediction
from .main import CoT, Direct, ObsAnswer

METHODS = {cls.name: cls for cls in (Direct, CoT, ObsAnswer)}


def build_method(name: str, backend: Backend, bench: str, all_cfg: Dict[str, Dict[str, Any]], official: Optional[Any] = None) -> Method:
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}; available: {', '.join(sorted(METHODS))}")
    return METHODS[name](backend, bench, all_cfg, official)


__all__ = ["METHODS", "Method", "Prediction", "build_method"]
