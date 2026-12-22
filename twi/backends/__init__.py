from __future__ import annotations

from typing import Any, Dict

from .base import Backend, CallTracker, ChoiceOutput, GenOutput, assistant, user


def build_backend(mcfg: Dict[str, Any], seed: int = 0) -> Backend:
    if mcfg.get("type") == "mock":
        from .mock import MockBackend

        return MockBackend(name=mcfg.get("name", "mock"))
    from .openai_compat import OpenAICompatBackend

    return OpenAICompatBackend(mcfg, seed=seed)


__all__ = ["Backend", "CallTracker", "ChoiceOutput", "GenOutput", "assistant", "user", "build_backend"]
