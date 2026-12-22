"""Backend interface.

Messages use an internal format: {"role": ..., "content": str | [part, ...]} where a part is either a
string (text) or a PIL.Image. Backends translate this to their wire format.
"""
from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image

Message = Dict[str, Any]


def user(*parts: Any) -> Message:
    return {"role": "user", "content": [p for p in parts if p is not None and p != ""]}


def assistant(text: str) -> Message:
    return {"role": "assistant", "content": text}


def system(text: str) -> Message:
    return {"role": "system", "content": text}


@dataclass
class GenOutput:
    texts: List[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    # per choice: entropy of each generated token over the normalized top-k distribution (if requested)
    token_entropies: Optional[List[List[float]]] = None
    finish_reasons: Optional[List[str]] = None

    @property
    def text(self) -> str:
        return self.texts[0] if self.texts else ""


@dataclass
class ChoiceOutput:
    probs: Dict[str, float]           # normalized over the requested choices
    mass: float                       # probability mass the model put on the choices before renormalizing
    method: str                       # logprobs | sampling | uniform
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0


@dataclass
class CallTracker:
    """Per-sample accounting of model calls (thread-confined: one tracker per sample)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    api_latency_s: float = 0.0
    by_kind: Dict[str, int] = field(default_factory=dict)

    def add(self, out: Any, kind: str = "call") -> Any:
        self.calls += 1
        self.prompt_tokens += int(getattr(out, "prompt_tokens", 0) or 0)
        self.completion_tokens += int(getattr(out, "completion_tokens", 0) or 0)
        self.api_latency_s += float(getattr(out, "latency_s", 0.0) or 0.0)
        self.by_kind[kind] = self.by_kind.get(kind, 0) + 1
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "api_latency_s": round(self.api_latency_s, 4),
            "by_kind": dict(self.by_kind),
        }


class Backend(ABC):
    name: str = "backend"
    bbox_format: str = "norm1000"
    supports_prefill: bool = True
    supports_logprobs: bool = True

    @abstractmethod
    def generate(
        self,
        messages: List[Message],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        n: int = 1,
        mode: str = "default",
        entropy_top_k: int = 0,
        seed: Optional[int] = None,
    ) -> GenOutput:
        """Generate text. mode='direct' skips reasoning for thinking models (via the configured prefix)."""

    @abstractmethod
    def choice_probs(
        self,
        messages: List[Message],
        choices: Sequence[str],
        *,
        prefix: str = "Answer:",
        aliases: Optional[Dict[str, Sequence[str]]] = None,
    ) -> ChoiceOutput:
        """Probability of each choice label as the first answer token after `prefix` (direct mode)."""


class ImageCache:
    """Maps live PIL images to their encoded data URLs (identity-keyed, bounded)."""

    def __init__(self, maxsize: int = 256):
        from collections import OrderedDict

        self._d: "OrderedDict[int, tuple]" = OrderedDict()
        self._max = maxsize
        self._lock = threading.Lock()

    def get(self, img: Image.Image) -> Optional[str]:
        with self._lock:
            v = self._d.get(id(img))
            if v is not None and v[0] is img:
                self._d.move_to_end(id(img))
                return v[1]
        return None

    def put(self, img: Image.Image, url: str) -> None:
        with self._lock:
            self._d[id(img)] = (img, url)
            self._d.move_to_end(id(img))
            while len(self._d) > self._max:
                self._d.popitem(last=False)
