from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from ..backends.base import Backend, CallTracker
from ..data.sample import Sample


@dataclass
class Prediction:
    text: str                                   # full response, as seen by the benchmark parser / judges
    answer: Optional[str] = None                # the method's decided answer (letter(s) or text), if known
    trace: Dict[str, Any] = field(default_factory=dict)


class Method(ABC):
    name = "method"

    def __init__(self, backend: Backend, bench: str, all_cfg: Dict[str, Dict[str, Any]],
                 official: Optional[Any] = None):
        self.backend = backend
        self.bench_cfg = all_cfg.get("benchmarks", {}).get(bench, {})
        self.official = official

    @abstractmethod
    def run(self, sample: Sample, tracker: CallTracker) -> Prediction:
        """`sample` is the public view (no gold fields)."""
