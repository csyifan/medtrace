from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class RLItem:
    uid: str
    source: str
    question: str
    options: Dict[str, str]          # letter -> text; every training item is multiple choice
    answer: str                      # gold letter
    image_paths: List[str]
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_images(self) -> int:
        return len(self.image_paths)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_items(items: List[RLItem], path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")


def read_items(path: Path | str) -> List[RLItem]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(RLItem(**json.loads(line)))
    return out
