"""Benchmark-agnostic sample container. Gold fields live in `gold` and are removed by `public()`."""
from __future__ import annotations

import copy
import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from PIL import Image

ImageRef = Union[str, Path, bytes, Image.Image]

_MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


@dataclass
class Sample:
    uid: str
    bench: str
    question: str                     # question stem without the option list
    raw_question: str                 # question exactly as stored in the benchmark (official prompts use it)
    options: Dict[str, str]           # ordered letter -> option text ({} for short answers)
    qtype: str                        # single | multiple | bool | short (used by methods)
    image_refs: List[ImageRef]
    meta: Dict[str, Any] = field(default_factory=dict)      # public metadata (task, modality, keyword, ...)
    gold: Dict[str, Any] = field(default_factory=dict)      # answer, gold reasoning; never shown to methods
    max_image_edge: Optional[int] = None

    @property
    def n_images(self) -> int:
        return len(self.image_refs)

    def public(self) -> "Sample":
        s = copy.copy(self)
        s.gold = {}
        s.meta = dict(self.meta)
        return s

    def load_images(self) -> List[Image.Image]:
        return [load_image(ref, self.max_image_edge) for ref in self.image_refs]


def load_image(ref: ImageRef, max_edge: Optional[int] = None) -> Image.Image:
    raw: Optional[bytes] = None
    if isinstance(ref, Image.Image):
        img = ref
    else:
        if isinstance(ref, (bytes, bytearray)):
            raw = bytes(ref)
        else:
            raw = Path(ref).read_bytes()
        img = Image.open(io.BytesIO(raw))
        img.load()
    fmt = (img.format or "").upper()
    if img.mode != "RGB":
        img = img.convert("RGB")
    if max_edge and max(img.size) > max_edge:
        scale = max_edge / float(max(img.size))
        img = img.resize((int(img.size[0] * scale), int(img.size[1] * scale)), Image.LANCZOS)
        raw = None
    if raw is not None and fmt in _MIME and img.mode == "RGB":
        # untouched frame: the backend can send the original encoded bytes (what the official evals send)
        try:
            img.twi_src = (raw, _MIME[fmt])  # type: ignore[attr-defined]
        except AttributeError:  # pragma: no cover
            pass
    return img
