"""Image encoding for inference and side-by-side splitting for deduplication."""
from __future__ import annotations

import base64
import io
from typing import List, Optional

from PIL import Image

def to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    src = getattr(img, "twi_src", None)
    if src is not None:
        raw, mime = src
        return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    buf = io.BytesIO()
    fmt = fmt.upper()
    if fmt == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=95)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG")
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


def split_side_by_side(img: Image.Image, min_aspect: float = 1.5) -> Optional[List[Image.Image]]:
    w, h = img.size
    if h == 0 or w / float(h) < min_aspect:
        return None
    mid = w // 2
    return [img.crop((0, 0, mid, h)), img.crop((mid, 0, w, h))]
