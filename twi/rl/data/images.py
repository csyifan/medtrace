"""Write capped-size copies of every training image so the policy, the frameworks and the verifier all see
the same pixels and the visual token count stays bounded."""
from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

from ...data.sample import load_image
from .items import RLItem


def _target(src: str, out_dir: Path) -> Path:
    h = hashlib.sha1(src.encode("utf-8")).hexdigest()
    return out_dir / h[:2] / f"{h}.jpg"


def _write(src: str, dst: Path, max_edge: Optional[int]) -> Optional[str]:
    if dst.exists():
        return str(dst)
    try:
        img = load_image(src, max_edge)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.jpg")
        img.save(tmp, format="JPEG", quality=95)
        tmp.replace(dst)
        return str(dst)
    except Exception as e:
        print(f"[images] cannot read {src}: {type(e).__name__}: {e}")
        return None


def materialize(items: List[RLItem], out_dir: Path, max_edge: Optional[int], workers: int = 32) -> List[RLItem]:
    srcs = sorted({p for it in items for p in it.image_paths})
    mapping: Dict[str, Optional[str]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for src, dst in zip(srcs, pool.map(lambda s: _write(s, _target(s, out_dir), max_edge), srcs)):
            mapping[src] = dst
    kept = []
    for it in items:
        new = [mapping.get(p) for p in it.image_paths]
        if all(new):
            it.meta.setdefault("source_paths", list(it.image_paths))
            it.image_paths = [str(p) for p in new]
            kept.append(it)
    return kept
