"""Remove training images that (nearly) match any benchmark image, using a 64-bit DCT perceptual hash."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

from ...backends.images import split_side_by_side
from ...data.sample import load_image
from .items import RLItem

_N = 32
_DCT = np.array([[(math.sqrt(1.0 / _N) if k == 0 else math.sqrt(2.0 / _N)) * math.cos(math.pi * (2 * n + 1) * k / (2 * _N))
                  for n in range(_N)] for k in range(_N)])
_POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(img: Image.Image) -> int:
    g = np.asarray(img.convert("L").resize((_N, _N), Image.LANCZOS), dtype=np.float64)
    # NumPy 2.0 + macOS Accelerate raises spurious floating-point warnings in matmul; the values are fine
    with np.errstate(all="ignore"):
        low = (_DCT @ g @ _DCT.T)[:8, :8].flatten()
    if not np.all(np.isfinite(low)):
        raise ValueError("non-finite DCT coefficients")
    med = np.median(low[1:])
    bits = 0
    for b in (low > med):
        bits = (bits << 1) | int(b)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class HashIndex:
    def __init__(self, hashes: Iterable[int]):
        self.h = np.array(list(hashes), dtype=np.uint64)

    def __len__(self) -> int:
        return len(self.h)

    def min_distance(self, h: int) -> int:
        if len(self.h) == 0:
            return 64
        x = np.bitwise_xor(self.h, np.uint64(h))
        return int(_POP8[x.view(np.uint8)].reshape(-1, 8).sum(axis=1).min())


def image_hashes(img: Image.Image, include_halves: bool) -> List[int]:
    out = [phash(img)]
    if include_halves:
        halves = split_side_by_side(img)
        if halves:
            out += [phash(h) for h in halves]
    return out


def benchmark_index(all_cfg: Dict[str, Dict[str, Any]], include_halves: bool = True, workers: int = 32
                    ) -> Tuple[HashIndex, Dict[str, int]]:
    from ...data import load_benchmark

    hashes: List[int] = []
    counts: Dict[str, int] = {}
    for bench in ("m3cot", "medframeqa"):
        try:
            samples = load_benchmark(bench, all_cfg)
        except Exception as e:
            raise RuntimeError(f"cannot load {bench} for deduplication: {e}") from e

        def one(s):
            return [h for img in s.load_images() for h in image_hashes(img, include_halves)]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            got = [h for hs in pool.map(one, samples) for h in hs]
        if not got:
            raise ValueError(f"no readable {bench} images found for deduplication; check configs/paths.yaml")
        counts[bench] = len(got)
        hashes += got
    return HashIndex(hashes), counts


def dedup_items(items: List[RLItem], index: HashIndex, max_distance: int, workers: int = 32
                ) -> Tuple[List[RLItem], Dict[str, int]]:
    paths = sorted({p for it in items for p in it.image_paths})

    def dist(p: str) -> Optional[int]:
        try:
            return index.min_distance(phash(load_image(p)))
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        d = dict(zip(paths, pool.map(dist, paths)))
    kept, dropped = [], 0
    for it in items:
        ds = [d.get(p) for p in it.image_paths]
        if any(x is None or x <= max_distance for x in ds):
            dropped += 1
            continue
        it.meta["min_bench_distance"] = min(ds)
        kept.append(it)
    return kept, {"kept": len(kept), "dropped": dropped,
                  "images_matching_benchmark": sum(1 for x in d.values() if x is not None and x <= max_distance)}
