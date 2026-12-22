"""Final mix and train / validation split of the RL items.

The validation split is grouped by image: items that share an image file (several questions on one PathVQA or
SLAKE image, a composed item and the single-image items it was built from) land on the same side. A split by
item put most validation images into training as well (round 1: PathVQA 87%, SLAKE 80%, composed 95%), which
made the validation accuracy, and any checkpoint chosen by it, optimistic.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .items import RLItem

ANNOTATION_KEYS = ("pass_rate", "format_rate", "step_spread")


def near_duplicate_links(paths: Sequence[str], max_distance: int = 3, workers: int = 32,
                         cache: Optional[Path] = None) -> List[Tuple[str, str]]:
    """Pairs of image files whose perceptual hashes differ in at most max_distance (<= 3) bits: the same picture
    saved twice, re-encoded or resized. Multi-index hashing: two 64-bit hashes within 3 bits share at least one of
    their four 16-bit blocks exactly, so only images in a common block bucket are compared."""
    from ...data.sample import load_image
    from .dedup import hamming, phash

    assert max_distance <= 3, "block buckets of 16 bits only guarantee recall up to 3 bits"
    hashes: Dict[str, int] = {}
    if cache is not None and cache.exists():
        hashes = {k: int(v) for k, v in json.loads(cache.read_text()).items()}
    todo = sorted(set(paths) - set(hashes))

    def one(p: str) -> Optional[int]:
        try:
            return phash(load_image(p))
        except Exception:
            return None

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for p, h in zip(todo, pool.map(one, todo)):
                if h is not None:
                    hashes[p] = h
        if cache is not None:
            cache.write_text(json.dumps({k: str(v) for k, v in hashes.items()}))
    buckets: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for p in set(paths):
        if p in hashes:
            for b in range(4):
                buckets[(b, (hashes[p] >> (16 * b)) & 0xFFFF)].append(p)
    links = set()
    for group in buckets.values():
        if 1 < len(group) <= 2000:        # a huge bucket means blank / constant images: compare them anyway, capped
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    if a != b and hamming(hashes[a], hashes[b]) <= max_distance:
                        links.add((min(a, b), max(a, b)))
    return sorted(links)


def image_groups(items: Sequence[RLItem], links: Iterable[Tuple[str, str]] = ()) -> List[int]:
    """Group id per item: connected components of the item-image graph (union-find over image paths), with
    near-duplicate image pairs (links) treated as the same image."""
    alias: Dict[str, str] = {}

    def root(p: str) -> str:
        while alias.get(p, p) != p:
            p = alias[p]
        return p

    for a, b in links:
        ra, rb = root(a), root(b)
        if ra != rb:
            alias[ra] = rb
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner: Dict[str, int] = {}
    for i, it in enumerate(items):
        for p in (root(x) for x in it.image_paths):
            if p in owner:
                a, b = find(i), find(owner[p])
                if a != b:
                    parent[a] = b
            else:
                owner[p] = i
    return [find(i) for i in range(len(items))]


def grouped_split(items: Sequence[RLItem], val_ratio: float, seed: int = 0, by_image: bool = True,
                  links: Iterable[Tuple[str, str]] = ()) -> Tuple[List[RLItem], List[RLItem]]:
    """(train, val). With by_image, whole image groups go to one side; val gets about val_ratio of the items."""
    rng = random.Random(seed)
    if not by_image:
        order = list(items)
        rng.shuffle(order)
        n_val = max(1, int(len(order) * val_ratio)) if order else 0
        return order[n_val:], order[:n_val]
    groups: Dict[int, List[RLItem]] = defaultdict(list)
    for it, g in zip(items, image_groups(items, links)):
        groups[g].append(it)
    keys = list(groups)
    rng.shuffle(keys)
    target = max(1, int(len(items) * val_ratio)) if items else 0
    val: List[RLItem] = []
    train: List[RLItem] = []
    for k in keys:
        # a group larger than what val still needs goes to train, so one huge component cannot take over val
        if len(val) < target and len(val) + len(groups[k]) <= max(target, 1) * 1.2:
            val += groups[k]
        else:
            train += groups[k]
    return train, val


def image_overlap(train: Iterable[RLItem], val: Iterable[RLItem]) -> Dict[str, float]:
    """Share of each source's validation images that also occur in training."""
    seen = {p for it in train for p in it.image_paths}
    per: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for it in val:
        for p in it.image_paths:
            per[it.source][0] += p in seen
            per[it.source][1] += 1
    return {s: a / max(1, b) for s, (a, b) in sorted(per.items())}


def apply_caps(items: Sequence[RLItem], caps: Dict[str, int], seed: int = 0) -> Tuple[List[RLItem], Dict[str, int]]:
    """Keep at most caps[source] items of each capped source (a seeded random subset); others are kept whole."""
    rng = random.Random(seed)
    by_src: Dict[str, List[RLItem]] = defaultdict(list)
    for it in items:
        by_src[it.source].append(it)
    out: List[RLItem] = []
    dropped: Dict[str, int] = {}
    for src, its in by_src.items():
        cap = caps.get(src)
        if cap is not None and len(its) > int(cap):
            its = list(its)
            rng.shuffle(its)
            dropped[src] = len(its) - int(cap)
            its = its[: int(cap)]
        out += its
    return out, dropped


def _key(it: RLItem) -> str:
    return json.dumps([it.uid, it.question, it.options, it.answer, list(it.image_paths)], ensure_ascii=False)


def reuse_annotations(items: Sequence[RLItem], previous: Sequence[RLItem]) -> Tuple[List[RLItem], List[RLItem]]:
    """Copy the annotation of identical items from an earlier run: (already annotated, still to annotate)."""
    prev = {_key(it): it.meta for it in previous if "pass_rate" in it.meta}
    done, todo = [], []
    for it in items:
        meta = prev.get(_key(it))
        if meta is None:
            todo.append(it)
            continue
        for k in ANNOTATION_KEYS:
            if k in meta:
                it.meta[k] = meta[k]
        done.append(it)
    return done, todo


def mix_stats(items: Iterable[RLItem]) -> Dict[str, Any]:
    items = list(items)
    multi = sum(it.n_images > 1 for it in items)
    return {"n": len(items), "by_source": dict(Counter(it.source for it in items)),
            "multi_image_share": multi / max(1, len(items))}


def holdout(items: Sequence[RLItem], cfg: Dict[str, Any], seed: int = 0) -> Tuple[List[RLItem], List[RLItem]]:
    """(rest, dev): every item of the held-out datasets (meta["dataset"]) goes to dev, together with every item
    sharing an image with them. cfg: datasets (exact names, e.g. "MSD/Task06_Lung"), omni_fraction (a seeded
    random share of the OmniMedVQA source datasets), msd_case_fraction (a seeded share of the MSD patients of
    every task), max_items (dev size cap). Whole datasets are held out, so dev
    measures transfer to unseen collections, which an image-grouped split of the same datasets does not."""
    names = set(cfg.get("datasets") or [])
    held_cases = set()
    cfrac = float(cfg.get("msd_case_fraction", 0.0))
    if cfrac > 0:                           # unseen patients of every MSD task: same-patient multi-slice dev items
        cases = sorted({(str(it.meta.get("dataset")), str(it.meta.get("case"))) for it in items
                        if it.source == "volumes" and it.meta.get("case")})
        rng_c = random.Random(seed + 2)
        rng_c.shuffle(cases)
        held_cases = set(cases[: max(1, round(cfrac * len(cases)))]) if cases else set()
    frac = float(cfg.get("omni_fraction", 0.0))
    if frac > 0:
        omni = sorted({str(it.meta.get("dataset")) for it in items if it.source == "omnimedvqa"})
        rng = random.Random(seed)
        rng.shuffle(omni)
        names |= set(omni[: max(1, round(frac * len(omni)))])
    if not names and not held_cases:
        return list(items), []

    def held(it: RLItem) -> bool:
        return str(it.meta.get("dataset")) in names or \
            (str(it.meta.get("dataset")), str(it.meta.get("case"))) in held_cases

    dev_images = {p for it in items if held(it) for p in it.image_paths}
    dev = [it for it in items if held(it) or any(p in dev_images for p in it.image_paths)]
    keep_ids = {id(it) for it in dev}
    rest = [it for it in items if id(it) not in keep_ids]
    cap = cfg.get("max_items")
    if cap and len(dev) > int(cap):
        rng = random.Random(seed + 1)
        dev = rng.sample(dev, int(cap))
    for it in dev:
        it.meta["dev_holdout"] = True
    return rest, dev
