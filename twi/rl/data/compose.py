"""Synthetic multi-image questions from labelled single-image items of the same source dataset.

which_image : "Which image's answer to <question> is <label>?"   options Image 1 .. Image K
which_images: the same with 1..K-1 matching images; every one of them is the answer (multi-answer, "A, C")
count       : "For how many of the images is the answer <label>?"  options 0 .. K   (aggregation across images)
pair        : exactly two images share a label; "Which two images have the same answer?"  (comparison)
count and pair need the images read and then combined, the cross-image step MedFrameQA asks for; mapping and
which_image(s) can be answered image by image.
mapping     : options are per-image label assignments ("Image 1: glaucoma; Image 2: normal"); distractors swap
              two images' labels or replace one label, which mimics MedFrameQA's compositional options.
Both are verifiable because every image carries its own gold label.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

from .items import RLItem

LETTERS = "ABCDEFGH"


def _groups(items: Sequence[RLItem], question_types: Sequence[str]) -> Dict[tuple, Dict[str, List[RLItem]]]:
    types = {t.lower() for t in question_types}
    g: Dict[tuple, Dict[str, List[RLItem]]] = defaultdict(lambda: defaultdict(list))
    for it in items:
        qt = str(it.meta.get("question_type") or "").lower()
        if it.source != "omnimedvqa" or len(it.image_paths) != 1 or (types and qt not in types):
            continue
        label = str(it.meta.get("label") or it.options.get(it.answer, "")).strip()
        if label:
            g[(it.meta.get("dataset"), qt)][label].append(it)
    return {k: dict(v) for k, v in g.items() if len(v) >= 2}


def _which_image(rng: random.Random, labels: Dict[str, List[RLItem]], k: int, uid: str) -> Optional[RLItem]:
    target = rng.choice(list(labels))
    others = [it for lab, its in labels.items() if lab != target for it in its]
    if len(others) < k - 1:
        return None
    pick = [rng.choice(labels[target])] + rng.sample(others, k - 1)
    rng.shuffle(pick)
    gold_pos = next(i for i, it in enumerate(pick) if str(it.meta.get("label")).strip() == target)
    base_q = pick[0].question.strip()
    q = f'The question "{base_q}" applies to each image. For which image is the answer "{target}"?'
    opts = {LETTERS[i]: f"Image {i + 1}" for i in range(k)}
    return RLItem(uid, "composed", q, opts, LETTERS[gold_pos], [it.image_paths[0] for it in pick],
                  {"template": "which_image", "dataset": pick[0].meta.get("dataset"),
                   "question_type": pick[0].meta.get("question_type"), "parts": [it.uid for it in pick],
                   "frame_labels": [str(it.meta.get("label")).strip() for it in pick],
                   "label_set": sorted(labels), "target_label": target,
                   "modality_gold": pick[0].meta.get("modality")})


def _which_images(rng: random.Random, labels: Dict[str, List[RLItem]], k: int, uid: str) -> Optional[RLItem]:
    """Multi-answer variant: 1..K-1 of the K images carry the target label; the answer is every such image."""
    if k < 2:
        return None
    target = rng.choice(list(labels))
    others = [it for lab, its in labels.items() if lab != target for it in its]
    m = rng.randint(1, k - 1)
    if len(labels[target]) < m or len(others) < k - m:
        return None
    pick = rng.sample(labels[target], m) + rng.sample(others, k - m)
    rng.shuffle(pick)
    if len({it.image_paths[0] for it in pick}) < k:
        return None
    gold = [LETTERS[i] for i, it in enumerate(pick) if str(it.meta.get("label")).strip() == target]
    base_q = pick[0].question.strip()
    q = (f'The question "{base_q}" applies to each image. For which images is the answer "{target}"? '
         "Select all that apply.")
    opts = {LETTERS[i]: f"Image {i + 1}" for i in range(k)}
    return RLItem(uid, "composed", q, opts, ", ".join(gold), [it.image_paths[0] for it in pick],
                  {"template": "which_images", "answer_type": "multiple", "dataset": pick[0].meta.get("dataset"),
                   "question_type": pick[0].meta.get("question_type"), "parts": [it.uid for it in pick],
                   "frame_labels": [str(it.meta.get("label")).strip() for it in pick],
                   "label_set": sorted(labels), "target_label": target,
                   "modality_gold": pick[0].meta.get("modality")})


def _count(rng: random.Random, labels: Dict[str, List[RLItem]], k: int, uid: str) -> Optional[RLItem]:
    """Aggregation across images: how many of the K images carry the target label (0..K)."""
    target = rng.choice(list(labels))
    others = [it for lab, its in labels.items() if lab != target for it in its]
    m = rng.randint(0, k)
    if len(labels[target]) < m or len(others) < k - m:
        return None
    pick = rng.sample(labels[target], m) + rng.sample(others, k - m)
    rng.shuffle(pick)
    if len({it.image_paths[0] for it in pick}) < k:
        return None
    opts = {LETTERS[i]: str(i) for i in range(k + 1)}
    base_q = pick[0].question.strip()
    q = f'The question "{base_q}" applies to each image. For how many of the images is the answer "{target}"?'
    return RLItem(uid, "composed", q, opts, LETTERS[m], [it.image_paths[0] for it in pick],
                  {"template": "count", "dataset": pick[0].meta.get("dataset"),
                   "question_type": pick[0].meta.get("question_type"), "parts": [it.uid for it in pick],
                   "frame_labels": [str(it.meta.get("label")).strip() for it in pick],
                   "label_set": sorted(labels), "target_label": target,
                   "modality_gold": pick[0].meta.get("modality")})


def _pair(rng: random.Random, labels: Dict[str, List[RLItem]], k: int, uid: str) -> Optional[RLItem]:
    """Comparison across images: exactly two of the K images share a label; which two?"""
    k = max(3, min(k, 4))
    names = list(labels)
    if len(names) < k - 1:
        return None
    chosen = rng.sample(names, k - 1)               # k-1 distinct labels; the first appears twice
    if len(labels[chosen[0]]) < 2:
        return None
    pick = rng.sample(labels[chosen[0]], 2) + [rng.choice(labels[c]) for c in chosen[1:]]
    rng.shuffle(pick)
    if len({it.image_paths[0] for it in pick}) < k:
        return None
    lab = [str(it.meta.get("label")).strip() for it in pick]
    pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
    gold = next(pq for pq in pairs if lab[pq[0]] == lab[pq[1]])
    opts = {LETTERS[n]: f"Images {i + 1} and {j + 1}" for n, (i, j) in enumerate(pairs)}
    base_q = pick[0].question.strip()
    q = f'The question "{base_q}" applies to each image. Which two images have the same answer?'
    return RLItem(uid, "composed", q, opts, LETTERS[pairs.index(gold)], [it.image_paths[0] for it in pick],
                  {"template": "pair", "dataset": pick[0].meta.get("dataset"),
                   "question_type": pick[0].meta.get("question_type"), "parts": [it.uid for it in pick],
                   "frame_labels": lab, "label_set": sorted(labels), "modality_gold": pick[0].meta.get("modality")})


def _render(assign: Sequence[str]) -> str:
    return "; ".join(f"Image {i + 1}: {lab}" for i, lab in enumerate(assign))


def _mapping(rng: random.Random, labels: Dict[str, List[RLItem]], k: int, uid: str, n_options: int = 5
             ) -> Optional[RLItem]:
    names = list(labels)
    chosen = [rng.choice(names) for _ in range(k)]
    if len(set(chosen)) < 2:
        chosen[rng.randrange(k)] = rng.choice([n for n in names if n != chosen[0]])
    pick = [rng.choice(labels[lab]) for lab in chosen]
    if len({it.image_paths[0] for it in pick}) < k:
        return None
    gold = tuple(chosen)
    cands = set()
    for _ in range(50):
        a = list(gold)
        if rng.random() < 0.5:
            i, j = rng.sample(range(k), 2)
            a[i], a[j] = a[j], a[i]
        else:
            i = rng.randrange(k)
            a[i] = rng.choice([n for n in names if n != a[i]])
        if tuple(a) != gold:
            cands.add(tuple(a))
        if len(cands) >= n_options - 1:
            break
    if len(cands) < 2:
        return None
    options = [gold] + rng.sample(sorted(cands), min(n_options - 1, len(cands)))
    rng.shuffle(options)
    opts = {LETTERS[i]: _render(o) for i, o in enumerate(options)}
    gold_letter = LETTERS[options.index(gold)]
    base_q = pick[0].question.strip()
    q = f'Answer the question "{base_q}" for each image. Which option is correct for all images?'
    return RLItem(uid, "composed", q, opts, gold_letter, [it.image_paths[0] for it in pick],
                  {"template": "mapping", "dataset": pick[0].meta.get("dataset"),
                   "question_type": pick[0].meta.get("question_type"), "parts": [it.uid for it in pick],
                   "frame_labels": list(gold), "label_set": sorted(names),
                   "option_labels": {LETTERS[i]: list(o) for i, o in enumerate(options)},
                   "modality_gold": pick[0].meta.get("modality")})


def compose(items: Sequence[RLItem], cfg: Dict[str, Any]) -> List[RLItem]:
    rng = random.Random(int(cfg.get("seed", 0)))
    groups = _groups(items, cfg.get("question_types", []))
    if not groups:
        return []
    keys = sorted(groups, key=str)
    weights = [sum(len(v) for v in groups[k].values()) for k in keys]
    templates = list(cfg.get("templates", ["which_image", "mapping"]))
    lo, hi = int(cfg.get("min_images", 2)), int(cfg.get("max_images", 5))
    out: List[RLItem] = []
    attempts = 0
    while len(out) < int(cfg.get("n_items", 0)) and attempts < 20 * int(cfg.get("n_items", 0)) + 100:
        attempts += 1
        key = rng.choices(keys, weights=weights)[0]
        t = rng.choice(templates)
        k = rng.randint(lo, min(hi, 3) if t == "mapping" else hi)
        uid = f"compose_{len(out)}"
        make = {"which_image": _which_image, "which_images": _which_images, "count": _count,
                "pair": _pair}.get(t, _mapping)
        item = make(rng, groups[key], k, uid)
        if item is not None:
            out.append(item)
    return out
