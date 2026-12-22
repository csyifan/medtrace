"""Estimate pass rates and step-reward variation for MedTrace difficulty filtering."""
from __future__ import annotations

import itertools
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ...backends.base import Backend, user
from ...data.sample import load_image
from ...methods.common import image_parts
from ...utils.text import parse_single_letter
from ..prompt import parse_response, policy_text
from ..reward import _same_answer
from .items import RLItem


def _multi(item: RLItem) -> bool:
    return item.meta.get("answer_type") == "multiple"


def _answer(text: str, item: RLItem) -> Optional[str]:
    p = parse_response(text, item.n_images, item.options, multi=_multi(item))
    return p.answer or (None if _multi(item) else parse_single_letter(text, item.options))


def annotate_one(backend: Backend, item: RLItem, k: int) -> RLItem:
    images = [load_image(p) for p in item.image_paths]
    parts = image_parts([(f"Image {i + 1}", im) for i, im in enumerate(images)], label=len(images) > 1)
    msgs = [user(*parts, policy_text(item.question, item.options, len(images), placeholder=None,
                                     multi=_multi(item)))]
    out = backend.generate(msgs, max_tokens=768, temperature=1.0, n=k, mode="direct")
    answers = [_answer(t, item) for t in out.texts]
    item.meta["pass_rate"] = float(np.mean([a is not None and _same_answer(a, item.answer) for a in answers]))
    item.meta["format_rate"] = float(np.mean([parse_response(t, item.n_images, item.options,
                                                             multi=_multi(item)).format_ok for t in out.texts]))
    item.meta["step_spread"] = step_spread(item, out.texts)
    return item


def step_spread(item: RLItem, texts: Sequence[str]) -> float:
    """Std over the sampled answers of the step part of the reward (deterministic matching, no judge)."""
    from ..reward import RewardConfig, score_detailed
    from .export import extra_info

    cfg = RewardConfig(w_idx=0.0)
    recs, _ = score_detailed(texts, [item.answer] * len(texts), [extra_info(item)] * len(texts), cfg)
    return float(np.std([r["score"] - r["acc"] - r["format"] * cfg.w_format for r in recs]))


def annotate(items: Sequence[RLItem], backends: Sequence[Backend], k: int = 8,
             workers: int = 64) -> List[RLItem]:
    rr = itertools.cycle(range(len(backends)))
    lock = threading.Lock()

    def one(it: RLItem) -> Optional[RLItem]:
        with lock:
            b = backends[next(rr)]
        try:
            return annotate_one(b, it, k)
        except Exception as e:
            print(f"[annotate] {it.uid}: {type(e).__name__}: {e}")
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return [r for r in pool.map(one, items) if r is not None]


def keep(item: RLItem, mode: str, band: Tuple[float, float], step_signal: bool = True) -> bool:
    """Pass rate inside the band, or (step_signal) outside it while the step terms still vary."""
    lo, hi = band
    if mode == "rollout":
        if lo <= item.meta.get("pass_rate", -1.0) <= hi:
            return True
        return step_signal and item.meta.get("step_spread", 0.0) > 1e-9
    return True
