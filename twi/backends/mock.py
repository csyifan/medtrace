"""Deterministic offline backend for tests and dry runs (no server needed)."""
from __future__ import annotations

import hashlib
import random
from typing import Any, Callable, Dict, List, Optional, Sequence

from PIL import Image

from .base import Backend, ChoiceOutput, GenOutput, Message


def last_user_text(messages: List[Message]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            c = m["content"]
            if isinstance(c, str):
                return c
            return "\n".join(str(p) for p in c if not isinstance(p, Image.Image))
    return ""


def count_images(messages: List[Message]) -> int:
    n = 0
    for m in messages:
        if isinstance(m["content"], list):
            n += sum(isinstance(p, Image.Image) for p in m["content"])
    return n


def _default_gen(messages: List[Message], kw: Dict[str, Any]) -> str:
    text = last_user_text(messages)
    if "<modality>" in text and "<obs img=" in text:
        observations = [f"<obs img={k}>Synthetic image {k}.</obs>"
                        for k in range(1, max(1, count_images(messages)) + 1)]
        return "\n".join(["<modality>synthetic</modality>", *observations,
                          "<conclusion>synthetic test fixture</conclusion>", "<answer>A</answer>"])
    return "1. Examination type: X-ray\n2. Key image features: a bright lesion.\n3. Key conclusion: lesion.\nAnswer: A"


def _default_choice(messages: List[Message], choices: Sequence[str]) -> Dict[str, float]:
    seed = int(hashlib.md5((last_user_text(messages) + "|".join(choices)).encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    w = [rng.random() + 0.05 for _ in choices]
    z = sum(w)
    return {c: x / z for c, x in zip(choices, w)}


class MockBackend(Backend):
    def __init__(self, name: str = "mock", gen_fn: Optional[Callable] = None, choice_fn: Optional[Callable] = None,
                 bbox_format: str = "norm1000"):
        self.name = name
        self.gen_fn = gen_fn or _default_gen
        self.choice_fn = choice_fn or _default_choice
        self.bbox_format = bbox_format
        self.log: List[Dict[str, Any]] = []

    def generate(self, messages: List[Message], *, max_tokens: int = 512, temperature: float = 0.0,
                 top_p: float = 1.0, n: int = 1, mode: str = "default", entropy_top_k: int = 0,
                 seed: Optional[int] = None) -> GenOutput:
        kw = {"max_tokens": max_tokens, "temperature": temperature, "mode": mode, "n": n}
        texts = [self.gen_fn(messages, kw) for _ in range(n)]
        self.log.append({"kind": "generate", "text": last_user_text(messages), "mode": mode,
                         "images": count_images(messages)})
        ents = [[0.5 + 0.1 * (i % 3) for i in range(max(1, len(t.split())))] for t in texts] if entropy_top_k else None
        return GenOutput(texts=texts, prompt_tokens=100, completion_tokens=sum(len(t.split()) for t in texts),
                         latency_s=0.001, token_entropies=ents)

    def choice_probs(self, messages: List[Message], choices: Sequence[str], *, prefix: str = "Answer:",
                     aliases: Optional[Dict[str, Sequence[str]]] = None) -> ChoiceOutput:
        probs = self.choice_fn(messages, list(choices))
        self.log.append({"kind": "choice", "text": last_user_text(messages), "choices": list(choices),
                         "images": count_images(messages)})
        return ChoiceOutput(probs=probs, mass=1.0, method="mock", prompt_tokens=100, completion_tokens=1,
                            latency_s=0.001)
