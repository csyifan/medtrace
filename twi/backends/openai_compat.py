"""OpenAI-compatible chat backend (vLLM `serve`, OpenAI, Together, Gemini OpenAI-compat, ...)."""
from __future__ import annotations

import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from .base import Backend, ChoiceOutput, GenOutput, ImageCache, Message
from .images import to_data_url

_NON_RETRYABLE = {"BadRequestError", "NotFoundError", "AuthenticationError", "PermissionDeniedError",
                  "UnprocessableEntityError"}


def _strip_token(tok: str) -> str:
    return tok.strip().strip("*()[]{}:.,'\"`#").strip()


class _LabelMatcher:
    """Single capital letters match case-sensitively (so the article 'a' is not option A); words do not."""

    def __init__(self, labels: Sequence[str], aliases: Optional[Dict[str, Sequence[str]]] = None):
        self.exact: Dict[str, str] = {}
        self.ci: Dict[str, str] = {}
        for label in labels:
            self._add(label, label)
        for label, alts in (aliases or {}).items():
            for a in alts:
                self._add(a, label)

    def _add(self, text: str, label: str) -> None:
        s = _strip_token(text)
        if len(s) == 1 and s.isupper():
            self.exact.setdefault(s, label)
        else:
            self.ci.setdefault(s.lower(), label)

    def match(self, token: str) -> Optional[str]:
        s = _strip_token(token)
        if s in self.exact:
            return self.exact[s]
        return self.ci.get(s.lower())


def _entropy_from_top(logprobs: Sequence[float]) -> float:
    if not logprobs:
        return 0.0
    m = max(logprobs)
    ps = [math.exp(lp - m) for lp in logprobs]
    z = sum(ps)
    return -sum((p / z) * math.log(p / z) for p in ps if p > 0)


class OpenAICompatBackend(Backend):
    def __init__(self, cfg: Dict[str, Any], seed: int = 0):
        from openai import OpenAI

        self.cfg = cfg
        self.name = cfg["name"]
        self.model = cfg.get("served_name") or cfg["name"]
        api_key = cfg.get("api_key") or "EMPTY"
        if cfg.get("api_key_env"):
            api_key = os.environ.get(cfg["api_key_env"], "")
            if not api_key:
                raise RuntimeError(f"environment variable {cfg['api_key_env']} is not set for model {self.name}")
        self.client = OpenAI(base_url=cfg["base_url"], api_key=api_key, timeout=cfg.get("timeout", 900),
                             max_retries=0, default_headers=dict(cfg.get("default_headers") or {}))
        self.max_retries = int(cfg.get("max_retries", 5))
        self.supports_logprobs = bool(cfg.get("supports_logprobs", True))
        self.supports_prefill = bool(cfg.get("supports_prefill", True))
        self.supports_n = bool(cfg.get("supports_n", True))
        self.max_top_logprobs = int(cfg.get("max_top_logprobs", 20))
        self.direct_prefix = cfg.get("direct_prefix") or ""
        self.direct_ctk = cfg.get("direct_chat_template_kwargs") or {}
        self.default_ctk = cfg.get("default_chat_template_kwargs") or {}
        self.extra_body = dict(cfg.get("extra_body") or {})
        self.merge_reasoning = bool(cfg.get("merge_reasoning", True))
        self.merge_system_into_user = bool(cfg.get("merge_system_into_user", False))
        self.bbox_format = cfg.get("bbox_format", "norm1000")
        self.image_format = cfg.get("image_format", "PNG")
        self.min_choice_mass = float(cfg.get("min_choice_mass", 0.3))
        self.fallback_samples = int(cfg.get("fallback_samples", 8))
        self.max_tokens_param = cfg.get("max_tokens_param", "max_tokens")
        self.fixed_temperature = cfg.get("fixed_temperature")
        self.seed = seed
        self._rng = random.Random(seed)
        self._cache = ImageCache()

    # ------------------------------------------------------------------ wire format
    def _url(self, img: Image.Image) -> str:
        url = self._cache.get(img)
        if url is None:
            url = to_data_url(img, self.image_format)
            self._cache.put(img, url)
        return url

    def _wire(self, messages: List[Message]) -> List[Dict[str, Any]]:
        out = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                out.append({"role": m["role"], "content": content})
                continue
            if m["role"] != "user":
                out.append({"role": m["role"], "content": "".join(str(p) for p in content
                                                                  if not isinstance(p, Image.Image))})
                continue
            parts = []
            for p in content:
                if isinstance(p, Image.Image):
                    parts.append({"type": "image_url", "image_url": {"url": self._url(p)}})
                else:
                    parts.append({"type": "text", "text": str(p)})
            out.append({"role": "user", "content": parts})
        return out

    @staticmethod
    def _append_instruction(messages: List[Message], text: str) -> List[Message]:
        msgs = list(messages)
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i]["role"] == "user":
                content = msgs[i]["content"]
                content = [content] if isinstance(content, str) else list(content)
                msgs[i] = {"role": "user", "content": content + ["\n" + text]}
                break
        return msgs

    def _prepare(self, messages: List[Message], mode: str) -> Tuple[List[Message], Dict[str, Any]]:
        msgs = list(messages)
        if self.merge_system_into_user:
            sys_text = "\n".join(str(m["content"]) for m in msgs if m["role"] == "system")
            msgs = [m for m in msgs if m["role"] != "system"]
            if sys_text:
                for i, m in enumerate(msgs):
                    if m["role"] == "user":
                        c = m["content"]
                        if isinstance(c, str):
                            msgs[i] = {"role": "user", "content": sys_text + "\n\n" + c}
                        else:
                            msgs[i] = {"role": "user", "content": [sys_text + "\n\n"] + list(c)}
                        break
        prefill: Optional[str] = None
        if msgs and msgs[-1]["role"] == "assistant":
            prefill = str(msgs[-1]["content"])
            msgs = msgs[:-1]
        if mode == "direct" and self.direct_prefix:
            prefill = self.direct_prefix + (prefill or "")
        extra = dict(self.extra_body)
        ctk = self.direct_ctk if mode == "direct" else self.default_ctk
        if ctk:
            extra["chat_template_kwargs"] = ctk
        if prefill:
            if self.supports_prefill:
                msgs = msgs + [{"role": "assistant", "content": prefill}]
                extra["continue_final_message"] = True
                extra["add_generation_prompt"] = False
            else:
                visible = prefill[len(self.direct_prefix):] if prefill.startswith(self.direct_prefix) else prefill
                if visible.strip():
                    msgs = self._append_instruction(msgs, f'Begin your reply with "{visible.strip()}".')
        return msgs, extra

    def _call(self, kwargs: Dict[str, Any]) -> Tuple[Any, float]:
        last: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.perf_counter()
                resp = self.client.chat.completions.create(**kwargs)
                return resp, time.perf_counter() - t0
            except Exception as e:  # network errors, rate limits, server overload
                if type(e).__name__ in _NON_RETRYABLE:
                    raise
                last = e
                time.sleep(min(60.0, 2.0 ** attempt + self._rng.random()))
        raise RuntimeError(f"{self.name}: request failed after {self.max_retries} attempts: {last}")

    def _kwargs(self, msgs: List[Message], extra: Dict[str, Any], max_tokens: int, temperature: float,
                top_p: float, n: int, seed: Optional[int]) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"model": self.model, "messages": self._wire(msgs), self.max_tokens_param: max_tokens,
                              "n": n}
        temp = self.fixed_temperature if self.fixed_temperature is not None else temperature
        if temp is not None:
            kw["temperature"] = temp
        if top_p is not None and top_p < 1.0:
            kw["top_p"] = top_p
        if seed is not None:
            kw["seed"] = seed
        if extra:
            kw["extra_body"] = extra
        return kw

    # ------------------------------------------------------------------ public API
    def generate(self, messages: List[Message], *, max_tokens: int = 512, temperature: float = 0.0,
                 top_p: float = 1.0, n: int = 1, mode: str = "default", entropy_top_k: int = 0,
                 seed: Optional[int] = None) -> GenOutput:
        if n > 1 and not self.supports_n:
            outs = [self.generate(messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p, n=1,
                                  mode=mode, entropy_top_k=entropy_top_k,
                                  seed=None if seed is None else seed + i) for i in range(n)]
            return GenOutput(
                texts=[o.text for o in outs],
                prompt_tokens=sum(o.prompt_tokens for o in outs),
                completion_tokens=sum(o.completion_tokens for o in outs),
                latency_s=sum(o.latency_s for o in outs),
                token_entropies=[e for o in outs for e in (o.token_entropies or [])] or None,
                finish_reasons=[f for o in outs for f in (o.finish_reasons or [])],
            )
        msgs, extra = self._prepare(messages, mode)
        kw = self._kwargs(msgs, extra, max_tokens, temperature, top_p, n,
                          self.seed if seed is None else seed)
        if entropy_top_k and self.supports_logprobs:
            kw["logprobs"] = True
            kw["top_logprobs"] = min(entropy_top_k, self.max_top_logprobs)
        resp, dt = self._call(kw)
        texts, ents, finishes = [], [], []
        for ch in resp.choices:
            content = ch.message.content or ""
            rc = getattr(ch.message, "reasoning_content", None) or getattr(ch.message, "reasoning", None)
            if rc and self.merge_reasoning:
                content = f"<think>\n{rc}\n</think>\n\n{content}"
            texts.append(content)
            finishes.append(ch.finish_reason)
            if entropy_top_k and getattr(ch, "logprobs", None) is not None and ch.logprobs.content:
                ents.append([_entropy_from_top([t.logprob for t in pos.top_logprobs][:entropy_top_k])
                             for pos in ch.logprobs.content])
        usage = getattr(resp, "usage", None)
        return GenOutput(
            texts=texts,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=dt,
            token_entropies=ents or None,
            finish_reasons=finishes,
        )

    def choice_probs(self, messages: List[Message], choices: Sequence[str], *, prefix: str = "Answer:",
                     aliases: Optional[Dict[str, Sequence[str]]] = None) -> ChoiceOutput:
        labels = list(choices)
        matcher = _LabelMatcher(labels, aliases)
        if self.supports_prefill:
            msgs = list(messages) + ([{"role": "assistant", "content": prefix}] if prefix else [])
        else:
            msgs = self._append_instruction(list(messages), f"Reply with only one of: {', '.join(labels)}.")
        ptok = ctok = 0
        lat = 0.0
        if self.supports_logprobs:
            m2, extra = self._prepare(msgs, "direct")
            kw = self._kwargs(m2, extra, 1, 1.0, 1.0, 1, self.seed)
            kw["logprobs"] = True
            kw["top_logprobs"] = self.max_top_logprobs
            resp, dt = self._call(kw)
            lat += dt
            usage = getattr(resp, "usage", None)
            ptok += getattr(usage, "prompt_tokens", 0) or 0
            ctok += getattr(usage, "completion_tokens", 0) or 0
            probs = {l: 0.0 for l in labels}
            ch = resp.choices[0]
            if getattr(ch, "logprobs", None) is not None and ch.logprobs.content:
                for t in ch.logprobs.content[0].top_logprobs:
                    label = matcher.match(t.token)
                    if label is not None:
                        probs[label] += math.exp(t.logprob)
            mass = sum(probs.values())
            if mass >= self.min_choice_mass:
                return ChoiceOutput({k: v / mass for k, v in probs.items()}, mass, "logprobs", ptok, ctok, lat)
        # fallback: sample short answers and count the labels
        out = self.generate(msgs, max_tokens=8, temperature=1.0, n=self.fallback_samples, mode="direct")
        ptok += out.prompt_tokens
        ctok += out.completion_tokens
        lat += out.latency_s
        counts = {l: 0.0 for l in labels}
        for text in out.texts:
            label = _first_label(text, matcher)
            if label is not None:
                counts[label] += 1.0
        hits = sum(counts.values())
        if hits == 0:
            return ChoiceOutput({l: 1.0 / len(labels) for l in labels}, 0.0, "uniform", ptok, ctok, lat)
        z = hits + 0.5 * len(labels)
        return ChoiceOutput({l: (c + 0.5) / z for l, c in counts.items()}, hits / len(out.texts), "sampling",
                            ptok, ctok, lat)


def _first_label(text: str, matcher: _LabelMatcher) -> Optional[str]:
    for tok in re.findall(r"[A-Za-z]+", text or ""):
        label = matcher.match(tok)
        if label is not None:
            return label
    return None
