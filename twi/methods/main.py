"""Evaluation prompts for the main MedTrace experiments."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from ..backends.base import CallTracker, user
from ..data.sample import Sample
from ..rl.prompt import parse_response, policy_text, render_steps
from ..utils.text import parse_bool, parse_letters, parse_single_letter, strip_think
from .base import Method, Prediction
from .common import final_line, image_parts, official_messages


def _gen_cfg(method: Method, mode: str) -> Dict[str, Any]:
    g = dict(method.bench_cfg.get(mode, {}))
    g.setdefault("temperature", 0.0)
    g.setdefault("max_tokens", 3000 if mode == "cot" else 64)
    return g


def _frames(images: List[Image.Image]) -> List[Tuple[str, Image.Image]]:
    return [(f"Image {i + 1}", im) for i, im in enumerate(images)]


class Direct(Method):
    """Official M3CoTBench direct-answer evaluation."""

    name = "direct"

    def run(self, sample: Sample, tracker: CallTracker) -> Prediction:
        messages, protocol = official_messages(sample, sample.load_images(), self.official, self.name)
        config = _gen_cfg(self, self.name)
        out = tracker.add(self.backend.generate(messages, max_tokens=int(config["max_tokens"]),
                                                temperature=float(config["temperature"])), self.name)
        return Prediction(text=out.text,
                          trace={"protocol": protocol, "finish": (out.finish_reasons or [None])[0]})


class CoT(Direct):
    """Official step-by-step evaluation for M3CoTBench and MedFrameQA."""

    name = "cot"


def _policy_answer(sample: Sample, options: Dict[str, str], parsed: Any, text: str) -> Tuple[Optional[str], str]:
    """Extract the policy answer, with a plain-text fallback for incomplete responses."""
    tag = re.findall(r"<answer>(.*?)</answer>", text, re.S | re.I)
    raw = tag[-1].strip() if tag else ""
    body = strip_think(text) or text
    if sample.qtype == "multiple":
        answer = ", ".join(parse_letters("Answer: " + raw, list(options))) or None if raw else None
        fallback = lambda: ", ".join(parse_letters(body, list(options))) or None  # noqa: E731
    elif options and not sample.options:
        answer = (options.get(parsed.answer) if parsed.answer else parse_bool("Answer: " + raw)) if raw else None
        fallback = lambda: parse_bool(body)  # noqa: E731
    elif options:
        answer = parsed.answer or (parse_single_letter("Answer: " + raw, options) if raw else None)
        fallback = lambda: parse_single_letter(body, options)  # noqa: E731
    else:                                   # short answers: the tag's text is the answer
        answer = raw or None
        fallback = lambda: None  # noqa: E731
    if answer:
        return answer, "tag"
    answer = fallback()
    return answer, ("text" if answer else "none")


class ObsAnswer(Method):
    """Evaluate the structured MedTrace response format."""

    name = "obs_answer"

    def run(self, sample: Sample, tracker: CallTracker) -> Prediction:
        images = sample.load_images()
        options = dict(sample.options) if sample.options else ({"A": "True", "B": "False"} if sample.qtype == "bool"
                                                                 else {})
        multi = sample.qtype == "multiple"
        text = policy_text(sample.question, options, len(images), placeholder=None, multi=multi)
        msgs = [user(*image_parts(_frames(images), label=len(images) > 1), text)]
        g = _gen_cfg(self, "cot")
        out = tracker.add(self.backend.generate(msgs, max_tokens=min(int(g["max_tokens"]), 2048),
                                                temperature=float(g["temperature"]), mode="direct"), "obs_answer")
        parsed = parse_response(out.text, len(images), options or None, multi=multi)
        answer, source = _policy_answer(sample, options, parsed, out.text)
        # the judges read numbered steps (examination type, features, conclusion, analysis), not XML tags
        body = render_steps(parsed) or (strip_think(out.text) or out.text).strip()
        final = final_line(sample, answer) if answer else ""
        return Prediction(text=(body + "\n\n" + final).strip(), answer=answer,
                          trace={"observations": parsed.observations, "format_ok": parsed.format_ok,
                                 "answer_source": source, "raw": out.text})
