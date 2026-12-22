"""Shared benchmark prompts and structured answer rendering."""
from __future__ import annotations

from typing import Any, List, Sequence, Tuple

from PIL import Image

from ..backends.base import Message, system, user
from ..data.sample import Sample
from ..prompts.official import official_m3cot_options


FALLBACK_M3COT_COT = ("\nPlease reason step by step, include all intermediate reasoning, "
                      "and provide the final answer at the end.")
FALLBACK_M3COT_DIRECT = "\nPlease provide only the final answer."
FALLBACK_MFQA_SYSTEM = ("Answer the multiple-choice question about the images. Think step by step. "
                        "The last line of your response must be 'Answer: $LETTER'.")


def _m3cot_text(sample: Sample, official: Any, mode: str) -> Tuple[str, str]:
    if official is not None:
        return (official.cot_prompt(sample.raw_question) if mode == "cot"
                else official.direct_prompt(sample.raw_question)), "official"
    opts = official_m3cot_options(sample.raw_question)
    text = sample.raw_question.strip()
    if opts:
        text += "\n" + "\n".join(f"{k}. {v}" for k, v in opts.items())
    return text + (FALLBACK_M3COT_COT if mode == "cot" else FALLBACK_M3COT_DIRECT), "fallback"


def official_messages(sample: Sample, images: List[Image.Image], official: Any, mode: str) -> Tuple[List[Message], str]:
    """Messages of the official CoT / direct protocol. mode: cot | direct."""
    if sample.bench == "m3cot":
        text, proto = _m3cot_text(sample, official, mode)
        return [user(*images, text)], proto
    opts = sample.meta.get("options_list") or list(sample.options.values())
    if official is not None:
        sys_prompt = official.system_prompt(str(sample.meta.get("keyword", "")))
        text = official.user_prompt(sample.question, opts)
        proto = "official"
    else:
        sys_prompt = FALLBACK_MFQA_SYSTEM
        text = f"Question:{sample.question} \n\nOptions:\n{[f'{chr(65 + i)}. {o}' for i, o in enumerate(opts)]}\n"
        proto = "fallback"
    return [system(sys_prompt), user(text, *images)], proto


def image_parts(frames: Sequence[Tuple[str, Image.Image]], label: bool) -> List[Any]:
    parts: List[Any] = []
    for name, img in frames:
        if label:
            parts.append(f"{name}:")
        parts.append(img)
    return parts


def final_line(sample: Sample, answer: str) -> str:
    """The closing line every method writes, in the form each benchmark parser expects."""
    if sample.bench == "medframeqa":
        return f"Answer: {answer}"
    if sample.qtype == "multiple":
        return f"Final answer: {answer}"
    if sample.options and answer in sample.options:
        return f"Final answer: {answer}. {sample.options[answer]}"
    return f"Final answer: {answer}"
