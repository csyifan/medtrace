"""Policy output format, aligned with the four reasoning steps M3CoTBench annotates
(examination type -> key image features -> key conclusion -> additional analysis):

  <modality>axial CT</modality>
  <obs img=1>hypodense lesion in the right hepatic lobe</obs>
  <obs img=2>no focal lesion at this level</obs>
  <conclusion>hepatocellular carcinoma</conclusion>
  <analysis>...only if the question needs medical knowledge...</analysis>
  <answer>A</answer>
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..utils.text import strip_think

def _structure(n_images: int) -> str:
    """Format block with concrete per-image indices (never the literal placeholder K).

    The model copies the prompt's template verbatim when the reward does not depend on a valid index
    (single-image sources have no per-frame truth); listing img=1..N removes that failure mode.
    """
    n = max(1, int(n_images))
    obs = "\n".join(f"<obs img={i}>the key finding in image {i}</obs>" for i in range(1, n + 1))
    if n > 1:
        obs += "\n(one line for every image)"
    return (
        "Answer in this structure:\n"
        "<modality>the imaging modality or examination type</modality>\n"
        f"{obs}\n"
        "<conclusion>the diagnosis or key conclusion drawn from the images</conclusion>\n"
        "<analysis>the medical reasoning from the conclusion to the answer; omit it if not needed</analysis>\n"
    )


def _instruction(n_images: int, multi: bool = False) -> str:
    # multi-answer questions: without this the single-LETTER format pushes the policy to always give one letter
    answer = ("<answer>LETTERS</answer> with every correct letter, comma-separated (one or more)" if multi
              else "<answer>LETTER</answer>")
    return _structure(n_images) + answer + "\nDescribe only what you can actually see."
_OBS = re.compile(r"<obs\s+img\s*=\s*[\"']?(\d+)[\"']?\s*>(.*?)</obs>", re.S | re.I)
_TAG = {name: re.compile(rf"<{name}>(.*?)</{name}>", re.S | re.I)
        for name in ("answer", "modality", "conclusion", "analysis")}


def policy_text(question: str, options: Dict[str, str], n_images: int, placeholder: Optional[str] = "<image>",
                multi: bool = False) -> str:
    """Compose the structured reading prompt used for training and inference."""
    lines = []
    if placeholder is not None:
        if n_images == 1:
            lines.append(placeholder)
        else:
            lines.extend(f"Image {i + 1}: {placeholder}" for i in range(1, n_images + 1))
    lines.append(f"Question: {question.strip()}")
    if options:
        lines.append("Options:")
        lines.extend(f"{key}. {value}" for key, value in options.items())
        lines.append(_instruction(n_images, multi))
    else:
        lines.append(_structure(n_images) + "<answer>short answer</answer>\nDescribe only what you can actually see.")
    return "\n".join(lines)


@dataclass
class Parsed:
    answer: Optional[str]
    observations: List[Tuple[int, str]] = field(default_factory=list)
    format_ok: bool = False
    bad_image_refs: int = 0
    modality: Optional[str] = None
    conclusion: Optional[str] = None
    analysis: Optional[str] = None
    raw_answer: Optional[str] = None


def _last(name: str, body: str) -> Optional[str]:
    found = _TAG[name].findall(body)
    text = " ".join(found[-1].split()) if found else ""
    return text or None


def answer_letters(raw: str, options: Dict[str, str]) -> Optional[str]:
    """Every option letter named in a multi-answer reply, normalised to "A, C"; None if none."""
    found = sorted({x for x in re.findall(r"(?<![A-Za-z])([A-Z])(?![A-Za-z])", raw or "") if x in options})
    return ", ".join(found) if found else None


def parse_response(text: str, n_images: int, options: Optional[Dict[str, str]] = None, multi: bool = False) -> Parsed:
    body = strip_think(text or "") or (text or "")
    raw = _last("answer", body)
    answer: Optional[str] = None
    if raw is not None:
        if options and multi:
            answer = answer_letters(raw, options)
        elif options:
            m = re.match(r"^\(?([A-Z])\)?(?:[\.\):]|\s|$)", raw)
            if m and m.group(1) in options:
                answer = m.group(1)
            else:
                low = raw.lower().strip(" .")
                hits = [k for k, v in options.items() if str(v).lower().strip(" .") == low]
                answer = hits[0] if len(hits) == 1 else None
        else:
            answer = raw
    obs: List[Tuple[int, str]] = []
    bad = 0
    for idx, claim in _OBS.findall(body):
        k = int(idx)
        claim = " ".join(claim.split())
        if not claim:
            continue
        if 1 <= k <= max(1, n_images):
            obs.append((k, claim))
        else:
            bad += 1
    return Parsed(answer=answer, observations=obs, format_ok=answer is not None and bad == 0, bad_image_refs=bad,
                  modality=_last("modality", body), conclusion=_last("conclusion", body),
                  analysis=_last("analysis", body), raw_answer=raw)


def render_steps(p: Parsed) -> str:
    """Plain numbered steps (what the M3CoTBench judges read) from a parsed structured response."""
    lines = []
    if p.modality:
        lines.append(f"1. Examination type: {p.modality}")
    if p.observations:
        feats = "; ".join(f"Image {k}: {c}" if len({kk for kk, _ in p.observations}) > 1 else c
                          for k, c in p.observations)
        lines.append(f"2. Key image features: {feats}")
    if p.conclusion:
        lines.append(f"3. Key conclusion: {p.conclusion}")
    if p.analysis:
        lines.append(f"4. Additional analysis: {p.analysis}")
    return "\n".join(lines)
