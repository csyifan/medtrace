"""Text parsing helpers: JSON extraction, answer extraction, normalization."""
from __future__ import annotations

import json
import re
import string
from typing import Any, Dict, List, Optional, Sequence

LETTERS = string.ascii_uppercase

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    """Remove reasoning blocks; if only a closing tag exists, keep what follows it."""
    if not text:
        return ""
    out = _THINK_BLOCK.sub("", text)
    if "</think>" in out:
        out = out.rsplit("</think>", 1)[1]
    return out.strip()


def _json_loads(s: str) -> Optional[Any]:
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        from json_repair import repair_json

        fixed = repair_json(s)
        return json.loads(fixed) if isinstance(fixed, str) else fixed
    except Exception:
        return None


def extract_json(text: str, kind: str = "object") -> Optional[Any]:
    """Parse the first balanced JSON object (kind='object') or array (kind='array') found in text."""
    if not text:
        return None
    t = strip_think(text) or text
    t = re.sub(r"```(?:json)?", "", t)
    open_ch, close_ch = ("{", "}") if kind == "object" else ("[", "]")
    start = t.find(open_ch)
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            c = t[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    parsed = _json_loads(t[start : i + 1])
                    if parsed is not None:
                        return parsed
                    break
        start = t.find(open_ch, start + 1)
    if open_ch in t:
        return _json_loads(t[t.find(open_ch) :])
    return None


def normalize_answer(s: Any) -> str:
    s = str(s or "").lower().strip()
    s = s.replace("’", "'")
    s = re.sub(r"[%s]" % re.escape(string.punctuation.replace("+", "").replace("-", "")), " ", s)
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_ANSWER_MARKERS = ("final answer", "answer")


def _tail_after_marker(text: str) -> str:
    low = text.lower()
    best = -1
    best_len = 0
    for m in _ANSWER_MARKERS:
        pos = low.rfind(m)
        if pos > best:
            best, best_len = pos, len(m)
    if best == -1:
        return text
    return text[best + best_len :]


def parse_letters(text: str, valid: Sequence[str]) -> List[str]:
    """Option letters stated in the final answer part of a response (for multi-select)."""
    body = strip_think(text) or text
    tail = _tail_after_marker(body)
    boxed = re.findall(r"boxed\{([^}]*)\}", body)
    if boxed:
        tail = boxed[-1]
    found = []
    for m in re.finditer(r"(?<![A-Za-z])([A-Z])(?![a-z])", tail):
        letter = m.group(1)
        if letter in valid and letter not in found:
            found.append(letter)
    return found


def parse_single_letter(text: str, options: Dict[str, str]) -> Optional[str]:
    """The single option letter a response commits to, or None."""
    valid = list(options)
    body = strip_think(text) or text
    boxed = [b for b in re.findall(r"boxed\{\s*([A-Z])\s*\}", body) if b in valid]
    if boxed:
        return boxed[-1]
    tail = _tail_after_marker(body)
    m = re.search(r"(?<![A-Za-z])\(?([A-Z])\)?(?![a-z])", tail)
    if m and m.group(1) in valid:
        return m.group(1)
    # content match: the option text that appears last in the response
    low = body.lower()
    best, best_pos = None, -1
    for letter, opt in options.items():
        pos = low.rfind(str(opt).lower())
        if opt and pos > best_pos:
            best, best_pos = letter, pos
    if best is not None:
        return best
    stripped = body.strip().strip(".:)(*")
    return stripped if stripped in valid else None


def parse_bool(text: str) -> Optional[str]:
    tail = normalize_answer(_tail_after_marker(strip_think(text) or text))
    for word in tail.split():
        if word in ("true", "yes", "correct"):
            return "True"
        if word in ("false", "no", "incorrect"):
            return "False"
    return None


def parse_final_text(text: str) -> str:
    body = strip_think(text) or text
    tail = _tail_after_marker(body).strip().lstrip(":*# ").strip()
    first = tail.split("\n")[0].strip()
    return first or body.strip().split("\n")[-1].strip()


def option_key(answer: Any, options: Dict[str, str]) -> Optional[str]:
    """Map an answer such as "C", "C.", "(C)", "True." or the option text to its option key."""
    a = str(answer or "").strip()
    m = re.match(r"^\(?([A-Z])\)?(?:[.):]|\s|$)", a)
    if m and m.group(1) in options:
        return m.group(1)
    low = a.lower().strip(" .")
    hits = [k for k, v in options.items() if str(v).lower().strip(" .") == low]
    return hits[0] if len(hits) == 1 else None


def option_block(options: Dict[str, str]) -> str:
    return "\n".join(f"{k}. {v}" for k, v in options.items())


def letters_for(n: int) -> List[str]:
    if n > len(LETTERS):
        raise ValueError(f"too many options: {n}")
    return list(LETTERS[:n])
