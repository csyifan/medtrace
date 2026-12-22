"""Multiple-choice prompt formatting for backend checks."""
from __future__ import annotations

from typing import Dict, List, Sequence

def mcq(question: str, options: Sequence[str], letters: Sequence[str], header: str = "") -> str:
    lines = [header] if header else []
    lines.append(f"Question: {question.strip()}")
    lines.append("Options:")
    lines += [f"{l}. {o}" for l, o in zip(letters, options)]
    lines.append("Answer with the option letter only.")
    return "\n".join(lines)
