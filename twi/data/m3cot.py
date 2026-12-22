"""M3CoTBench loader (APRIL-AIGC/M3CoTBench: M3CoTBench.xlsx + images/<index>.png).

Options are embedded in the question text (one "A. ..." line per option), as parsed by the official
inference code. Gold CoT steps are the columns modality / feature / key_conclusion / additional_analysis.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from .sample import Sample

_OPTION_START = re.compile(r"^\s*([A-Z])\s*[\.\)]\s*(.*)$")
GOLD_STEP_COLUMNS = ("modality", "feature", "key_conclusion", "additional_analysis")
_TASK_COLUMNS = ("analysis_type", "task", "task_type", "type", "category")


def official_question_type(raw_question: str) -> str:
    """Question type exactly as the official accuracy judge detects it."""
    q = str(raw_question).lower()
    if "select all that apply" in q:
        return "multiple"
    if "select one option" in q:
        return "single"
    if "true or false" in q:
        return "bool"
    return "short"


def _split_inline(options: Dict[str, str]) -> Dict[str, str]:
    """Split 'A. foo  B. bar' that sits on one line into separate options."""
    changed = True
    while changed:
        changed = False
        letters = list(options)
        for i, letter in enumerate(letters):
            nxt = chr(ord(letter) + 1)
            if nxt in options:
                continue
            m = re.search(r"\s+%s\s*[\.\)]\s+" % re.escape(nxt), options[letter])
            if m:
                head, tail = options[letter][: m.start()], options[letter][m.end():]
                rebuilt: Dict[str, str] = {}
                for k in letters[: i + 1]:
                    rebuilt[k] = options[k]
                rebuilt[letter] = head.strip()
                rebuilt[nxt] = tail.strip()
                for k in letters[i + 1:]:
                    rebuilt[k] = options[k]
                options = rebuilt
                changed = True
                break
    return options


def parse_question(raw: str) -> Tuple[str, Dict[str, str]]:
    lines = str(raw).split("\n")
    stem = [lines[0]]
    options: Dict[str, str] = {}
    expected = "A"
    for line in lines[1:]:
        m = _OPTION_START.match(line)
        if m and m.group(1) == expected:
            options[m.group(1)] = m.group(2).strip()
            expected = chr(ord(expected) + 1)
        elif not options:
            stem.append(line)
        elif line.strip():
            last = list(options)[-1]
            options[last] = (options[last] + " " + line.strip()).strip()
    if options:
        options = _split_inline(options)
    return "\n".join(stem).strip(), options


def _find_image(image_dir: Path, index: str) -> Optional[Path]:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = image_dir / f"{index}{ext}"
        if p.exists():
            return p
    return None


def _clean(v) -> Optional[str]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    return s or None


def load_task_types(root: Path, type_xlsx_name: str) -> Dict[str, str]:
    p = root / type_xlsx_name
    if not p.exists():
        return {}
    df = pd.read_excel(p)
    if "index" not in df.columns:
        return {}
    col = next((c for c in _TASK_COLUMNS if c in df.columns), None)
    if col is None:
        return {}
    return {str(int(r["index"])): str(r[col]) for _, r in df.iterrows() if _clean(r[col])}


def load_m3cot(
    root: str,
    xlsx_name: str = "M3CoTBench.xlsx",
    type_xlsx_name: str = "type.xlsx",
    max_image_edge: Optional[int] = 768,
    limit: Optional[int] = None,
    ids: Optional[Sequence[str]] = None,
) -> List[Sample]:
    root_p = Path(root)
    xlsx = root_p / xlsx_name
    if not xlsx.exists():
        raise FileNotFoundError(f"M3CoTBench spreadsheet not found: {xlsx}")
    df = pd.read_excel(xlsx)
    if "question" not in df.columns or "answer" not in df.columns:
        raise ValueError(f"{xlsx} must contain 'question' and 'answer' columns; found {list(df.columns)}")
    task_types = load_task_types(root_p, type_xlsx_name)
    if not task_types:
        warnings.warn("type.xlsx not found or unreadable: task labels come from M3CoTBench.xlsx columns if present")
    image_dir = root_p / "images"
    wanted = set(map(str, ids)) if ids else None

    samples: List[Sample] = []
    for row_no, row in df.iterrows():
        # the official evaluation re-indexes rows as 1..N; the xlsx 'index' column matches this numbering
        index = str(int(row["index"])) if "index" in df.columns and _clean(row["index"]) else str(row_no + 1)
        if str(row_no + 1) != index:
            warnings.warn(f"row {row_no + 1} has index {index}; official scripts use row numbers")
        if wanted is not None and index not in wanted:
            continue
        raw_q = str(row["question"])
        stem, options = parse_question(raw_q)
        if not options:
            options = {c: str(row[c]) for c in "ABCDEFGHIJ" if c in df.columns and _clean(row[c])}
        qtype_off = official_question_type(raw_q)
        qtype = qtype_off
        if qtype == "short" and options:
            qtype = "single"
        task = task_types.get(index)
        if task is None:
            col = next((c for c in _TASK_COLUMNS if c in df.columns and _clean(row[c])), None)
            task = _clean(row[col]) if col else None
        img = _find_image(image_dir, index)
        if img is None:
            warnings.warn(f"image for index {index} not found in {image_dir}; skipping")
            continue
        gold_steps = {c: _clean(row[c]) for c in GOLD_STEP_COLUMNS if c in df.columns}
        samples.append(
            Sample(
                uid=index,
                bench="m3cot",
                question=stem,
                raw_question=raw_q,
                options=options,
                qtype=qtype,
                image_refs=[str(img)],
                meta={"task": task, "qtype_official": qtype_off},
                gold={"answer": _clean(row["answer"]) or "", "steps": gold_steps},
                max_image_edge=max_image_edge,
            )
        )
        if limit and len(samples) >= limit:
            break
    return samples
