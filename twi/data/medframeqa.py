"""MedFrameQA loader.

Supports the HuggingFace release (SuhaoYu1020/MedFrameQA, parquet with image_1..image_5 columns) and
the JSON layout used by the official eval script (question_id, question, options, correct_answer, image_path).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from .sample import Sample

_PUBLIC_META = ("system", "organ", "keyword", "modality", "video_id")


def _image_ref(cell: Any, root: Path) -> Optional[Any]:
    if cell is None:
        return None
    if isinstance(cell, float) and pd.isna(cell):
        return None
    if isinstance(cell, dict):
        if cell.get("bytes"):
            return cell["bytes"]
        if cell.get("path"):
            return _resolve(cell["path"], root)
        return None
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    if isinstance(cell, str):
        return _resolve(cell, root)
    return None


def _resolve(path: str, root: Path) -> Optional[str]:
    p = Path(path)
    for cand in (p, root / p, root / "images" / p.name):
        if cand.exists():
            return str(cand)
    return None


def _as_list(v: Any) -> List[Any]:
    if v is None:
        return []
    if isinstance(v, (str, bytes)):
        return [v]
    if isinstance(v, (list, tuple)):
        return list(v)
    try:
        return list(v)  # numpy arrays from parquet
    except TypeError:
        return [v]


def _rows_from_parquet(root: Path) -> List[Dict[str, Any]]:
    files = sorted(root.rglob("*.parquet"))
    if not files:
        return []
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True).to_dict(orient="records")


def _rows_from_json(root: Path) -> List[Dict[str, Any]]:
    for f in sorted(list(root.rglob("*.json")) + list(root.rglob("*.jsonl"))):
        try:
            if f.suffix == ".jsonl":
                rows = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
            else:
                rows = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "question_id" in rows[0]:
            return rows
    return []


def load_medframeqa_index(root: str) -> Dict[str, Dict[str, Any]]:
    """uid -> public metadata, options and gold answer, without reading the image columns."""
    root_p = Path(root)
    files = sorted(root_p.rglob("*.parquet"))
    if files:
        cols = ["question_id", "question", "options", "correct_answer", "reasoning_chain", *_PUBLIC_META,
                "image_url"]
        rows = []
        for f in files:
            import pyarrow.parquet as pq

            have = set(pq.read_schema(f).names)
            rows += pd.read_parquet(f, columns=[c for c in cols if c in have]).to_dict(orient="records")
    else:
        rows = _rows_from_json(root_p)
    index = {}
    for r in rows:
        frames = _as_list(r.get("image_url")) or _as_list(r.get("image_path"))
        meta = {k: r.get(k) for k in _PUBLIC_META if r.get(k) is not None}
        meta["n_frames"] = len(frames)
        index[str(r["question_id"])] = {"meta": meta, "options_list": [str(o) for o in _as_list(r.get("options"))],
                                        "answer": str(r.get("correct_answer", "")).strip(),
                                        "question": r.get("question"), "reasoning_chain": r.get("reasoning_chain")}
    return index


def load_medframeqa(
    root: str,
    max_image_edge: Optional[int] = None,
    limit: Optional[int] = None,
    ids: Optional[Sequence[str]] = None,
) -> List[Sample]:
    root_p = Path(root)
    rows = _rows_from_parquet(root_p) or _rows_from_json(root_p)
    if not rows:
        raise FileNotFoundError(f"no MedFrameQA parquet/json found under {root_p}")
    wanted = set(map(str, ids)) if ids else None
    samples: List[Sample] = []
    for row in rows:
        qid = str(row["question_id"])
        if wanted is not None and qid not in wanted:
            continue
        refs: List[Any] = []
        for k in range(1, 6):
            ref = _image_ref(row.get(f"image_{k}"), root_p)
            if ref is not None:
                refs.append(ref)
        if not refs:
            for p in _as_list(row.get("image_path")) or _as_list(row.get("image_url")):
                ref = _image_ref(p, root_p)
                if ref is not None:
                    refs.append(ref)
        if not refs:
            warnings.warn(f"{qid}: no frames found; skipping")
            continue
        opts = [str(o) for o in _as_list(row.get("options"))]
        options = {chr(65 + i): o for i, o in enumerate(opts)}
        meta = {k: row.get(k) for k in _PUBLIC_META if row.get(k) is not None}
        meta["n_frames"] = len(refs)
        meta["options_list"] = opts
        samples.append(
            Sample(
                uid=qid,
                bench="medframeqa",
                question=str(row["question"]),
                raw_question=str(row["question"]),
                options=options,
                qtype="single",
                image_refs=refs,
                meta=meta,
                gold={
                    "answer": str(row.get("correct_answer", "")).strip(),
                    "reasoning_chain": row.get("reasoning_chain"),
                },
                max_image_edge=max_image_edge,
            )
        )
        if limit and len(samples) >= limit:
            break
    return samples
