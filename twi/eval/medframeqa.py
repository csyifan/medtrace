"""MedFrameQA scoring: official answer parser, accuracy and the paper's breakdowns."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..utils.io import dedup_latest, read_jsonl
from ..utils.text import parse_single_letter
from .stats import bootstrap_ci


def score_records(records: List[Dict[str, Any]], official: Optional[Any], options_by_uid: Dict[str, List[str]]
                  ) -> Dict[str, bool]:
    """uid -> correct. Failed records count as wrong (the item has no parsable answer)."""
    out: Dict[str, bool] = {}
    for r in dedup_latest(records):
        uid = r["uid"]
        opts = options_by_uid.get(uid) or []
        if r.get("status") != "success":
            out[uid] = False
            continue
        text = r.get("prediction") or ""
        if official is not None:
            pred = official.parse(text, opts, uid)
        else:
            pred = parse_single_letter(text, {chr(65 + i): o for i, o in enumerate(opts)}) or ""
        r["parsed"] = pred
        out[uid] = bool(pred) and pred == str(r.get("gold", "")).strip()
    return out


def breakdown(correct: Dict[str, bool], meta: Dict[str, Dict[str, Any]], key: str) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[bool]] = defaultdict(list)
    for uid, ok in correct.items():
        groups[str(meta.get(uid, {}).get(key, "unknown"))].append(ok)
    return {g: {"acc": float(np.mean(v)) * 100, "n": len(v)} for g, v in sorted(groups.items())}


def evaluate_run(path: Path, official: Optional[Any], samples_meta: Dict[str, Dict[str, Any]],
                 options_by_uid: Dict[str, List[str]]) -> Dict[str, Any]:
    records = read_jsonl(path)
    correct = score_records(records, official, options_by_uid)
    # items that never produced a record are counted as wrong against the full benchmark
    missing = [u for u in samples_meta if u not in correct]
    for u in missing:
        correct[u] = False
    vals = [float(correct[u]) for u in samples_meta]
    by_frames = breakdown(correct, samples_meta, "n_frames")
    frame_accs = [v["acc"] for v in by_frames.values()]
    ok = [r for r in dedup_latest(records) if r.get("status") == "success"]
    res: Dict[str, Any] = {
        "run": str(path),
        "parser": "official" if official is not None else "local",
        "n": len(vals),
        "n_missing_or_failed": len(missing) + sum(1 for r in dedup_latest(records) if r.get("status") != "success"),
        # over all benchmark items (missing/failed = wrong)
        "accuracy": float(np.mean(vals)) * 100 if vals else None,
        "ci95": [x * 100 for x in bootstrap_ci(vals)],
        # the official script divides by the number of answered items instead
        "accuracy_answered": (float(np.mean([correct[r["uid"]] for r in ok])) * 100 if ok else None),
        "by_system": breakdown(correct, samples_meta, "system"),
        "by_organ": breakdown(correct, samples_meta, "organ"),
        "by_modality": breakdown(correct, samples_meta, "modality"),
        "by_frame_count": by_frames,
        "frame_count_sd": float(np.std(frame_accs)) if frame_accs else None,
        "cost": {
            "mean_latency_s": float(np.mean([r["latency_s"] for r in ok])) if ok else None,
            "total_latency_s": float(np.sum([r["latency_s"] for r in ok])) if ok else None,
            "mean_calls": float(np.mean([r["usage"]["calls"] for r in ok])) if ok else None,
            "mean_completion_tokens": float(np.mean([r["usage"]["completion_tokens"] for r in ok])) if ok else None,
        },
    }
    return res
