"""Run a method over a benchmark with resumable JSONL output."""
from __future__ import annotations

import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from .backends.base import CallTracker
from .data.sample import Sample
from .methods.base import Method
from .utils.io import JsonlWriter, done_ids

_META_EXCLUDE = {"options_list"}


def run_one(method: Method, sample: Sample, model: str, method_name: str, tag: str = "",
            max_attempts: int = 2) -> Dict[str, Any]:
    error, tb = "", ""
    for attempt in range(1, max_attempts + 1):
        tracker = CallTracker()
        t0 = time.perf_counter()
        try:
            pred = method.run(sample.public(), tracker)
            latency = time.perf_counter() - t0
            return {
                "uid": sample.uid,
                "bench": sample.bench,
                "model": model,
                "method": method_name,
                "tag": tag,
                "status": "success",
                "prediction": pred.text,
                "pred_answer": pred.answer,
                "gold": sample.gold.get("answer"),
                "qtype": sample.qtype,
                "meta": {k: v for k, v in sample.meta.items() if k not in _META_EXCLUDE},
                "latency_s": round(latency, 4),
                "usage": tracker.to_dict(),
                "trace": pred.trace,
                "attempts": attempt,
            }
        except Exception as e:  # keep going; the failure is recorded and can be retried with --resume
            error, tb = f"{type(e).__name__}: {e}", traceback.format_exc(limit=8)
    return {"uid": sample.uid, "bench": sample.bench, "model": model, "method": method_name, "tag": tag,
            "status": "failed", "error": error, "traceback": tb, "attempts": max_attempts}


def run_dataset(samples: List[Sample], method: Method, out_path: Path, model: str, method_name: str,
                tag: str = "", concurrency: int = 8, resume: bool = True, progress: bool = True) -> Dict[str, int]:
    out_path = Path(out_path)
    if not resume and out_path.exists():
        out_path.unlink()
    done = done_ids(out_path) if resume else set()
    todo = [s for s in samples if s.uid not in done]
    counts = {"total": len(samples), "skipped": len(samples) - len(todo), "success": 0, "failed": 0}
    bar = _progress(len(todo), f"{model}/{method_name}") if progress else None
    with JsonlWriter(out_path) as writer:
        def record(rec: Dict[str, Any]) -> None:
            writer.write(rec)
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            if bar is not None:
                bar.update(1)

        if concurrency <= 1:
            for s in todo:
                record(run_one(method, s, model, method_name, tag))
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(run_one, method, s, model, method_name, tag) for s in todo]
                for fut in as_completed(futures):
                    record(fut.result())
    if bar is not None:
        bar.close()
    return counts


def _progress(total: int, desc: str) -> Optional[Any]:
    try:
        from tqdm import tqdm

        return tqdm(total=total, desc=desc, dynamic_ncols=True)
    except ImportError:  # pragma: no cover
        return None


def run_path(runs_root: Path, bench: str, model: str, method: str, tag: str = "", seed: Optional[int] = None) -> Path:
    name = method + (f"__{tag}" if tag else "") + (f"__seed{seed}" if seed not in (None, 0) else "")
    return Path(runs_root) / bench / model / f"{name}.jsonl"
