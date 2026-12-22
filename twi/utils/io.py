"""JSON / JSONL helpers with append-and-resume semantics."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List

_MIRROR_PREFIX = os.environ.get("TWI_MIRROR_PREFIX", "")
_MIRROR_ROOT = Path(os.environ.get("TWI_MIRROR_ROOT", "/tmp/twi_jsonl_mirror"))


def mirror_for(path: Path | str) -> Path | None:
    s = str(path)
    return _MIRROR_ROOT / s.replace("/", "__") if _MIRROR_PREFIX and s.startswith(_MIRROR_PREFIX) else None


def _cp(src: Path, dst: Path, tries: int = 5, timeout: int = 180) -> bool:
    for i in range(tries):
        try:
            subprocess.run(["cp", str(src), str(dst)], check=True, timeout=timeout)
            return True
        except Exception:
            time.sleep(2 * (i + 1))
    return False


def local_workpath(path: Path | str) -> Path:
    """OSS paths get a local mirror (seeded from OSS once); writes never block on FUSE."""
    p = Path(path)
    m = mirror_for(p)
    if m is None:
        return p
    m.parent.mkdir(parents=True, exist_ok=True)
    if not m.exists():
        if p.exists() and _cp(p, m, tries=2, timeout=120):
            pass
        else:
            m.touch()
    return m


def sync_back(path: Path | str) -> bool:
    p = Path(path)
    m = mirror_for(p)
    if m is None or not m.exists():
        return True
    p.parent.mkdir(parents=True, exist_ok=True)
    ok = _cp(m, p)
    if not ok:
        print(f"[io] WARNING: sync to {p} failed; results kept at {m}", flush=True)
    return ok


def read_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    out = []
    p = Path(path)
    m = mirror_for(p)
    if m is not None and m.exists():
        p = m
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # a partially written last line from an interrupted run
                continue
    return out


def iter_jsonl(path: Path | str) -> Iterator[Dict[str, Any]]:
    yield from read_jsonl(path)


def write_json(path: Path | str, obj: Any) -> None:
    p = Path(path)
    m = mirror_for(p)
    w = m if m is not None else p
    w.parent.mkdir(parents=True, exist_ok=True)
    tmp = w.with_suffix(w.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_default)
    os.replace(tmp, w)
    if m is not None:
        sync_back(p)


def read_json(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _default(o: Any) -> Any:
    try:
        import numpy as np

        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    if isinstance(o, set):
        return sorted(o)
    return str(o)


class JsonlWriter:
    """Thread-safe appending writer; one JSON object per line, flushed immediately.
    OSS targets are written to a local mirror and synced back on close."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._work = local_workpath(self.path)
        self._lock = threading.Lock()
        self._f = open(self._work, "a", encoding="utf-8")

    def write(self, obj: Dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, default=_default)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self) -> None:
        with self._lock:
            self._f.close()
        sync_back(self.path)

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def done_ids(path: Path | str, key: str = "uid", ok_status: Iterable[str] = ("success",)) -> set:
    ok = set(ok_status)
    return {r[key] for r in read_jsonl(path) if r.get("status") in ok and key in r}


def dedup_latest(records: List[Dict[str, Any]], key: str = "uid") -> List[Dict[str, Any]]:
    """Keep the last successful record per key (resumed runs may contain failed attempts first)."""
    best: Dict[str, Dict[str, Any]] = {}
    for r in records:
        k = r.get(key)
        if k is None:
            continue
        if k not in best or r.get("status") == "success" or best[k].get("status") != "success":
            best[k] = r
    return list(best.values())
