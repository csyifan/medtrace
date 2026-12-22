"""Convert external medical VQA training sets into multiple-choice RL items.

Only verifiable questions are kept: native multiple choice (PMC-VQA, OmniMedVQA), closed yes/no questions
(SLAKE, VQA-RAD, PathVQA) and mask-derived multi-slice questions (MSD volumes, twi/rl/data/volumes.py).
Option order of yes/no items is randomized to avoid a position prior.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from .items import RLItem

LETTERS = "ABCDEFGH"
# OmniMedVQA question types whose answer is itself the key conclusion of the image
_CONCLUSION_TYPES = {"disease diagnosis", "lesion grading"}


def _resolve(root: Path, *cands: str) -> Optional[str]:
    for c in cands:
        if not c:
            continue
        p = Path(c)
        for q in (p, root / p, root / p.name):
            if q.exists():
                return str(q)
    return None


def _yes_no(rng: random.Random, answer: str) -> Optional[Dict[str, Any]]:
    a = str(answer).strip().lower()
    if a not in ("yes", "no"):
        return None
    order = ["Yes", "No"] if rng.random() < 0.5 else ["No", "Yes"]
    opts = {LETTERS[i]: v for i, v in enumerate(order)}
    gold = next(k for k, v in opts.items() if v.lower() == a)
    return {"options": opts, "answer": gold}


def _cap(items: List[RLItem], n: Optional[int], rng: random.Random) -> List[RLItem]:
    if n and len(items) > n:
        rng.shuffle(items)
        items = items[:n]
    return items


# --------------------------------------------------------------------------- PMC-VQA

def load_pmc_vqa(cfg: Dict[str, Any], rng: random.Random, **_: Any) -> List[RLItem]:
    root = Path(cfg["root"])
    df = pd.read_csv(root / cfg.get("csv", "train2.csv"))
    image_dir = cfg.get("image_dir", "images2")
    items = []
    for i, r in df.iterrows():
        path = _resolve(root, str(Path(image_dir) / str(r["Figure_path"])), str(r["Figure_path"]))
        if path is None:
            continue
        opts = {}
        for L in "ABCD":
            v = r.get(f"Choice {L}")
            if isinstance(v, str) and v.strip():
                opts[L] = re.sub(r"^\s*[A-D]\s*[:.)]\s*", "", v).strip()
        label = str(r.get("Answer_label", "")).strip().upper()
        if label not in opts:
            ans = str(r.get("Answer", "")).strip().lower()
            hits = [k for k, v in opts.items() if v.lower() == ans]
            label = hits[0] if len(hits) == 1 else ""
        if len(opts) < 2 or label not in opts:
            continue
        items.append(RLItem(f"pmc_{i}", "pmc_vqa", str(r["Question"]).strip(), opts, label, [path],
                            {"dataset": "PMC-VQA"}))
    return _cap(items, cfg.get("max_items"), rng)


# --------------------------------------------------------------------------- OmniMedVQA

def load_omnimedvqa(cfg: Dict[str, Any], rng: random.Random, **_: Any) -> List[RLItem]:
    root = Path(cfg["root"])
    qa_dir = root / "QA_information" / "Open-access"
    items = []
    for f in sorted(qa_dir.glob("*.json")):
        try:
            rows = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            warnings.warn(f"{f}: {e}")
            continue
        for r in rows:
            opts = {L: str(r[f"option_{L}"]).strip() for L in "ABCD"
                    if r.get(f"option_{L}") not in (None, "") and str(r.get(f"option_{L}")).strip()}
            gt = str(r.get("gt_answer", "")).strip()
            hits = [k for k, v in opts.items() if v.lower() == gt.lower()]
            if len(opts) < 2 or len(hits) != 1:
                continue
            path = _resolve(root, str(r.get("image_path", "")).lstrip("./"))
            if path is None:
                continue
            items.append(RLItem(f"omni_{r.get('question_id', len(items))}", "omnimedvqa", str(r["question"]).strip(),
                                opts, hits[0], [path],
                                {"dataset": r.get("dataset", f.stem), "question_type": r.get("question_type"),
                                 "modality": r.get("modality_type"), "modality_gold": r.get("modality_type"),
                                 "label": gt, "template": "single",
                                 # a diagnosis is the conclusion step; any other label is the image's finding
                                 **({"conclusion_gold": gt, "conclusion_set": list(opts.values())}
                                    if str(r.get("question_type", "")).lower() in _CONCLUSION_TYPES
                                    else {"frame_labels": [gt], "label_set": list(opts.values())})}))
    return _cap(items, cfg.get("max_items"), rng)


# --------------------------------------------------------------------------- SLAKE

def load_slake(cfg: Dict[str, Any], rng: random.Random, **_: Any) -> List[RLItem]:
    root = Path(cfg["root"])
    rows = json.loads((root / cfg.get("split_file", "train.json")).read_text(encoding="utf-8"))
    image_dir = cfg.get("image_dir", "imgs")
    items = []
    for r in rows:
        if r.get("q_lang", "en") != "en" or str(r.get("answer_type", "")).upper() != "CLOSED":
            continue
        yn = _yes_no(rng, r.get("answer", ""))
        path = _resolve(root, str(Path(image_dir) / str(r.get("img_name", ""))))
        if yn is None or path is None:
            continue
        items.append(RLItem(f"slake_{r.get('qid', len(items))}", "slake", str(r["question"]).strip(), yn["options"],
                            yn["answer"], [path], {"dataset": "SLAKE", "modality": r.get("modality"),
                                                   "modality_gold": r.get("modality")}))
    return _cap(items, cfg.get("max_items"), rng)


# --------------------------------------------------------------------------- VQA-RAD / PathVQA (parquet with images)

def _parquet_split(root: Path, split: str) -> pd.DataFrame:
    files = [f for f in sorted(root.rglob("*.parquet")) if split in f.name or split in f.parent.name]
    if not files:
        raise FileNotFoundError(f"no {split} parquet under {root}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _store_bytes(raw: bytes, out_dir: Path) -> str:
    h = hashlib.sha1(raw).hexdigest()
    ext = ".png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
    p = out_dir / f"{h}{ext}"
    if not p.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    return str(p)


def _load_closed_parquet(name: str, dataset: str, cfg: Dict[str, Any], rng: random.Random, image_store: Path,
                         modality: Optional[str] = None) -> List[RLItem]:
    df = _parquet_split(Path(cfg["root"]), cfg.get("split", "train"))
    items = []
    for i, r in df.iterrows():
        yn = _yes_no(rng, r.get("answer", ""))
        img = r.get("image")
        raw = img.get("bytes") if isinstance(img, dict) else None
        if yn is None or not raw:
            continue
        path = _store_bytes(bytes(raw), image_store / name)
        meta: Dict[str, Any] = {"dataset": dataset}
        if modality:
            meta["modality_gold"] = modality
        items.append(RLItem(f"{name}_{i}", name, str(r["question"]).strip(), yn["options"], yn["answer"], [path],
                            meta))
    return _cap(items, cfg.get("max_items"), rng)


def load_vqa_rad(cfg: Dict[str, Any], rng: random.Random, image_store: Path, **_: Any) -> List[RLItem]:
    return _load_closed_parquet("vqa_rad", "VQA-RAD", cfg, rng, image_store)


def load_path_vqa(cfg: Dict[str, Any], rng: random.Random, image_store: Path, **_: Any) -> List[RLItem]:
    return _load_closed_parquet("path_vqa", "PathVQA", cfg, rng, image_store, modality="histopathology")


def load_volumes(cfg: Dict[str, Any], rng: random.Random, image_store: Path, **_: Any) -> List[RLItem]:
    from .volumes import load_msd_volumes

    return load_msd_volumes(cfg, rng, image_store)


LOADERS: Dict[str, Callable[..., List[RLItem]]] = {
    "pmc_vqa": load_pmc_vqa,
    "omnimedvqa": load_omnimedvqa,
    "slake": load_slake,
    "vqa_rad": load_vqa_rad,
    "path_vqa": load_path_vqa,
    "msd_volumes": load_volumes,
}


def load_sources(rl_cfg: Dict[str, Any], image_store: Path) -> List[RLItem]:
    rng = random.Random(int(rl_cfg.get("seed", 0)))
    items: List[RLItem] = []
    for name, scfg in (rl_cfg.get("sources") or {}).items():
        if not scfg.get("enabled", True):
            continue
        try:
            got = LOADERS[name](scfg, rng, image_store=image_store)
        except Exception as e:
            warnings.warn(f"source {name} skipped: {type(e).__name__}: {e}")
            continue
        print(f"[sources] {name}: {len(got)} items")
        items += got
    return items
