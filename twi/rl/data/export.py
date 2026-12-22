"""Export MedTrace training items for verl."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from ..prompt import policy_text
from .items import RLItem


def _multi(it: RLItem) -> bool:
    return it.meta.get("answer_type") == "multiple"


def truth(it: RLItem) -> Dict[str, Any]:
    """Ground truth the step rewards compare against (see twi/rl/frames.py)."""
    m = it.meta
    record = {
        "template": m.get("template") or "",
        "modality": m.get("modality_gold"),
        "frames": m.get("frame_labels"),
        "label_set": m.get("label_set"),
        "conclusion": m.get("conclusion_gold"),
        "conclusion_set": m.get("conclusion_set"),
        "target_label": m.get("target_label"),
        "option_labels": m.get("option_labels"),
        "answer_type": m.get("answer_type"),     # "multiple" for multi-answer items
    }
    return {k: v for k, v in record.items() if v not in (None, "", [], {})}


def extra_info(it: RLItem) -> Dict[str, Any]:
    return {
        "uid": it.uid,
        "source": it.source,
        "image_paths": list(it.image_paths),
        "n_images": it.n_images,
        "options_json": json.dumps(it.options, ensure_ascii=False),
        "pass_rate": float(it.meta.get("pass_rate", -1.0)),
        "truth_json": json.dumps(truth(it), ensure_ascii=False),
    }


def verl_rows(items: List[RLItem], image_field: str = "path", prefix: str = "twi_") -> List[Dict[str, Any]]:
    rows = []
    for it in items:
        if image_field == "bytes":
            images = [{"bytes": Path(p).read_bytes()} for p in it.image_paths]
        else:
            images = [{"image": p} for p in it.image_paths]
        rows.append({
            "data_source": f"{prefix}{it.source}",
            "prompt": [{"role": "user", "content": policy_text(it.question, it.options, it.n_images, "<image>",
                                                               multi=_multi(it))}],
            "images": images,
            "ability": "medical_vqa",
            "reward_model": {"style": "rule", "ground_truth": it.answer},
            "extra_info": extra_info(it),
        })
    return rows


def write_verl(items: List[RLItem], path: Path, image_field: str = "path",
               prefix: str = "twi_") -> None:
    """prefix: data_source prefix; the held-out dev set uses "twi_dev_" so verl reports it separately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(verl_rows(items, image_field, prefix)).to_parquet(path, index=False)
