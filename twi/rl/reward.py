"""Step-grounded rewards for MedTrace and MedTrace-Next."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import CONFIG_DIR, load_all, load_yaml
from .api import APIUnavailableError, TextJudge, build_client
from .frames import load_truth, pending_triples, step_terms
from .prompt import Parsed, parse_response

DEFAULT_VARIANT = "medtrace"
_VARIANT_ALIASES = {"fgrl": "medtrace", "fgrl_m3mf": "medtrace_next"}
_VARIANTS = ("medtrace", "medtrace_next")


@dataclass
class RewardConfig:
    credit: ClassVar[str] = "segment"
    w_format: float = 0.1
    w_frame: float = 0.5
    w_concl: float = 0.5
    w_mod: float = 0.1
    w_bind: float = 0.25
    w_idx: float = 0.05
    multi_f1: bool = False
    short_f1: bool = False


def reward_config_for_variant(rl_cfg: Dict[str, Any], variant: str) -> RewardConfig:
    """Load the shared weights and the continuation-stage answer scoring settings."""
    key = _VARIANT_ALIASES.get(variant, variant)
    if key not in _VARIANTS:
        raise ValueError(f"unknown reward variant {variant!r}; available: {', '.join(_VARIANTS)}")
    variants = rl_cfg.get("variants") or {}
    legacy = next(name for name, target in _VARIANT_ALIASES.items() if target == key)
    overrides = variants.get(key, variants.get(legacy)) or {}
    base = dict(rl_cfg.get("reward") or {})
    base.update(overrides)
    names = {f.name for f in fields(RewardConfig)}
    return RewardConfig(**{k: v for k, v in base.items() if k in names})


def _idx_ok(parsed: Parsed, n_images: int) -> float:
    """Check that every valid image index appears in a reading segment."""
    return float({k for k, _ in parsed.observations} >= set(range(1, max(1, n_images) + 1)))


def _options(extra: Dict[str, Any]) -> Dict[str, str]:
    raw = extra.get("options_json")
    if raw:
        return json.loads(raw) if isinstance(raw, str) else dict(raw)
    return dict(extra.get("options") or {})


_STEP_WEIGHTS = {"mod_ok": "w_mod", "frame_acc": "w_frame", "concl_ok": "w_concl", "bound": "w_bind"}
_HAS = {"mod_ok": "has_mod", "frame_acc": "has_frames", "concl_ok": "has_concl", "bound": "has_bind"}


def score_detailed(responses: Sequence[str], golds: Sequence[str], extras: Sequence[Dict[str, Any]],
                   cfg: RewardConfig, judge: Any = None) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
    """Return rollout metrics and the reward terms used for token-level credit."""
    parsed = []
    for text, extra in zip(responses, extras):
        truth = load_truth(extra)
        paths = extra.get("image_paths") or []
        n_images = int(extra.get("n_images") or (1 if isinstance(paths, (str, bytes)) else len(paths)) or 1)
        options = _options(extra)
        response = parse_response(text, n_images, options or None, multi=truth.get("answer_type") == "multiple")
        parsed.append((response, options, truth, n_images))

    judged: Dict[Any, Optional[bool]] = {}
    if judge is not None:
        triples = [triple for response, _, truth, _ in parsed if response.format_ok
                   for triple in pending_triples(response, truth)]
        if triples:
            try:
                judged = judge.judge_many(triples)
            except APIUnavailableError as error:
                print(f"[medtrace reward] judge unavailable ({error}); using deterministic matching")
    lookup = (lambda triple: judge.lookup(judged, *triple)) if judge is not None else None

    records, local = [], []
    for (response, options, truth, n_images), gold in zip(parsed, golds):
        acc = float(response.answer is not None and _same_answer(response.answer, gold))
        if response.answer is not None:
            if truth.get("answer_type") == "multiple" and cfg.multi_f1:
                acc = _set_f1(response.answer, gold)
            elif truth.get("answer_type") == "short" and cfg.short_f1:
                acc = _text_f1(response.answer, gold)
        valid = float(response.format_ok)
        record = {"score": 0.0, "acc": acc, "format": valid, "n_obs": float(len(response.observations)),
                  "mod_ok": 0.0, "frame_acc": 0.0, "concl_ok": 0.0, "bound": 0.0,
                  "has_mod": 0.0, "has_frames": 0.0, "has_concl": 0.0, "has_bind": 0.0, "idx_ok": 0.0,
                  "obs_words": float(np.mean([len(c.split()) for _, c in response.observations]))
                  if response.observations else 0.0}
        if valid:
            terms = step_terms(response, options, truth, lookup)
            score = acc + cfg.w_format
            for key, weight in _STEP_WEIGHTS.items():
                if terms[key] is not None:
                    record[key] = terms[key]
                    record[_HAS[key]] = 1.0
                    score += getattr(cfg, weight) * terms[key]
            if cfg.w_idx and not truth.get("frames"):
                record["idx_ok"] = _idx_ok(response, n_images)
                score += cfg.w_idx * record["idx_ok"]
            record["score"] = score
        else:
            terms = step_terms(response, {}, truth)
            for key in ("mod_ok", "frame_acc", "concl_ok"):
                if terms[key] is not None:
                    terms[key] = 0.0
            if terms["frame_ok"]:
                terms["frame_ok"] = [0.0] * len(terms["frame_ok"])
            terms["bound"] = None
        records.append(record)
        local.append(local_terms(record, terms, cfg))
    return records, local


def local_terms(record: Dict[str, float], terms: Dict[str, Any], cfg: RewardConfig) -> Dict[str, Any]:
    """Outcome and format are global. The binding term goes to the answer."""
    valid = record["format"]
    global_terms = {"acc": [1.0, record["acc"] * valid], "fmt": [cfg.w_format, valid]}
    if cfg.w_idx and not terms["frame_ok"]:
        global_terms["idx"] = [cfg.w_idx, record["idx_ok"]]
    local = {}
    if terms["mod_ok"] is not None:
        local["mod"] = [cfg.w_mod, float(terms["mod_ok"])]
    for k, value in enumerate(terms["frame_ok"] or [], 1):
        local[f"obs:{k}"] = [cfg.w_frame, float(value)]
    if terms["concl_ok"] is not None:
        local["concl"] = [cfg.w_concl, float(terms["concl_ok"])]
    if terms["bound"] is not None:
        local["ans"] = [cfg.w_bind, float(terms["bound"])]
    return {"valid": valid, "g": global_terms, "l": local}


def _letter_set(value: Any) -> set:
    return set(re.findall(r"(?<![A-Za-z])([A-H])(?![A-Za-z])", str(value or "").upper()))


def _set_f1(pred: Any, gold: Any) -> float:
    """Partial credit for multi-select: set F1, so missing correct letters are not all-or-nothing."""
    a, b = _letter_set(pred), _letter_set(gold)
    if not a or not b:
        return 0.0
    tp = len(a & b)
    if not tp:
        return 0.0
    precision, recall = tp / len(a), tp / len(b)
    return 2 * precision * recall / (precision + recall)


def _text_f1(pred: Any, gold: Any) -> float:
    """Token F1 for short answers; exact normalized match is 1."""
    def toks(x):
        return [t for t in re.findall(r"[a-z0-9]+", str(x or "").lower()) if len(t) > 1]
    a, b = toks(pred), toks(gold)
    if not a or not b:
        return 0.0
    if " ".join(a) == " ".join(b):
        return 1.0
    ca, cb = Counter(a), Counter(b)
    tp = sum((ca & cb).values())
    if not tp:
        return 0.0
    precision, recall = tp / len(a), tp / len(b)
    return 2 * precision * recall / (precision + recall)

def _same_answer(pred: Any, gold: Any) -> bool:
    """Single letters compare as strings; multi-answer replies as letter sets ("A, C" == "C,A")."""
    a, b = str(pred).strip(), str(gold).strip()
    if a == b:
        return True
    if "," in a or "," in b:
        return {x.strip() for x in a.split(",") if x.strip()} == {x.strip() for x in b.split(",") if x.strip()}
    return False


class RewardRuntime:
    """Process-local reward configuration and optional text judge."""

    def __init__(self, variant: Optional[str] = None, config_dir: Optional[str] = None):
        self.config_dir = Path(config_dir or os.environ.get("TWI_CONFIG_DIR") or CONFIG_DIR)
        self.rl_cfg = load_yaml(self.config_dir / "rl.yaml")
        self.variant = variant or os.environ.get("TWI_RL_VARIANT") or DEFAULT_VARIANT
        self.cfg = reward_config_for_variant(self.rl_cfg, self.variant)
        self._judge: Optional[TextJudge] = None
        self._judge_built = False
        print(f"[medtrace reward] variant={self.variant} config={asdict(self.cfg)}")

    @property
    def judge(self) -> Optional[TextJudge]:
        if not self._judge_built:
            client = build_client(self.rl_cfg, "judge", load_all(self.config_dir))
            self._judge = TextJudge(client) if client is not None else None
            self._judge_built = True
            if self._judge is None:
                print("[medtrace reward] using deterministic matching")
        return self._judge

    def score_detailed(self, responses: Sequence[str], golds: Sequence[str], extras: Sequence[Dict[str, Any]]
                       ) -> Tuple[List[Dict[str, float]], List[Dict[str, Any]]]:
        return score_detailed(responses, golds, extras, self.cfg, self.judge)
