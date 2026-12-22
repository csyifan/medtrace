"""Route each step reward to its own tokens using leave-one-out group baselines."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_SEGMENTS = [
    (re.compile(r"<modality>.*?</modality>", re.S | re.I), lambda m: "mod"),
    (re.compile(r"<obs\s+img\s*=\s*[\"']?(\d+)[\"']?\s*>.*?</obs>", re.S | re.I), lambda m: f"obs:{int(m.group(1))}"),
    (re.compile(r"<conclusion>.*?</conclusion>", re.S | re.I), lambda m: "concl"),
    (re.compile(r"<answer>.*?</answer>", re.S | re.I), lambda m: "ans"),
]


Span = Tuple[str, int, int]   # (segment key, start, end) with end exclusive


def char_spans(text: str) -> List[Span]:
    out: List[Span] = []
    for pat, key in _SEGMENTS:
        out += [(key(m), m.start(), m.end()) for m in pat.finditer(text or "")]
    return sorted(out, key=lambda s: s[1])


def token_spans(pieces: Sequence[str]) -> List[Span]:
    """Segment spans in token indices, given the text of every response token in order. A token belongs to the
    segment in which it starts, so no token is credited twice. Tags are ASCII, so finding them in the
    concatenation of per-token pieces is exact even when a piece is a partial UTF-8 character."""
    starts = np.cumsum([0] + [len(p) for p in pieces])[:-1]
    text = "".join(pieces)
    out: List[Span] = []
    for key, a, b in char_spans(text):
        t0 = int(np.searchsorted(starts, a, side="left"))
        t1 = int(np.searchsorted(starts, b, side="left"))
        if t1 <= t0:                       # the whole segment sits inside one token
            t0, t1 = max(t0 - 1, 0), max(t0, 1)
        out.append((key, t0, min(t1, len(pieces))))
    return out


def _loo(values: Dict[int, float]) -> Dict[int, float]:
    """Value minus the mean of the other participants (0 without another participant)."""
    n = len(values)
    if n < 2:
        return {i: 0.0 for i in values}
    total = sum(values.values())
    return {i: v - (total - v) / (n - 1) for i, v in values.items()}


def _load(x: Any) -> Any:
    if isinstance(x, (str, bytes)):
        return json.loads(x)
    return x


def routed_advantages(local: Sequence[Any], spans: Sequence[Any], uids: Sequence[Any], lengths: Sequence[int],
                      width: Optional[int] = None, whiten: bool = True,
                      token_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Token advantages (batch, width) from per-rollout local terms (reward.local_terms) and token spans.
    Rollouts with the same uid form a group. The optional mask limits batch rescaling to valid response tokens."""
    local = [_load(x) or {"valid": 0.0, "g": {}, "l": {}} for x in local]
    spans = [[tuple(s) for s in (_load(x) or [])] for x in spans]
    width = int(width or (max(lengths) if len(lengths) else 0))
    adv = np.zeros((len(local), width), dtype=np.float64)
    groups: Dict[Any, List[int]] = defaultdict(list)
    for i, u in enumerate(uids):
        groups[u].append(i)
    for members in groups.values():
        comps: Dict[Tuple[str, str], Dict[int, float]] = defaultdict(dict)
        weights: Dict[Tuple[str, str], float] = {}
        for i in members:
            for kind in ("g", "l"):
                for name, (w, v) in (local[i].get(kind) or {}).items():
                    comps[(kind, name)][i] = float(v)
                    weights[(kind, name)] = float(w)
        for (kind, name), vals in comps.items():
            for i, centred in _loo(vals).items():
                a = weights[(kind, name)] * centred
                if a == 0.0:
                    continue
                n = int(lengths[i])
                own = [(t0, t1) for key, t0, t1 in spans[i] if key == name] if kind == "l" else []
                if own and local[i].get("valid", 0.0):
                    for t0, t1 in own:
                        adv[i, t0:min(t1, n)] += a
                else:
                    adv[i, :n] += a
    if whiten:
        mask = np.arange(width)[None, :] < np.asarray(lengths)[:, None]
        if token_mask is not None:
            mask = mask & (np.asarray(token_mask)[:, :width] > 0)
        sd = adv[mask].std() if mask.any() else 0.0
        if sd > 1e-8:
            adv = adv / sd
    return adv
