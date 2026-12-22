"""Mechanism metrics of a batch of rollouts (training dumps, probes, or the live training batch).

Rows carry the reward fields of twi/rl/reward.py (acc, format, score, frame_acc, has_frames, bound, has_bind,
obs_words, ...), the local terms as twi_local, and a group key (the prompt, or the item uid): rollouts of one
prompt form a GRPO group.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def num(x: Any) -> Optional[float]:
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def k_of(row: Dict[str, Any]) -> Optional[int]:
    local = row.get("twi_local")
    if isinstance(local, str):
        try:
            local = json.loads(local)
        except json.JSONDecodeError:
            local = None
    if isinstance(local, dict):
        ks = [k for k in (local.get("l") or {}) if k.startswith("obs:")]
        if ks:
            return len(ks)
    return None


def step_signature(row: Dict[str, Any]) -> tuple:
    """The values of the step terms of a rollout, term by term. Two rollouts can have equal summed scores but
    different terms (a misread image paid back by binding); under segment credit each term has its own baseline,
    so it is the terms, not their sum, that decide whether a group carries a step signal."""
    local = row.get("twi_local")
    if isinstance(local, str):
        try:
            local = json.loads(local)
        except json.JSONDecodeError:
            local = None
    if isinstance(local, dict) and local.get("l"):
        return tuple(sorted((k, round(float(v[1]), 6)) for k, v in local["l"].items()))
    return tuple(round(num(row.get(k)) or 0.0, 6) for k in ("mod_ok", "frame_acc", "concl_ok", "bound", "has_bind"))


def step_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get("group", r.get("input")))].append(r)
    flat_out = step_sig = all_flat = n_groups = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        n_groups += 1
        acc = {(num(r.get("acc")), num(r.get("format"))) for r in g}
        steps = {step_signature(r) for r in g}
        if len(acc) == 1:
            flat_out += 1
            step_sig += len(steps) > 1
            all_flat += len(steps) == 1
    by_k: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    bind, rational, wrong_bind, words = [], [], [], []
    for r in rows:
        k = k_of(r)
        if k and num(r.get("has_frames")):
            by_k[k]["frame_acc"].append(num(r.get("frame_acc")) or 0.0)
            by_k[k]["acc"].append(num(r.get("acc")) or 0.0)
        if num(r.get("has_bind")):
            b = num(r.get("bound")) or 0.0
            bind.append(b)
            if not num(r.get("acc")):
                wrong_bind.append(b)
                rational.append(float(b == 1.0 and (num(r.get("frame_acc")) or 0) < 1.0))
        w = num(r.get("obs_words"))
        if w:
            words.append(w)

    def mean(v: List[float]) -> Optional[float]:
        return float(np.mean(v)) if v else None

    return {
        "n_rollouts": len(rows), "n_groups": n_groups,
        "acc": mean([num(r.get("acc")) or 0.0 for r in rows]),
        "outcome_flat": flat_out / max(1, n_groups), "step_signal": step_sig / max(1, n_groups),
        "all_flat": all_flat / max(1, n_groups),
        "by_k": {k: {m: mean(v) for m, v in d.items()} | {"n": len(d["acc"])} for k, d in sorted(by_k.items())},
        "bound": mean(bind), "bound_when_wrong": mean(wrong_bind), "rationalise_when_wrong": mean(rational),
        "obs_words": mean(words),
    }


def segment_stats(spans: Sequence[Any], nll: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Per step type (mod, obs, concl, ans, other): mean negative log-likelihood of the sampled tokens -- an
    estimate of the policy's entropy there, so a step that collapses into a template shows up even when the
    entropy of the whole response hides it -- and mean length in tokens over the rollouts that have the step."""
    sums: Dict[str, float] = defaultdict(float)
    counts: Dict[str, int] = defaultdict(int)
    lengths: Dict[str, List[int]] = defaultdict(list)
    for i, sp in enumerate(spans):
        if isinstance(sp, (str, bytes)):
            sp = json.loads(sp)
        valid = np.asarray(mask[i]) > 0
        owner = np.array(["other"] * len(valid), dtype=object)
        for key, t0, t1 in sp or []:
            owner[int(t0):int(t1)] = str(key).split(":")[0]
        for kind in set(owner[valid].tolist()):
            sel = valid & (owner == kind)
            n = int(sel.sum())
            sums[kind] += float(np.asarray(nll[i])[sel].sum())
            counts[kind] += n
            lengths[kind].append(n)
    out: Dict[str, float] = {}
    for kind in sorted(counts):
        out[f"nll_{kind}"] = sums[kind] / max(1, counts[kind])
        out[f"len_{kind}"] = float(np.mean(lengths[kind]))
    return out
