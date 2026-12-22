"""verl 0.9.x integration for MedTrace segment-level credit."""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from twi.rl.reward import RewardRuntime  # noqa: E402
from twi.rl.credit import routed_advantages, token_spans  # noqa: E402
from twi.rl.diagnostics import segment_stats, step_metrics  # noqa: E402

ESTIMATOR = "twi_routed"
_RUNTIME: Optional[RewardRuntime] = None
_LOCK = threading.Lock()


def _runtime(variant: Optional[str]) -> RewardRuntime:
    global _RUNTIME
    with _LOCK:
        if _RUNTIME is None or (variant and variant != _RUNTIME.variant):
            _RUNTIME = RewardRuntime(variant=variant)
        return _RUNTIME


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info: Any = None,
                  **kwargs: Any) -> Dict[str, Any]:
    rt = _runtime(kwargs.get("variant"))
    recs, local = rt.score_detailed([solution_str], [str(ground_truth)], [dict(extra_info or {})])
    out: Dict[str, Any] = dict(recs[0])
    out["twi_local"] = json.dumps(local[0])
    out["twi_source"] = str((extra_info or {}).get("source") or data_source)
    return out


def _routed(data: Any) -> Any:
    import torch

    if "response_mask" not in data.batch.keys():
        from verl.trainer.ppo.ray_trainer import compute_response_mask

        data.batch["response_mask"] = compute_response_mask(data)
    mask = data.batch["response_mask"]
    nt = data.non_tensor_batch
    missing = [k for k in ("twi_local", "twi_spans", "uid") if k not in nt]
    if missing:
        raise KeyError(f"adv_estimator={ESTIMATOR} needs {missing} in the batch: use TWIRoutedRewardManager with "
                       "compute_score from twi/rl/adapters/verl_routed.py")
    prompt_len = int(data.batch["prompts"].shape[1])
    lengths = [int(x) for x in data.batch["attention_mask"][:, prompt_len:].sum(-1).tolist()]
    adv = routed_advantages(
        list(nt["twi_local"]), list(nt["twi_spans"]), list(nt["uid"]), lengths,
        width=int(mask.shape[1]), token_mask=mask.detach().cpu().numpy(),
    )
    t = torch.as_tensor(adv, dtype=torch.float32, device=mask.device) * mask
    data.batch["advantages"] = t
    data.batch["returns"] = t
    return data


_LOGGED = ("acc", "format", "score", "frame_acc", "has_frames", "bound", "has_bind", "obs_words", "twi_local",
           "twi_source")
_CALLS = [0]


def batch_metrics(nt: Dict[str, Any], step: Optional[int] = None) -> Dict[str, Any]:
    """Mechanism metrics of one training batch, flattened to scalar "twi/..." entries."""
    keys = [k for k in _LOGGED if k in nt]
    n = len(nt["acc"])
    uid = nt.get("uid")
    rows = [{**{k: nt[k][i] for k in keys}, "group": str(uid[i]) if uid is not None else str(i)} for i in range(n)]
    m = step_metrics(rows)
    flat: Dict[str, Any] = {"step": step}
    for k in ("acc", "outcome_flat", "step_signal", "all_flat", "bound", "bound_when_wrong",
              "rationalise_when_wrong", "obs_words"):
        if m.get(k) is not None:
            flat[f"twi/{k}"] = m[k]
    for k, d in m["by_k"].items():
        if d.get("frame_acc") is not None:
            flat[f"twi/frame_acc_k{k}"] = d["frame_acc"]
    if "twi_source" in nt:                 # where the groups without any signal come from
        for src in sorted({str(x) for x in nt["twi_source"]}):
            sub = step_metrics([r for r in rows if str(r.get("twi_source")) == src])
            flat[f"twi/all_flat/{src}"] = sub["all_flat"]
    return flat


def _log_metrics(data: Any) -> None:
    try:
        nt = data.non_tensor_batch
        if "acc" not in nt:
            return
        _CALLS[0] += 1
        step = (getattr(data, "meta_info", None) or {}).get("global_steps", _CALLS[0])
        flat = batch_metrics(nt, int(step))
        batch = data.batch
        mask = batch["response_mask"] if "response_mask" in batch.keys() else None
        if mask is not None and "advantages" in batch.keys():
            moved = ((batch["advantages"].abs() * mask).sum(-1) > 1e-8).float().mean()
            flat["twi/nonzero_adv"] = float(moved)
        if mask is not None and "old_log_probs" in batch.keys() and "twi_spans" in nt:
            seg = segment_stats(list(nt["twi_spans"]), (-batch["old_log_probs"]).float().cpu().numpy(),
                                mask.float().cpu().numpy())
            flat.update({f"twi/{k}": v for k, v in seg.items()})
        with open(os.environ.get("TWI_METRICS_FILE", "twi_rl_metrics.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(flat) + "\n")
        print(f"step:{step} - " + " - ".join(f"{k}:{v:.6g}" for k, v in flat.items()
                                             if k != "step" and isinstance(v, float)), flush=True)
    except Exception as e:  # metrics must never stop training
        print(f"[twi metrics] skipped: {type(e).__name__}: {e}", flush=True)


def _unpatched(**_: Any) -> Any:
    raise RuntimeError(f"adv_estimator={ESTIMATOR} reached verl's estimator registry: compute_advantage was not "
                       "wrapped (load the reward manager from twi/rl/adapters/verl_routed.py)")


def install() -> bool:
    """Wrap compute_advantage in the process that runs the trainer (where ray_trainer is already imported)."""
    rt_mod = sys.modules.get("verl.trainer.ppo.ray_trainer")
    if rt_mod is None:
        return False
    if not getattr(rt_mod.compute_advantage, "_twi_routed", False):
        orig = rt_mod.compute_advantage

        def compute_advantage(data, adv_estimator, *args, **kwargs):
            if str(getattr(adv_estimator, "value", adv_estimator)) != ESTIMATOR:
                out = orig(data, adv_estimator, *args, **kwargs)
            else:
                out = _routed(data)
            _log_metrics(out)
            return out

        compute_advantage._twi_routed = True
        rt_mod.compute_advantage = compute_advantage
    v1 = sys.modules.get("verl.trainer.ppo.v1.utils")
    if v1 is not None and hasattr(v1, "compute_advantage"):
        v1.compute_advantage = rt_mod.compute_advantage
    try:
        from verl.trainer.ppo import core_algos

        if ESTIMATOR not in core_algos.ADV_ESTIMATOR_REGISTRY:
            core_algos.register_adv_est(ESTIMATOR)(_unpatched)
    except (ImportError, AttributeError):
        pass
    return True


try:
    from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager as _Naive
except ImportError:  # verl not installed (tests) or an older layout
    _Naive = None

if _Naive is not None:
    class TWIRoutedRewardManager(_Naive):
        """verl's naive manager plus the token span of every step of the response."""

        async def run_single(self, data: Any) -> dict:
            out = await super().run_single(data)
            item = data[-1:][0]
            ids = item.batch["responses"]
            n = int(item.batch["attention_mask"][-ids.shape[-1]:].sum())
            ids = [int(t) for t in ids[:n].tolist()]
            pieces = await self.loop.run_in_executor(
                None, lambda: self.tokenizer.batch_decode([[t] for t in ids], skip_special_tokens=True))
            out.setdefault("reward_extra_info", {})["twi_spans"] = json.dumps(token_spans(pieces))
            return out

install()
