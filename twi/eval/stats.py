"""Confidence intervals and seed aggregation for benchmark results."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np


def bootstrap_ci(correct: Sequence[float], n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> List[float]:
    x = np.asarray(correct, dtype=float)
    if len(x) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [float(lo), float(hi)]


def mean_se(values: Sequence[float]) -> Dict[str, Optional[float]]:
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return {"mean": None, "se": None, "n": 0}
    se = float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None
    return {"mean": float(x.mean()), "se": se, "n": int(len(x))}
