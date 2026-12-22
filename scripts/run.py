#!/usr/bin/env python
"""Run one method with one model on one benchmark.

Examples
  python scripts/run.py --bench medframeqa --model medtrace --method cot --concurrency 32
  python scripts/run.py --bench m3cot --model medtrace --method direct --limit 20
  python scripts/run.py --bench m3cot --model medtrace-next --method cot --concurrency 32
Use --concurrency 1 for the timing runs that feed M3CoTBench efficiency/latency (official runs use batch size 1).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twi.backends import build_backend  # noqa: E402
from twi.config import apply_overrides, load_all, model_config, resolve_output  # noqa: E402
from twi.data import load_benchmark  # noqa: E402
from twi.methods import METHODS, build_method  # noqa: E402
from twi.prompts.official import maybe_official  # noqa: E402
from twi.runner import run_dataset, run_path  # noqa: E402
from twi.utils.io import write_json  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=["m3cot", "medframeqa"])
    ap.add_argument("--model", required=True, help="key in configs/models.yaml")
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--tag", default="", help="optional run label")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--ids", default=None, help="comma-separated sample ids")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--no-resume", action="store_true", help="start the output file from scratch")
    ap.add_argument("--fail-on-error", action="store_true",
                    help="return a nonzero exit status for an empty dataset or failed predictions")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. benchmarks.m3cot.cot.max_tokens=2048")
    ap.add_argument("--config-dir", default=None)
    ap.add_argument("--allow-fallback-prompts", action="store_true",
                    help="run a local smoke test without the official benchmark repository")
    args = ap.parse_args()

    if args.bench == "medframeqa" and args.method == "direct":
        ap.error("MedFrameQA uses --method cot for its official evaluation")
    cfg = apply_overrides(load_all(args.config_dir), args.set)

    model_cfg = model_config(cfg, args.model)
    backend = build_backend(model_cfg, seed=args.seed)
    official = maybe_official(args.bench, cfg["paths"]["official_repos"].get(args.bench))
    if official is None and not args.allow_fallback_prompts:
        sys.exit(f"official repository for {args.bench} not found ({cfg['paths']['official_repos'].get(args.bench)}); "
                 "clone it (see README) or pass --allow-fallback-prompts")
    method = build_method(args.method, backend, args.bench, cfg, official)

    ids = args.ids.split(",") if args.ids else None
    samples = load_benchmark(args.bench, cfg, limit=args.limit, ids=ids)
    if args.fail_on_error and not samples:
        sys.exit(f"no samples loaded for {args.bench}")
    out = run_path(resolve_output(cfg["paths"]["outputs"]["runs"]), args.bench, args.model, args.method,
                   args.tag, args.seed)
    sidecar = out.with_suffix(".config.json")
    write_json(sidecar, {
        "bench": args.bench, "model": args.model, "method": args.method, "tag": args.tag, "seed": args.seed,
        "benchmark_config": cfg["benchmarks"].get(args.bench, {}),
        "model_config": {k: v for k, v in model_cfg.items() if "key" not in k},
        "official_protocol": official is not None, "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv, "n_samples": len(samples),
    })
    counts = run_dataset(samples, method, out, args.model, args.method, args.tag, args.concurrency,
                         resume=not args.no_resume)
    print(json.dumps({"output": str(out), **counts}, indent=2))
    if args.fail_on_error and counts["failed"]:
        sys.exit(f"some predictions failed; check {out} and rerun to retry them")


if __name__ == "__main__":
    main()
