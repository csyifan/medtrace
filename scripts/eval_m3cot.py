#!/usr/bin/env python
"""Evaluate M3CoTBench runs with the official judges.

  python scripts/eval_m3cot.py --runs runs/m3cot/medtrace/obs_answer.jsonl
  python scripts/eval_m3cot.py --runs 'runs/m3cot/*/*.jsonl' --no-consistency
The direct-answer reference (for Impact and Latency) defaults to <same model dir>/direct.jsonl.
--export-official also writes final_output/<model>__<method>/ in the official inference format so the
official evaluation scripts can be run on the same predictions.
Judge endpoints and keys: configs/judges.yaml.
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twi.config import load_all, resolve_output  # noqa: E402
from twi.data import load_benchmark  # noqa: E402
from twi.eval.m3cot import M3CoTEvaluator, export_official  # noqa: E402
from twi.prompts.official import maybe_official  # noqa: E402
from twi.utils.io import write_json  # noqa: E402


def fmt(v, nd=2):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) else str(v))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--direct", default="auto", help="'auto', 'none', or a path")
    ap.add_argument("--no-steps", action="store_true", help="skip precision/recall (saves judge calls)")
    ap.add_argument("--no-consistency", action="store_true")
    ap.add_argument("--export-official", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_all()
    official = maybe_official("m3cot", cfg["paths"]["official_repos"].get("m3cot"))
    if official is None:
        sys.exit("official M3CoTBench repository not found (configs/paths.yaml: official_repos.m3cot)")
    samples = load_benchmark("m3cot", cfg)
    cache = resolve_output(cfg["paths"]["outputs"]["cache"]) / "m3cot_judges"
    workers = args.workers or int(cfg["judges"]["m3cot"].get("concurrency", 16))
    ev = M3CoTEvaluator(official, cfg["judges"], samples, cache, workers)
    out_dir = Path(args.out) if args.out else resolve_output(cfg["paths"]["outputs"]["eval"]) / "m3cot"

    paths = sorted({p for pat in args.runs for p in glob.glob(pat) if p.endswith(".jsonl")})
    rows = []
    for p in map(Path, paths):
        direct = None
        if args.direct == "auto":
            cand = p.parent / "direct.jsonl"
            direct = cand if cand.exists() and cand != p else None
        elif args.direct != "none":
            direct = Path(args.direct)
        res = ev.evaluate(p, direct, do_steps=not args.no_steps, do_consistency=not args.no_consistency)
        model, run = p.parent.name, p.stem
        write_json(out_dir / model / f"{run}.json", res)
        if args.export_official:
            export_official(p, direct, resolve_output(cfg["paths"]["outputs"]["eval"]) / "m3cot_official_format",
                            f"{model}__{run}")
        rows.append(f"| {model} | {run} | {fmt(res.get('f1'))} | {fmt(res.get('precision'))} | "
                    f"{fmt(res.get('recall'))} | {fmt(res.get('direct_accuracy'))} | {fmt(res.get('accuracy'))} | "
                    f"{fmt(res.get('impact'))} | {fmt(res.get('efficiency_E'), 3)} | {fmt(res.get('latency_L'))} | "
                    f"{fmt(res.get('consistency'))} |")
    print("| model | run | F1 | P | R | Acc_direct | Acc | I | E | L | C_path |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))
    print(f"\nper-run results: {out_dir}")


if __name__ == "__main__":
    main()
