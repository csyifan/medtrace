#!/usr/bin/env python
"""Score MedFrameQA runs with the official answer parser.

  python scripts/eval_medframeqa.py --runs 'runs/medframeqa/*/*.jsonl'
Runs that differ only in __seedN are aggregated as mean +- SE (the paper reports 3 runs for open models).
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twi.config import load_all, resolve_output  # noqa: E402
from twi.data.medframeqa import load_medframeqa_index  # noqa: E402
from twi.eval.medframeqa import evaluate_run  # noqa: E402
from twi.eval.stats import mean_se  # noqa: E402
from twi.prompts.official import maybe_official  # noqa: E402
from twi.utils.io import write_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run files or glob patterns")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-local-parser", action="store_true")
    args = ap.parse_args()

    cfg = load_all()
    official = maybe_official("medframeqa", cfg["paths"]["official_repos"].get("medframeqa"))
    if official is None and not args.allow_local_parser:
        sys.exit("official MedFrameQA repository not found; clone it or pass --allow-local-parser")
    index = load_medframeqa_index(cfg["paths"]["data"]["medframeqa_root"])
    meta = {u: v["meta"] for u, v in index.items()}
    options = {u: v["options_list"] for u, v in index.items()}
    out_dir = Path(args.out) if args.out else resolve_output(cfg["paths"]["outputs"]["eval"]) / "medframeqa"

    paths = sorted({p for pat in args.runs for p in glob.glob(pat)})
    paths = [p for p in paths if not p.endswith(".config.json")]
    summary = []
    groups = defaultdict(list)
    for p in paths:
        p = Path(p)
        res = evaluate_run(p, official, meta, options)
        model, run = p.parent.name, p.stem
        write_json(out_dir / model / f"{run}.json", res)
        groups[(model, re.sub(r"__seed\d+$", "", run))].append(res["accuracy"])
        summary.append(f"| {model} | {run} | {res['accuracy']:.2f} | {res['ci95'][0]:.1f}-{res['ci95'][1]:.1f} | "
                       f"{res['frame_count_sd']:.2f} | {res['cost']['mean_calls'] or 0:.1f} |")
    print("| model | run | acc | 95% CI | SD over frame counts | calls/item |")
    print("|---|---|---|---|---|---|")
    print("\n".join(summary))
    agg = {f"{m}/{r}": mean_se(v) for (m, r), v in groups.items()}
    write_json(out_dir / "seed_aggregate.json", agg)
    print(f"\nper-run results: {out_dir}")


if __name__ == "__main__":
    main()
