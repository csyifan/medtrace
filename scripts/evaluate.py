#!/usr/bin/env python
"""Generate and score the main benchmark runs for a served MedTrace checkpoint."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS.parent))

from twi.config import load_all, resolve_output  # noqa: E402
from twi.runner import run_path  # noqa: E402


def run_script(name: str, *args: str) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / name), *args], check=True)


def main() -> None:
    cfg = load_all()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(cfg["models"]["models"]))
    parser.add_argument("--bench", choices=["both", "m3cot", "medframeqa"], default="both")
    parser.add_argument("--tag", default="", help="use a distinct label for different weights or a smoke test")
    parser.add_argument("--predict-only", action="store_true", help="save predictions without calling the scorers")
    parser.add_argument("--limit", type=int, help="maximum samples per benchmark for a tagged prediction smoke test")
    args = parser.parse_args()

    if args.tag and not all(c.isascii() and (c.isalnum() or c in "-_") for c in args.tag):
        parser.error("--tag must contain only ASCII letters, digits, hyphens, or underscores")
    if args.limit is not None and (args.limit <= 0 or not args.predict_only or not args.tag):
        parser.error("--limit requires a positive sample count, --predict-only, and a separate --tag")

    runs = resolve_output(cfg["paths"]["outputs"]["runs"])
    common = ["--model", args.model, "--tag", args.tag, "--fail-on-error"]
    if args.limit is not None:
        common.extend(["--limit", str(args.limit)])

    if args.bench in ("both", "medframeqa"):
        run_script("run.py", "--bench", "medframeqa", "--method", "cot", *common)
        if not args.predict_only:
            cot = run_path(runs, "medframeqa", args.model, "cot", args.tag)
            run_script("eval_medframeqa.py", "--runs", str(cot))

    if args.bench in ("both", "m3cot"):
        for method in ("direct", "cot"):
            run_script("run.py", "--bench", "m3cot", "--method", method, "--concurrency", "1", *common)
        if not args.predict_only:
            direct = run_path(runs, "m3cot", args.model, "direct", args.tag)
            cot = run_path(runs, "m3cot", args.model, "cot", args.tag)
            run_script("eval_m3cot.py", "--runs", str(cot), "--direct", str(direct), "--no-consistency")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
