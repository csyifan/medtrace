#!/usr/bin/env python
"""Sanity-check a served model before running experiments.

  python scripts/check_backend.py --model medtrace
Checks: plain generation, first-token choice probabilities (mass on the option letters and agreement across
option orders), the direct-mode prefix of thinking models, and multi-image input.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from twi.backends import build_backend, user  # noqa: E402
from twi.config import load_all, model_config  # noqa: E402
from twi.prompts import general as P  # noqa: E402


def synthetic():
    a = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(a)
    d.ellipse((60, 160, 220, 320), fill="red")
    b = Image.new("RGB", (640, 480), "white")
    ImageDraw.Draw(b).rectangle((400, 100, 560, 260), fill="blue")
    return a, b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None, help="override the endpoint, e.g. one verifier replica")
    args = ap.parse_args()
    cfg = load_all()
    mcfg = model_config(cfg, args.model)
    if args.base_url:
        mcfg["base_url"] = args.base_url
    be = build_backend(mcfg)
    a, b = synthetic()
    ok = True

    out = be.generate([user(a, "Describe this image in one sentence.")], max_tokens=128)
    print("[generate]", out.text[:200].replace("\n", " "))

    out = be.generate([user(a, "What colour is the circle? Answer in one word.")], max_tokens=16, mode="direct")
    print("[direct mode]", repr(out.text[:120]))
    if "<think>" in out.text or len(out.text) > 80:
        print("  WARN: direct mode still produces reasoning; check direct_prefix / chat template kwargs")
        ok = False

    for order in (["Yes", "No"], ["No", "Yes"]):
        letters = ["A", "B"]
        text = P.mcq("Is there a red circle in the image?", order, letters)
        co = be.choice_probs([user(a, text)], letters)
        p_yes = co.probs[letters[order.index("Yes")]]
        print(f"[choice {order}] P(yes)={p_yes:.3f} mass={co.mass:.3f} via {co.method}")
        if co.method != "logprobs":
            print("  WARN: logprobs unavailable or too little mass on letters -> slower sampling fallback")
        if p_yes < 0.7:
            print("  WARN: low probability on the obvious answer")
            ok = False

    text = P.mcq("Which image contains a blue square?", ["Image 1", "Image 2"], ["A", "B"])
    co = be.choice_probs([user("Image 1:", a, "Image 2:", b, text)], ["A", "B"])
    print(f"[multi-image] P(Image 2)={co.probs['B']:.3f}")
    if co.probs["B"] < 0.7:
        ok = False
        print("  WARN: multi-image input looks wrong (check --limit-mm-per-prompt)")

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS NEED ATTENTION (see WARN lines)")


if __name__ == "__main__":
    main()
