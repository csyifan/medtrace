#!/usr/bin/env python
"""Make a merged RL checkpoint load like its base model: fix renamed weights and copy weights training dropped.

  python scripts/rl/repair_hf_checkpoint.py --merged ckpt_hf/medtrace/step200 --base /models/Qwen3.5-9B --dry-run
  python scripts/rl/repair_hf_checkpoint.py --merged ckpt_hf/medtrace/step200 --base /models/Qwen3.5-9B

Two problems seen when merging Qwen3.5-9B FSDP checkpoints (round 1):
  * weights saved under a different prefix (e.g. the vision tower's "model.visual.*" vs "visual.*")
  * weights the trained model does not hold at all (Qwen3.5's 15 MTP weights), which vLLM still expects
The base model's weight names are the reference. A merged weight whose name the base does not have is renamed to
the base weight that shares the longest dotted suffix with it and has the same shape, when exactly one such
weight is still unmatched. Base weights still missing afterwards are copied from the base. Weights that match
nothing are reported and kept. --dry-run prints the plan without writing.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

INDEX = "model.safetensors.index.json"


def _framework() -> str:
    import importlib.util

    return "pt" if importlib.util.find_spec("torch") is not None else "numpy"


def key_map(d: Path) -> Dict[str, Tuple[str, Tuple[int, ...]]]:
    """weight name -> (file, shape) for the safetensors files of a model directory."""
    from safetensors import safe_open

    out: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), framework=_framework()) as h:
            for k in h.keys():
                out[k] = (f.name, tuple(h.get_slice(k).get_shape()))
    return out


def plan(merged: Dict[str, Tuple[str, Tuple[int, ...]]], base: Dict[str, Tuple[str, Tuple[int, ...]]],
         min_suffix: int = 3) -> Tuple[Dict[str, str], List[str], List[str]]:
    """(renames merged->base, base weights to copy, merged weights that match nothing)."""
    extra = [k for k in merged if k not in base]
    missing = {k for k in base if k not in merged}
    by_suffix: Dict[str, List[str]] = defaultdict(list)
    for m in missing:
        parts = m.split(".")
        for i in range(len(parts) - min_suffix + 1):
            by_suffix[".".join(parts[i:])].append(m)
    renames: Dict[str, str] = {}
    unmatched: List[str] = []
    for e in sorted(extra, key=lambda k: -len(k)):
        parts = e.split(".")
        target: Optional[str] = None
        for i in range(len(parts) - min_suffix + 1):
            cands = [m for m in by_suffix.get(".".join(parts[i:]), [])
                     if m in missing and base[m][1] == merged[e][1]]
            if len(cands) == 1:
                target = cands[0]
                break
            if len(cands) > 1:
                break           # ambiguous at the longest shared suffix: do not guess
        if target is None:
            unmatched.append(e)
        else:
            renames[e] = target
            missing.discard(target)
    return renames, sorted(missing), unmatched


def apply(merged_dir: Path, base_dir: Path, renames: Dict[str, str], copies: List[str],
          base: Dict[str, Tuple[str, Tuple[int, ...]]]) -> None:
    from safetensors import safe_open

    fw = _framework()
    if fw == "pt":
        from safetensors.torch import save_file
    else:
        from safetensors.numpy import save_file
    weight_map: Dict[str, str] = {}
    for f in sorted(merged_dir.glob("*.safetensors")):
        with safe_open(str(f), framework=fw) as h:
            keys = list(h.keys())
            if not any(k in renames for k in keys):      # shard unchanged: only record its weights
                weight_map.update({k: f.name for k in keys})
                continue
            meta = h.metadata()
            tensors = {renames.get(k, k): h.get_tensor(k) for k in keys}
        tmp = f.with_name(f.name + ".tmp")
        save_file(tensors, str(tmp), metadata=meta or {"format": fw})
        tmp.replace(f)
        weight_map.update({k: f.name for k in tensors})
    if copies:
        tensors = {}
        by_file: Dict[str, List[str]] = defaultdict(list)
        for k in copies:
            by_file[base[k][0]].append(k)
        for fname, keys in by_file.items():
            with safe_open(str(base_dir / fname), framework=fw) as h:
                for k in keys:
                    tensors[k] = h.get_tensor(k)
        name = "model-from-base.safetensors"
        save_file(tensors, str(merged_dir / name), metadata={"format": fw})
        weight_map.update({k: name for k in tensors})
    idx = merged_dir / INDEX
    if idx.exists():
        shutil.copy(idx, idx.with_suffix(".json.bak"))
        obj = json.loads(idx.read_text())
    else:
        obj = {"metadata": {}}
    obj["weight_map"] = dict(sorted(weight_map.items()))
    idx.write_text(json.dumps(obj, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--merged", required=True, help="merged Hugging Face checkpoint directory (modified in place)")
    ap.add_argument("--base", required=True, help="base model directory or Hugging Face id")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    merged_dir = Path(args.merged)
    base_dir = Path(args.base)
    if not base_dir.exists():
        from huggingface_hub import snapshot_download

        base_dir = Path(snapshot_download(args.base, allow_patterns=["*.safetensors", "*.json"]))
    merged, base = key_map(merged_dir), key_map(base_dir)
    renames, copies, unmatched = plan(merged, base)
    print(f"[repair] merged {len(merged)} weights, base {len(base)}: rename {len(renames)}, copy from base "
          f"{len(copies)}, unmatched {len(unmatched)}")
    for a, b in list(renames.items())[:5]:
        print(f"  rename {a} -> {b}")
    for k in copies[:5]:
        print(f"  copy   {k}")
    for k in unmatched[:5]:
        print(f"  keep (no match in base) {k}")
    if not renames and not copies:
        print("[repair] nothing to do")
        return
    if args.dry_run:
        return
    apply(merged_dir, base_dir, renames, copies, base)
    after = key_map(merged_dir)
    left = sorted(set(base) - set(after))
    print(f"[repair] done; base weights still missing: {len(left)}")
    if left:
        sys.exit(1)


if __name__ == "__main__":
    main()
