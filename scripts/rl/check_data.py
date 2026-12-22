#!/usr/bin/env python
"""Check the RL training sources and the benchmarks before building the training set (no GPU, no model calls).

  python scripts/rl/check_data.py            # every source enabled in configs/rl.yaml
  python scripts/rl/check_data.py --sample 500

For each source it reports whether the files are where the loader looks, roughly how many items it will give,
and what to change otherwise. Exit code 1 if an enabled source or a benchmark (needed for deduplication) is
unusable; warnings (optional pieces such as the API model) do not fail.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twi.config import CONFIG_DIR, load_all, load_yaml  # noqa: E402
from twi.rl.data.sources import _resolve  # noqa: E402

Result = Tuple[str, str]          # (OK | WARN | FAIL, message)


def _hit_rate(paths: List[Callable[[], Any]]) -> float:
    return sum(p() is not None for p in paths) / max(1, len(paths))


def check_pmc(cfg: Dict[str, Any], n: int) -> Result:
    import pandas as pd

    root = Path(cfg["root"])
    csv = root / cfg.get("csv", "train2.csv")
    if not csv.exists():
        return "FAIL", f"{csv} not found (hf download --repo-type dataset xmcmic/PMC-VQA)"
    df = pd.read_csv(csv)
    need = {"Figure_path", "Question", "Answer", "Choice A", "Answer_label"}
    if need - set(df.columns):
        return "FAIL", f"{csv.name} lacks columns {sorted(need - set(df.columns))}"
    img_dir = cfg.get("image_dir", "images2")
    rows = df.sample(min(n, len(df)), random_state=0)
    rate = _hit_rate([lambda r=r: _resolve(root, str(Path(img_dir) / str(r)), str(r)) for r in rows["Figure_path"]])
    if rate < 0.9:
        return "FAIL", (f"{len(df)} rows but only {rate:.0%} of sampled images found: unzip images2.zip inside {root} "
                        f"so that {root / img_dir}/<Figure_path> exists")
    return "OK", f"{len(df)} rows, {rate:.0%} of sampled images found (cap max_items={cfg.get('max_items')})"


def check_omni(cfg: Dict[str, Any], n: int) -> Result:
    root = Path(cfg["root"])
    qa = root / "QA_information" / "Open-access"
    files = sorted(qa.glob("*.json"))
    if not files:
        hits = sorted(root.rglob("QA_information"))[:1]
        hint = f"; found {hits[0]}: set OMNIMEDVQA_ROOT={hits[0].parent}" if hits else "; unzip the release first"
        return "FAIL", f"no {qa}/*.json{hint}"
    rows: List[Dict[str, Any]] = []
    for f in files:
        try:
            rows += json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            return "FAIL", f"cannot read {f.name}: {e}"
    random.Random(0).shuffle(rows)
    sample = rows[:n]
    rate = _hit_rate([lambda r=r: _resolve(root, str(r.get("image_path", "")).lstrip("./")) for r in sample])
    types: Dict[str, int] = {}
    for r in rows:
        types[str(r.get("question_type"))] = types.get(str(r.get("question_type")), 0) + 1
    if rate < 0.9:
        return "FAIL", (f"{len(rows)} questions in {len(files)} files but only {rate:.0%} of sampled images found "
                        f"under {root} (image_path is relative to the folder that contains QA_information)")
    top = ", ".join(f"{k} {v}" for k, v in sorted(types.items(), key=lambda kv: -kv[1])[:5])
    return "OK", f"{len(rows)} questions in {len(files)} datasets, {rate:.0%} images found; types: {top}"


def check_slake(cfg: Dict[str, Any], n: int) -> Result:
    root = Path(cfg["root"])
    split = root / cfg.get("split_file", "train.json")
    if not split.exists():
        return "FAIL", f"{split} not found (hf download --repo-type dataset BoKelvin/SLAKE)"
    rows = [r for r in json.loads(split.read_text(encoding="utf-8"))
            if r.get("q_lang", "en") == "en" and str(r.get("answer_type", "")).upper() == "CLOSED"
            and str(r.get("answer", "")).strip().lower() in ("yes", "no")]
    img_dir = cfg.get("image_dir", "imgs")
    rate = _hit_rate([lambda r=r: _resolve(root, str(Path(img_dir) / str(r.get("img_name", "")))) for r in rows[:n]])
    if rate < 0.9:
        return "FAIL", f"{len(rows)} closed yes/no questions but {rate:.0%} images found: unzip imgs.zip in {root}"
    return "OK", f"{len(rows)} closed English yes/no questions, {rate:.0%} images found"


def check_parquet(cfg: Dict[str, Any], n: int) -> Result:
    import pyarrow.parquet as pq

    root, split = Path(cfg["root"]), cfg.get("split", "train")
    files = [f for f in sorted(root.rglob("*.parquet")) if split in f.name or split in f.parent.name]
    if not files:
        return "FAIL", f"no {split} parquet under {root}"
    total, cols = 0, set()
    for f in files:
        meta = pq.ParquetFile(f)
        total += meta.metadata.num_rows
        cols |= set(meta.schema_arrow.names)
    if {"question", "answer", "image"} - cols:
        return "FAIL", f"parquet lacks columns {sorted({'question', 'answer', 'image'} - cols)}"
    return "OK", f"{total} rows in {len(files)} file(s) (only closed yes/no questions are used)"


def check_msd(cfg: Dict[str, Any], n: int) -> Result:
    if importlib.util.find_spec("nibabel") is None:
        return "FAIL", "pip install nibabel"
    import nibabel as nib

    root = Path(cfg["root"])
    msgs, bad, usable, missing = [], False, 0, 0
    for task in (cfg.get("tasks") or {}):
        img_dir, lab_dir = root / task / "imagesTr", root / task / "labelsTr"
        cases = [p for p in sorted(img_dir.glob("*.nii*")) if not p.name.startswith("._")]
        pairs = [p for p in cases if (lab_dir / p.name).exists()]
        if not pairs:
            found = sorted(root.rglob(f"{task}*"))[:1]
            hint = f" (found {found[0]}: extract so that {root}/{task}/imagesTr exists)" if found else ""
            msgs.append(f"{task}: not found, skipped{hint}")
            missing += 1
            continue
        try:
            a, b = nib.load(str(pairs[0])), nib.load(str(lab_dir / pairs[0].name))
            ok = a.shape[:3] == b.shape
        except Exception as e:
            msgs.append(f"{task}: cannot read {pairs[0].name}: {e}")
            bad = True
            continue
        msgs.append(f"{task} {len(pairs)} volumes" + ("" if ok else " (image/label shapes differ!)"))
        bad |= not ok
        usable += ok
    if bad or not usable:
        return "FAIL", "; ".join(msgs) + ("" if usable else f" (no usable task under {root}; set MSD_ROOT)")
    return ("WARN" if missing else "OK"), "; ".join(msgs)


SOURCES: Dict[str, Callable[[Dict[str, Any], int], Result]] = {
    "pmc_vqa": check_pmc, "omnimedvqa": check_omni, "slake": check_slake,
    "vqa_rad": check_parquet, "path_vqa": check_parquet, "msd_volumes": check_msd,
}


def check_benchmarks(all_cfg: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    paths = all_cfg["paths"]["data"]
    out = []
    m3 = Path(paths["m3cot_root"])
    xlsx = m3 / paths.get("m3cot_xlsx", "M3CoTBench.xlsx")
    n_img = len(list((m3 / "images").glob("*"))) if (m3 / "images").exists() else 0
    out.append(("benchmark m3cot", *(("OK", f"{xlsx.name}, {n_img} images") if xlsx.exists() and n_img
                                     else ("FAIL", f"need {xlsx} and {m3 / 'images'} (set M3COT_ROOT)"))))
    mf = Path(paths["medframeqa_root"])
    files = sorted(mf.rglob("*.parquet")) + sorted(mf.rglob("*.json"))
    out.append(("benchmark medframeqa", *(("OK", f"{len(files)} parquet/json files") if files
                                          else ("FAIL", f"nothing under {mf} (set MEDFRAMEQA_ROOT)"))))
    return out


def check_env(all_cfg: Dict[str, Any], rl: Dict[str, Any]) -> List[Tuple[str, str, str]]:
    from twi.rl.api import assert_not_eval_judge

    out = []
    for role, var in (("generator", "RL_API_MODEL"), ("judge", "RL_JUDGE_MODEL")):
        model = ((rl.get("api") or {}).get(role) or {}).get("model")
        if not model:
            what = "knowledge stage is skipped" if role == "generator" else "only deterministic matching in training"
            out.append((f"api {role}", "WARN", f"${var} not set: {what}"))
            continue
        try:
            assert_not_eval_judge(model, all_cfg)
        except ValueError as e:
            out.append((f"api {role}", "FAIL", str(e)))
            continue
        acfg = (rl.get("api") or {}).get(role) or {}
        key = acfg.get("api_key_env", "RL_API_KEY")
        if acfg.get("provider") == "whale" and str(acfg.get("ready", "0")).lower() not in ("1", "true", "yes"):
            out.append((f"api {role}", "WARN", f"model {model}: deferred until WHALE_READY=1; no calls made"))
        else:
            out.append((f"api {role}", "OK" if os.environ.get(key) else "FAIL",
                        f"model {model}" + ("" if os.environ.get(key) else f", but ${key} is empty")))
    for pkg in ("pandas", "pyarrow", "PIL", "openai", "nibabel"):
        out.append((f"package {pkg}", "OK" if importlib.util.find_spec(pkg) else "WARN", "installed"
                    if importlib.util.find_spec(pkg) else "missing (pip install -r requirements.txt)"))
    probe = subprocess.run([sys.executable, "-c", "import twi.rl.reward"], cwd="/", capture_output=True)
    out.append(("pip install -e .", "OK" if probe.returncode == 0 else "WARN",
                "twi importable from any directory" if probe.returncode == 0 else
                "twi not installed: run `pip install -e .` in the repository on every node"))
    if importlib.util.find_spec("verl"):
        import verl

        v = getattr(verl, "__version__", "?")
        out.append(("verl", "OK" if str(v).startswith("0.9") else "WARN", f"{v} (scripts are written for 0.9.x)"))
    else:
        out.append(("verl", "WARN", "not installed in this environment (needed only for training)"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=200, help="images checked per source")
    args = ap.parse_args()
    all_cfg = load_all()
    rl = load_yaml(Path(os.environ.get("TWI_CONFIG_DIR") or CONFIG_DIR) / "rl.yaml")
    rows: List[Tuple[str, str, str]] = []
    for name, scfg in (rl.get("sources") or {}).items():
        if not scfg.get("enabled", True):
            rows.append((f"source {name}", "SKIP", "disabled in configs/rl.yaml"))
            continue
        try:
            status, msg = SOURCES[name](scfg, args.sample)
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        rows.append((f"source {name}", status, f"[{scfg.get('root')}] {msg}"))
    rows += check_benchmarks(all_cfg)
    rows += check_env(all_cfg, rl)
    width = max(len(r[0]) for r in rows)
    for name, status, msg in rows:
        print(f"[{status:4s}] {name:<{width}}  {msg}")
    failed = [r for r in rows if r[1] == "FAIL"]
    print(f"\n{len(failed)} problem(s)" + (": fix them before scripts/rl/build_data.py" if failed else
                                         "; next: python scripts/rl/build_data.py --until dedup"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
