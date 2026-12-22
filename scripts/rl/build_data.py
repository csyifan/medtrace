#!/usr/bin/env python
"""Build the external RL training set (no benchmark item or image is used for training).

  python scripts/rl/build_data.py                         # all stages; finished stages are reused
  python scripts/rl/build_data.py --until dedup           # stop after a stage
  python scripts/rl/build_data.py --redo annotate         # recompute from a stage onwards
  python scripts/rl/build_data.py --filter-mode none      # skip rollout difficulty filtering
  python scripts/rl/build_data.py --refresh-source msd_volumes   # reload one source (e.g. after changing its
                                                          # config); later stages reuse what they can
Stages: sources -> images -> dedup -> compose -> knowledge -> annotate -> export
The knowledge stage calls the text-only generator API (configs/rl.yaml: api.generator, key in $RL_API_KEY); it is
skipped when no generator model is set. The annotate stage needs the frozen base model served at
configs/rl.yaml: verifier.base_urls.
Outputs (configs/rl.yaml: out_dir): train.parquet, val.parquet, optional dev.parquet,
train_items.jsonl, stats.json, and dedup_report.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from twi.backends import build_backend  # noqa: E402
from twi.config import CONFIG_DIR, deep_update, load_all, load_yaml, model_config, resolve_output  # noqa: E402
from twi.rl.api import build_client  # noqa: E402
from twi.rl.data import read_items, write_items  # noqa: E402
from twi.rl.data.annotate import annotate, keep  # noqa: E402
from twi.rl.data.compose import compose  # noqa: E402
from twi.rl.data.dedup import benchmark_index, dedup_items  # noqa: E402
from twi.rl.data.export import write_verl  # noqa: E402
from twi.rl.data.images import materialize  # noqa: E402
from twi.rl.data.knowledge import synthesize  # noqa: E402
from twi.rl.data.sources import LOADERS, load_sources  # noqa: E402
from twi.rl.data.split import (apply_caps, grouped_split, holdout, image_overlap, mix_stats,  # noqa: E402
                               near_duplicate_links, reuse_annotations)
from twi.utils.io import write_json  # noqa: E402

SOURCE_TAG = {"msd_volumes": "volumes"}   # loader name -> RLItem.source when they differ
STAGES = ["sources", "images", "dedup", "compose", "knowledge", "annotate", "export"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--until", choices=STAGES, default="export")
    ap.add_argument("--redo", choices=STAGES, default=None)
    ap.add_argument("--filter-mode", choices=["none", "rollout"], default=None)
    ap.add_argument("--val-ratio", type=float, default=None, help="default: configs/rl.yaml split.val_ratio")
    ap.add_argument("--refresh-source", nargs="+", default=[],
                    help="reload these sources (configs/rl.yaml: sources keys) into the cached sources stage")
    ap.add_argument("--regen-knowledge", action="store_true",
                    help="call the generator again instead of reusing knowledge_items.jsonl")
    ap.add_argument("--image-field", choices=["path", "bytes"], default="path",
                    help="verl images column: file paths (small parquet) or embedded bytes")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    cfg = load_all()
    rl = load_yaml(Path(os.environ.get("TWI_CONFIG_DIR") or CONFIG_DIR) / "rl.yaml")
    out = resolve_output(rl["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    redo_from = STAGES.index(args.redo) if args.redo else len(STAGES)

    def cached(stage: str):
        p = out / f"stage_{stage}.jsonl"
        return p if p.exists() and STAGES.index(stage) < redo_from else None

    def done(stage: str) -> bool:
        return stage == args.until

    # 1. sources
    p = cached("sources")
    items = read_items(p) if p else load_sources(rl, out / "raw_images")
    if p and args.refresh_source:
        names = set(args.refresh_source)
        unknown = names - set(LOADERS)
        if unknown:
            sys.exit(f"unknown source(s) {sorted(unknown)}; known: {sorted(LOADERS)}")
        old = {SOURCE_TAG.get(n, n) for n in names}
        items = [it for it in items if it.source not in old]
        sub = dict(rl, sources={n: dict(rl["sources"][n], enabled=True) for n in names})
        items += load_sources(sub, out / "raw_images")
        redo_from = min(redo_from, STAGES.index("images"))   # later stages reuse their caches where possible
    write_items(items, out / "stage_sources.jsonl")
    print(f"[sources] {len(items)} items")
    if done("sources"):
        return

    # 2. capped-size image copies
    p = cached("images")
    items = read_items(p) if p else materialize(items, out / "images", rl.get("image_max_edge"), args.workers)
    write_items(items, out / "stage_images.jsonl")
    print(f"[images] {len(items)} items with readable images")
    if done("images"):
        return

    # 3. deduplicate against every benchmark image
    p = cached("dedup")
    if p:
        items = read_items(p)
    else:
        dcfg = rl.get("dedup", {})
        index, counts = benchmark_index(cfg, bool(dcfg.get("include_halves", True)), args.workers)
        items, report = dedup_items(items, index, int(dcfg.get("phash_max_distance", 6)), args.workers)
        write_json(out / "dedup_report.json", {"benchmark_hashes": counts, **report})
        print(f"[dedup] {report}")
    write_items(items, out / "stage_dedup.jsonl")
    if done("dedup"):
        return

    # 4. synthetic multi-image items (from already deduplicated images)
    p = cached("compose")
    if p:
        items = read_items(p)
    else:
        ccfg = rl.get("compose", {})
        extra = compose(items, ccfg) if ccfg.get("enabled", True) else []
        print(f"[compose] {len(extra)} multi-image items")
        items = items + extra
    write_items(items, out / "stage_compose.jsonl")
    if done("compose"):
        return

    # 5. knowledge questions on labelled images (text-only generator; the image itself is never sent)
    p = cached("knowledge")
    if p:
        items = read_items(p)
    else:
        kcfg = rl.get("knowledge", {})
        kcache = out / "knowledge_items.jsonl"
        old_stage = out / "stage_knowledge.jsonl"
        if not kcache.exists() and old_stage.exists() and not args.regen_knowledge:   # runs before this cache existed
            write_items([it for it in read_items(old_stage) if it.source == "knowledge"], kcache)
        if kcache.exists() and not args.regen_knowledge:
            # The cache stores absolute image paths from the build where the questions were generated. Reusing it
            # after moving the build directory used to drop every item because those paths no longer exist; remap
            # by basename when the exact path is gone (images are content-hashed, so the basename is stable).
            have = {p for it in items for p in it.image_paths}
            by_name = {Path(p).name: p for p in have}
            extra = []
            missing = 0
            for it in read_items(kcache):
                remapped = []
                for p in it.image_paths:
                    if p in have:
                        remapped.append(p)
                    elif Path(p).name in by_name:
                        remapped.append(by_name[Path(p).name])
                    else:
                        break
                else:
                    it.image_paths = remapped
                    extra.append(it)
                    continue
                missing += 1
            print(f"[knowledge] reusing {len(extra)} items from {kcache.name} "
                  f"({missing} with an image missing from this build; --regen-knowledge to regenerate)")
        else:
            client = build_client(rl, "generator", cfg) if kcfg.get("enabled", True) else None
            extra = synthesize(items, kcfg, client) if client is not None else []
            if extra:
                write_items(extra, kcache)
            print(f"[knowledge] {len(extra)} items" + ("" if client is not None else " (no api.generator model set)"))
        items = items + extra
    write_items(items, out / "stage_knowledge.jsonl")
    if done("knowledge"):
        return

    # 6. Difficulty filtering with the frozen base model
    fcfg = dict(rl.get("filter", {}))
    mode = args.filter_mode or fcfg.get("mode", "rollout")
    if mode not in {"rollout", "none"}:
        ap.error("filter.mode must be rollout or none")
    p = cached("annotate")
    if p:
        items = read_items(p)
    elif mode != "none":
        prev_file = out / "stage_annotate.jsonl"
        done_items, todo = reuse_annotations(items, read_items(prev_file)) if prev_file.exists() else ([], items)
        print(f"[annotate] {len(done_items)} items reuse an earlier annotation, {len(todo)} to annotate")
        if todo:
            vcfg = rl.get("verifier", {})
            base = model_config(cfg, vcfg["model"])
            urls = list(vcfg.get("base_urls") or []) or [base["base_url"]]
            backends = [build_backend(deep_update(base, {"base_url": u})) for u in urls]
            todo = annotate(todo, backends, int(fcfg.get("k", 8)), int(fcfg.get("workers", 64)))
        items = done_items + todo
    write_items(items, out / "stage_annotate.jsonl")
    band = tuple(fcfg.get("keep_pass_rate", [0.125, 0.875]))
    kept = [it for it in items if keep(it, mode, band)]
    in_band = [it for it in kept if keep(it, mode, band, False)]
    step_only = [it for it in kept if not keep(it, mode, band, False)]
    frac = float(fcfg.get("max_step_only_frac", 0.3))
    cap = int(frac * len(in_band) / max(1e-9, 1 - frac))
    if len(step_only) > cap:     # outcome-saturated items: kept for the step terms, but not allowed to dominate
        random.Random(int(rl.get("seed", 0))).shuffle(step_only)
        step_only = step_only[:cap]
    kept = in_band + step_only
    for it in step_only:
        it.meta["kept_for_steps"] = True
    print(f"[annotate] mode={mode}: kept {len(kept)} / {len(items)} "
          f"({len(in_band)} in the pass-rate band, {len(step_only)} outside it with varying step terms)")
    if done("annotate"):
        return

    # 7. held-out dev datasets, final mix, split (grouped by image and near-duplicate) and export
    seed = int(rl.get("seed", 0))
    scfg = rl.get("split") or {}
    kept, dev = holdout(kept, scfg.get("holdout") or {}, seed)
    if dev:
        print(f"[dev] {len(dev)} items from held-out datasets: "
              + ", ".join(sorted({str(it.meta.get('dataset')) for it in dev}))[:400])
    before = mix_stats(kept)
    kept, dropped = apply_caps(kept, dict((rl.get("mix") or {}).get("max_per_source") or {}), seed)
    if dropped:
        print(f"[mix] capped {dropped}; multi-image share {before['multi_image_share']:.1%} -> "
              f"{mix_stats(kept)['multi_image_share']:.1%}")
    ratio = args.val_ratio if args.val_ratio is not None else float(scfg.get("val_ratio", 0.02))
    links = []
    if scfg.get("group_near_duplicates", True):
        links = near_duplicate_links([p for it in kept for p in it.image_paths], int(scfg.get("near_distance", 3)),
                                     args.workers, out / "image_phash.json")
        print(f"[split] {len(links)} near-duplicate image pairs grouped together")
    train, val = grouped_split(kept, ratio, seed, bool(scfg.get("group_by_image", True)), links)
    overlap = image_overlap(train, val)
    print(f"[split] train {len(train)} / val {len(val)}; val images also in train: "
          + ", ".join(f"{k} {v:.0%}" for k, v in overlap.items()))
    write_items(train, out / "train_items.jsonl")
    write_items(val, out / "val_items.jsonl")
    write_verl(train, out / "train.parquet", args.image_field)
    write_verl(val, out / "val.parquet", args.image_field)
    if dev:
        write_items(dev, out / "dev_items.jsonl")
        write_verl(dev, out / "dev.parquet", args.image_field, prefix="twi_dev_")
    stats = {
        "n_train": len(train), "n_val": len(val), "n_dev": len(dev),
        "dev_datasets": sorted({str(it.meta.get("dataset")) for it in dev}),
        "by_source": dict(Counter(it.source for it in train)),
        "by_n_images": dict(Counter(it.n_images for it in train)),
        "by_template": dict(Counter(it.meta.get("template", "-") for it in train)),
        "filter_mode": mode, "pass_rate_band": band,
        "kept_for_steps": sum(bool(it.meta.get("kept_for_steps")) for it in train),
        "capped": dropped, "multi_image_share": mix_stats(train)["multi_image_share"],
        "val_by_source": dict(Counter(it.source for it in val)), "val_image_overlap": overlap,
    }
    write_json(out / "stats.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
