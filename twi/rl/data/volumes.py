"""Same-patient multi-slice questions from 3D volumes with segmentation masks (Medical Segmentation Decathlon).

Per-slice truth comes from the masks, not from any model:
  volume_presence : K axial slices of one volume; options assign "<lesion>" / "no <lesion>" to every image
  volume_largest  : K slices that all contain the lesion; which image shows the largest lesion
  volume_sequence : one brain slice shown in its MRI sequences; options assign a sequence name to every image
  volume_count    : K slices; in how many is the lesion visible (aggregation across slices)
Volumes are reoriented to canonical RAS and slices are shown in radiological convention (anterior up, the
patient's right on the image's left), the orientation the policy will meet in benchmark images. Laterality is
still not asked: a wrong affine would mirror a whole volume, and the truth would then be systematically wrong.
Expected layout: <root>/<Task>/imagesTr/*.nii.gz and labelsTr/*.nii.gz (MSD).
"""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .items import RLItem

LETTERS = "ABCDEFGH"


def _to_uint8(sl: np.ndarray, window: Optional[Sequence[float]]) -> np.ndarray:
    sl = sl.astype(np.float32)
    if window:
        level, width = float(window[0]), float(window[1])
        lo, hi = level - width / 2, level + width / 2
    else:
        nz = sl[sl > 0]
        lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99)) if nz.size else (float(sl.min()), float(sl.max()))
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((sl - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def radiological(axial: np.ndarray) -> np.ndarray:
    """Axial slice of a canonical (RAS) volume, indexed [x, y], as a display image: rows run anterior to
    posterior, columns run from the patient's right to left."""
    return np.ascontiguousarray(np.fliplr(np.rot90(axial)))


def _save(arr2d: np.ndarray, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        Image.fromarray(radiological(arr2d)).convert("RGB").save(path)
    return str(path)


def load_canonical(path: Path) -> np.ndarray:
    """Voxel array of a NIfTI file reoriented to RAS (axes: patient left->right, posterior->anterior,
    inferior->superior); extra (channel) axes are kept."""
    import nibabel as nib

    return np.asarray(nib.as_closest_canonical(nib.load(str(path))).dataobj)


def right_sided(mask: np.ndarray, labels: Sequence[int]) -> Optional[bool]:
    """Whether the centroid of `labels` lies on the patient's right in a RAS mask (None if absent)."""
    xs = np.nonzero(np.isin(mask, list(labels)))[0]
    return None if xs.size == 0 else bool(xs.mean() > (mask.shape[0] - 1) / 2)


def _render_options(rng: random.Random, gold: Tuple[str, ...], values: Sequence[str], n_options: int = 5
                    ) -> Optional[Tuple[Dict[str, str], str, Dict[str, List[str]]]]:
    k = len(gold)
    cands = set()
    for _ in range(100):
        a = list(gold)
        if rng.random() < 0.5 and k > 1:
            i, j = rng.sample(range(k), 2)
            a[i], a[j] = a[j], a[i]
        else:
            i = rng.randrange(k)
            a[i] = rng.choice([v for v in values if v != a[i]])
        if tuple(a) != gold:
            cands.add(tuple(a))
        if len(cands) >= n_options - 1:
            break
    if len(cands) < 2:
        return None
    opts = [gold] + rng.sample(sorted(cands), min(n_options - 1, len(cands)))
    rng.shuffle(opts)
    render = lambda o: "; ".join(f"Image {i + 1}: {v}" for i, v in enumerate(o))  # noqa: E731
    return ({LETTERS[i]: render(o) for i, o in enumerate(opts)}, LETTERS[opts.index(gold)],
            {LETTERS[i]: list(o) for i, o in enumerate(opts)})


def _lesion_area(mask: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    return np.isin(mask, list(labels)).sum(axis=(0, 1))


def items_from_volume(rng: random.Random, task: str, tcfg: Dict[str, Any], case: str, image: np.ndarray,
                      mask: np.ndarray, out_dir: Path, per_volume: int) -> List[RLItem]:
    """image: (H, W, D) or (H, W, D, C); mask: (H, W, D) integer labels."""
    lesion = str(tcfg["lesion"])
    modality = str(tcfg["modality"])
    channels = tcfg.get("channels")
    main_c = int(tcfg.get("main_channel", 0))
    vol = image[..., main_c] if image.ndim == 4 else image
    area = _lesion_area(mask, tcfg.get("lesion_labels", [1]))
    min_px = int(tcfg.get("min_lesion_pixels", 50))
    depth = vol.shape[2]
    body = [z for z in range(int(depth * 0.15), int(depth * 0.85))]
    pos = [z for z in body if area[z] >= min_px]
    neg = [z for z in body if area[z] == 0]
    if organ_labels := tcfg.get("organ_labels"):
        organ = np.isin(mask, list(organ_labels)).sum(axis=(0, 1))
        neg = [z for z in neg if organ[z] >= min_px]  # negative slices still show the organ
    out: List[RLItem] = []
    base_meta = {"dataset": f"MSD/{task}", "modality": modality, "modality_gold": modality, "case": case}

    def slice_path(z: int, c: Optional[int] = None) -> str:
        arr = image[:, :, z, c] if c is not None else vol[:, :, z]
        suffix = f"_c{c}" if c is not None else ""
        return _save(_to_uint8(arr, tcfg.get("window")), out_dir / task / f"{case}_z{z}{suffix}.png")

    templates = list(tcfg.get("templates", ["volume_presence", "volume_largest", "volume_count"]))
    for n in range(per_volume):
        t = templates[n % len(templates)]
        k = rng.randint(2, 4)
        if t == "volume_presence" and pos and neg:
            n_pos = rng.randint(1, min(k - 1, len(pos)))
            zs = rng.sample(pos, n_pos) + rng.sample(neg, min(k - n_pos, len(neg)))
            rng.shuffle(zs)
            gold = tuple(lesion if z in pos else f"no {lesion}" for z in zs)
            r = _render_options(rng, gold, [lesion, f"no {lesion}"])
            if r is None:
                continue
            options, ans, opt_labels = r
            q = (f"The images are axial {modality} slices of the same patient. Which option correctly states, for each "
                 f"image, whether a {lesion} is visible?")
            out.append(RLItem(f"vol_{task}_{case}_{n}", "volumes", q, options, ans, [slice_path(z) for z in zs],
                              {**base_meta, "template": "volume_presence", "frame_labels": list(gold),
                               "label_set": [lesion, f"no {lesion}"], "option_labels": opt_labels}))
        elif t == "volume_count" and pos and neg:
            m = rng.randint(0, min(k, len(pos)))
            if k - m > len(neg):
                continue
            zs = rng.sample(pos, m) + rng.sample(neg, k - m)
            rng.shuffle(zs)
            options = {LETTERS[i]: str(i) for i in range(k + 1)}
            q = (f"The images are axial {modality} slices of the same patient. In how many of them is a {lesion} "
                 "visible?")
            gold = [lesion if z in pos else f"no {lesion}" for z in zs]
            out.append(RLItem(f"vol_{task}_{case}_{n}", "volumes", q, options, LETTERS[m],
                              [slice_path(z) for z in zs],
                              {**base_meta, "template": "volume_count", "frame_labels": gold,
                               "label_set": [lesion, f"no {lesion}"], "target_label": lesion}))
        elif t == "volume_largest" and len(pos) >= k:
            zs = sorted(rng.sample(pos, k), key=lambda z: -area[z])
            if area[zs[0]] < 1.5 * area[zs[1]]:
                continue  # the largest must be clearly largest
            rng.shuffle(zs)
            biggest = max(range(k), key=lambda i: area[zs[i]])
            options = {LETTERS[i]: f"Image {i + 1}" for i in range(k)}
            q = (f"The images are axial {modality} slices of the same patient, each showing a {lesion}. In which image "
                 f"is the {lesion} largest?")
            out.append(RLItem(f"vol_{task}_{case}_{n}", "volumes", q, options, LETTERS[biggest],
                              [slice_path(z) for z in zs],
                              {**base_meta, "template": "volume_largest", "frame_labels": [lesion] * k,
                               "label_set": [lesion, f"no {lesion}"]}))
        elif t == "volume_sequence" and channels and image.ndim == 4 and pos:
            z = rng.choice(pos)
            cs = list(range(len(channels)))
            rng.shuffle(cs)
            gold = tuple(str(channels[c]) for c in cs)
            r = _render_options(rng, gold, [str(c) for c in channels])
            if r is None:
                continue
            options, ans, opt_labels = r
            q = ("The images show the same axial brain MRI slice acquired with different sequences. Which option "
                 "correctly identifies the sequence of each image?")
            out.append(RLItem(f"vol_{task}_{case}_{n}", "volumes", q, options, ans,
                              [slice_path(z, c) for c in cs],
                              {**base_meta, "template": "volume_sequence", "frame_labels": list(gold),
                               "label_set": [str(c) for c in channels], "option_labels": opt_labels}))
    return out


def load_msd_volumes(cfg: Dict[str, Any], rng: random.Random, image_store: Path, **_: Any) -> List[RLItem]:
    if importlib.util.find_spec("nibabel") is None:  # pragma: no cover
        raise RuntimeError("pip install nibabel to build volume items")
    root = Path(cfg["root"])
    items: List[RLItem] = []
    for task, tcfg in (cfg.get("tasks") or {}).items():
        img_dir, lab_dir = root / task / "imagesTr", root / task / "labelsTr"
        cases = sorted(p for p in img_dir.glob("*.nii*") if not p.name.startswith("._"))
        rng.shuffle(cases)
        n_task = n_flipped = 0
        for p in cases[: int(cfg.get("max_volumes_per_task", 150))]:
            lab = lab_dir / p.name
            if not lab.exists():
                continue
            try:
                image = load_canonical(p)
                mask = load_canonical(lab).astype(np.int16)
            except Exception as e:
                print(f"[volumes] {p.name}: {e}")
                continue
            if image.shape[:3] != mask.shape:
                print(f"[volumes] {p.name}: image {image.shape} and mask {mask.shape} differ after reorientation")
                continue
            # anatomy check of the affine: e.g. the liver must lie on the patient's right
            if (chk := tcfg.get("right_sided_labels")) and right_sided(mask, chk) is False:
                n_flipped += 1
                continue
            case = p.name.split(".")[0]
            got = items_from_volume(rng, task, tcfg, case, image, mask, image_store / "volumes_rad",
                                    int(cfg.get("items_per_volume", 3)))
            items += got
            n_task += len(got)
        print(f"[volumes] {task}: {n_task} items" + (f"; {n_flipped} volumes dropped (organ on the wrong side, "
                                                      "suspect affine)" if n_flipped else ""))
    return items
