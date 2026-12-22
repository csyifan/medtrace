"""Step-level rewards from ground truth that the training data carries by construction.

Each item may carry a `truth` record (exported as extra_info["truth_json"]):
  modality      examination type of the images (dataset metadata)
  frames        per-image truth (a label from `label_set`, or free text)
  conclusion    the gold diagnosis / key conclusion (a label from `conclusion_set`, or free text)
  template      single | mapping | which_image | knowledge | volume_* (decides how options follow from readings)
The policy's <modality>, <obs img=K> and <conclusion> are compared with these texts by deterministic matching
(labels, negation, modality synonyms); what matching cannot decide goes to a text-only judge (twi/rl/api.py).
Nothing here looks at the image, so the rewards never depend on the policy's own perception, which prior
diagnostics showed to agree with the policy's errors.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_NEG = ("no", "not", "without", "absence of", "absent", "negative for", "free of", "rule out", "ruled out",
        "unlikely", "never")


def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s or "").lower())).strip()


def _negated(prefix: str) -> bool:
    """True if the text right before a mention ends with a negation cue followed by at most two words."""
    p = prefix.rstrip()
    return any(re.search(r"(?:^|\s)%s(?:\s+\S+){0,2}$" % re.escape(c), p) for c in _NEG)


def read_labels(text: str, label_set: Sequence[str]) -> List[str]:
    """Every candidate label asserted (not negated) in `text`. Negation is scoped to its clause
    ("not normal, likely cataract" asserts cataract only)."""
    hits: List[str] = []
    for clause in re.split(r"[.,;:!?\n]|\bbut\b|\bwhereas\b", str(text or "").lower()):
        t = " " + _norm(clause) + " "
        for lab in label_set:
            l = _norm(lab)
            if not l or lab in hits:
                continue
            for m in re.finditer(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(l), t):
                if not _negated(t[: m.start()]):
                    hits.append(lab)
                    break
    # a label nested in a longer asserted label ("retinopathy" in "diabetic retinopathy") is not a second claim
    return [h for h in hits if not any(h != o and _norm(h) in _norm(o) for o in hits)]


def read_label(text: str, label_set: Sequence[str]) -> Optional[str]:
    """The single candidate label asserted in `text`, or None if none or several are asserted."""
    hits = read_labels(text, label_set)
    return hits[0] if len(set(hits)) == 1 else None


def readings(observations: Sequence[Tuple[int, str]], n_images: int, label_set: Sequence[str]
             ) -> Dict[int, Optional[str]]:
    by_image: Dict[int, List[str]] = {}
    for k, claim in observations:
        by_image.setdefault(k, []).append(claim)
    return {k: read_label(" ; ".join(by_image.get(k, [])), label_set) if k in by_image else None
            for k in range(1, n_images + 1)}


def implied_option(template: str, read: Dict[int, Optional[str]], options: Dict[str, str],
                   target_label: Optional[str] = None,
                   option_labels: Optional[Dict[str, Sequence[str]]] = None) -> Optional[str]:
    """The option the policy's own readings entail, if they determine exactly one."""
    if template == "which_image":
        ks = [k for k, lab in read.items() if lab is not None and _norm(lab) == _norm(target_label)]
        if len(ks) != 1:
            return None
        hits = [o for o, txt in options.items() if _norm(txt) == f"image {ks[0]}"]
        return hits[0] if len(hits) == 1 else None
    if template == "which_images":
        if any(v is None for v in read.values()):
            return None                       # every image must be read for the set to be determined
        ks = [k for k, lab in read.items() if _norm(lab) == _norm(target_label)]
        letters = sorted(o for o, txt in options.items() if any(_norm(txt) == f"image {k}" for k in ks))
        return ", ".join(letters) if letters and len(letters) == len(ks) else None
    if template == "count":
        if any(v is None for v in read.values()):
            return None
        n = sum(_norm(lab) == _norm(target_label) for lab in read.values())
        hits = [o for o, txt in options.items() if _norm(txt) == str(n)]
        return hits[0] if len(hits) == 1 else None
    if template == "pair":
        if any(v is None for v in read.values()):
            return None
        ks = sorted(read)
        same = [(i, j) for a, i in enumerate(ks) for j in ks[a + 1:] if _norm(read[i]) == _norm(read[j])]
        if len(same) != 1:
            return None
        hits = [o for o, txt in options.items() if _norm(txt) == f"images {same[0][0]} and {same[0][1]}"]
        return hits[0] if len(hits) == 1 else None
    if template == "mapping":
        if not option_labels or any(v is None for v in read.values()):
            return None
        claimed = tuple(_norm(read[k]) for k in sorted(read))
        hits = [o for o, labs in option_labels.items() if tuple(_norm(x) for x in labs) == claimed]
        return hits[0] if len(hits) == 1 else None
    if template == "single":
        lab = read.get(1)
        hits = [o for o, txt in options.items() if lab is not None and _norm(txt) == _norm(lab)]
        return hits[0] if len(hits) == 1 else None
    return None


def _json(v: Any, default: Any) -> Any:
    if v is None or v == "":
        return default
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return default
    return v


_MODALITY_SYNONYMS = {
    "ct": ["ct", "computed tomography", "cta", "ct angiography", "cect", "ncct"],
    "mri": ["mri", "mr", "magnetic resonance", "flair", "t1 weighted", "t2 weighted", "t1", "t2", "dwi", "adc"],
    "x-ray": ["x ray", "xray", "radiograph", "radiography", "plain film", "cxr", "mammography", "mammogram"],
    "ultrasound": ["ultrasound", "ultrasonography", "sonography", "sonogram", "doppler", "echocardiography", "us"],
    "fundus photography": ["fundus", "fundus photograph", "fundus photography", "retinal photograph", "color fundus"],
    "oct": ["oct", "optical coherence tomography"],
    "histopathology": ["histology", "histopathology", "histological", "h e", "hematoxylin", "pathology", "biopsy",
                       "microscopy", "microscopic", "whole slide"],
    "endoscopy": ["endoscopy", "endoscopic", "colonoscopy", "gastroscopy", "capsule endoscopy", "laparoscopy",
                  "bronchoscopy", "cystoscopy"],
    "dermoscopy": ["dermoscopy", "dermatoscopy", "dermoscopic", "dermatoscopic", "skin lesion photograph"],
    "pet": ["pet", "positron emission", "scintigraphy", "nuclear medicine", "spect"],
}


def canonical_modality(text: Optional[str]) -> Optional[str]:
    """The single modality family named in `text`, or None if none or several are named."""
    t = " " + _norm(text) + " "
    found = []
    for canon, words in _MODALITY_SYNONYMS.items():
        if any(re.search(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(_norm(w)), t) for w in words):
            found.append(canon)
    return found[0] if len(found) == 1 else None


def load_truth(extra: Dict[str, Any]) -> Dict[str, Any]:
    t = _json(extra.get("truth_json"), None)
    if isinstance(t, dict):
        return t
    # rows exported before truth_json existed
    frames = _json(extra.get("frame_labels_json"), [])
    return {"template": extra.get("template") or "", "frames": frames or None,
            "label_set": _json(extra.get("label_set_json"), []) or None,
            "target_label": extra.get("target_label") or None,
            "option_labels": _json(extra.get("option_labels_json"), None)}


def _statements(observations: Sequence[Tuple[int, str]], n: int) -> Dict[int, List[str]]:
    by: Dict[int, List[str]] = {}
    for k, c in observations:
        if 1 <= k <= n:
            by.setdefault(k, []).append(c)
    return by


def final_reading(statements: Sequence[str], label_set: Optional[Sequence[str]]) -> str:
    """The text an image's reading is judged on. A later statement that asserts a candidate label revises the
    earlier ones (look, re-look, revise), so the last such statement counts; without any, all statements are
    judged together (several lines describing one image)."""
    if label_set:
        for st in reversed(statements):
            if read_labels(st, label_set):
                return st
    return " ; ".join(statements)


def _obs_by_image(observations: Sequence[Tuple[int, str]], n: int,
                  label_set: Optional[Sequence[str]] = None) -> Dict[int, str]:
    return {k: final_reading(v, label_set) for k, v in _statements(observations, n).items()}


def _modality_check(pred: Optional[str], truth: Optional[str]) -> Tuple[Optional[bool], Optional[Triple]]:
    if not truth:
        return None, None
    if not pred:
        return False, None
    cp, ct = canonical_modality(pred), canonical_modality(truth)
    if cp and ct:
        return cp == ct, None
    return None, ("imaging modality or examination type", pred, truth)


JUDGE_MAX_WORDS = 60   # longer statements are not sent to the judge (and earn nothing)


def _label_check(pred: Optional[str], truth: str, label_set: Optional[Sequence[str]], aspect: str
                 ) -> Tuple[Optional[bool], Optional[str], Optional[Triple]]:
    """(decided correctness, label read from pred, judge triple if undecided).
    Asserting several candidate labels is a hedge and counts as wrong, so listing every option never pays."""
    if not pred:
        return False, None, None
    if label_set:
        labs = read_labels(pred, label_set)
        if len(set(labs)) == 1:
            return _norm(labs[0]) == _norm(truth), labs[0], None
        if len(set(labs)) > 1:
            return False, None, None
    elif _norm(pred) == _norm(truth):
        return True, truth, None
    if len(pred.split()) > JUDGE_MAX_WORDS:
        return False, None, None
    return None, None, (aspect, pred, truth)


def distractor(truth: str, label_set: Optional[Sequence[str]]) -> Optional[str]:
    """Another candidate label to test the judge's AGREE against (the first other label, for reproducibility)."""
    others = sorted(str(x) for x in (label_set or []) if _norm(x) != _norm(truth))
    return others[0] if others else None


def contrast(triple: Optional[Triple], label_set: Optional[Sequence[str]]) -> Optional[Triple]:
    """The same statement compared with a wrong label. A statement the judge accepts for the truth and for a wrong
    label is not specific ("an abnormality is visible") and earns nothing, so vague readings cannot pass as right."""
    if triple is None:
        return None
    d = distractor(triple[2], label_set)
    return (triple[0], triple[1], d) if d else None


def pending_triples(parsed: Any, truth: Dict[str, Any]) -> List[Triple]:
    """Comparisons that deterministic matching cannot decide (sent to the text judge), with their contrasts."""
    out: List[Triple] = []
    _, t = _modality_check(parsed.modality, truth.get("modality"))
    if t:
        out.append(t)
    frames = truth.get("frames") or []
    texts = _obs_by_image(parsed.observations, len(frames), truth.get("label_set"))
    for k, g in enumerate(frames, 1):
        _, _, t = _label_check(texts.get(k), str(g), truth.get("label_set"), "finding in this image")
        out += [x for x in (t, contrast(t, truth.get("label_set"))) if x]
    if truth.get("conclusion"):
        _, _, t = _label_check(parsed.conclusion, str(truth["conclusion"]), truth.get("conclusion_set"),
                               "diagnosis or key conclusion")
        out += [x for x in (t, contrast(t, truth.get("conclusion_set"))) if x]
    return out


def step_terms(parsed: Any, options: Dict[str, str], truth: Dict[str, Any],
               verdict: Optional[Callable[[Triple], Optional[bool]]] = None) -> Dict[str, Any]:
    """Per-step correctness against the item's truth; None for steps the item has no truth for.
    frame_ok lists the per-image correctness behind frame_acc.
    `verdict` returns the text judge's decision for an undecided comparison (None = undecided)."""
    judge = verdict or (lambda t: None)

    def decide(ok: Optional[bool], triple: Optional[Triple], label_set: Optional[Sequence[str]] = None) -> bool:
        if ok is not None:
            return ok
        if not (triple and judge(triple)):
            return False
        c = contrast(triple, label_set)
        return not (c and judge(c))          # accepted for a wrong label too: not specific

    res: Dict[str, Any] = {"mod_ok": None, "frame_acc": None, "concl_ok": None, "bound": None, "frame_ok": None}
    if truth.get("modality"):
        res["mod_ok"] = float(decide(*_modality_check(parsed.modality, truth["modality"])))

    frames = [str(x) for x in (truth.get("frames") or [])]
    read: Dict[int, Optional[str]] = {}
    if frames:
        texts = _obs_by_image(parsed.observations, len(frames), truth.get("label_set"))
        per_image: List[float] = []
        for k, g in enumerate(frames, 1):
            ok, lab, t = _label_check(texts.get(k), g, truth.get("label_set"), "finding in this image")
            good = decide(ok, t, truth.get("label_set"))
            per_image.append(float(good))
            read[k] = lab if lab is not None else (g if good else None)
        res["frame_ok"] = per_image
        res["frame_acc"] = sum(per_image) / len(frames)

    concl_label: Optional[str] = None
    if truth.get("conclusion"):
        ok, lab, t = _label_check(parsed.conclusion, str(truth["conclusion"]), truth.get("conclusion_set"),
                                  "diagnosis or key conclusion")
        good = decide(ok, t, truth.get("conclusion_set"))
        res["concl_ok"] = float(good)
        concl_label = lab if lab is not None else (str(truth["conclusion"]) if good else None)

    template = str(truth.get("template") or "")
    implied = None
    if frames and template in ("mapping", "which_image", "which_images", "count", "pair", "single",
                               "volume_presence", "volume_sequence", "volume_count"):
        tmpl = {"volume_presence": "mapping", "volume_sequence": "mapping",
                "volume_count": "count"}.get(template, template)
        implied = implied_option(tmpl, read, options, truth.get("target_label"), truth.get("option_labels"))
    if implied is None and concl_label is not None and template == "single":
        implied = implied_option("single", {1: concl_label}, options)
    if implied is not None:
        res["bound"] = float(parsed.answer == implied)
    return res
