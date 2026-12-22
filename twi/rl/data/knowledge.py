"""Knowledge questions grounded in labelled images (symptom / cause / treatment / prognosis / function).

For each gold label (e.g. "diabetic retinopathy" on fundus photographs) a text-only API call writes multiple-choice
questions whose answer requires recognising the finding and applying medical knowledge, in the way M3CoTBench
builds its knowledge tasks from dataset labels. The image's label becomes the truth of the <conclusion> step, so
the policy gets credit for the perception step even when the knowledge step fails, and vice versa.
"""
from __future__ import annotations

import random
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .items import RLItem

LETTERS = "ABCDEFGH"
QUESTION_TYPES = ("symptom", "cause", "treatment or next action", "prognosis or complication", "function or mechanism")

PROMPT = (
    "You write exam questions for medical image interpretation.\n"
    "An image of type '{modality}' shows a confirmed finding: '{label}'.\n"
    "Write {n} single-choice questions about this patient's condition, one of each of these types: {types}.\n"
    "Rules:\n"
    "- Answering must require recognising the finding in the image AND medical knowledge about it.\n"
    "- Never name or paraphrase the finding in the question or in the correct option; refer to it as "
    "'the condition shown' or 'the abnormality in the image'.\n"
    "- 4 or 5 options, exactly one correct; distractors must be correct for other plausible findings.\n"
    "- Skip a type if it does not apply to this finding.\n"
    'Return only JSON: {{"questions": [{{"type": ..., "question": ..., "options": [...], "answer_index": 0}}]}}'
)

# answer-key check: an independent call answers the question from the label alone; disagreement drops the question
VERIFY_PROMPT = (
    "A patient's {modality} image shows: {label}.\n{question}\n{options}\n"
    "Reply with the letter of the single best option only."
)


def _groups(items: Sequence[RLItem], question_types: Sequence[str]) -> Dict[Tuple[str, str], List[RLItem]]:
    types = {t.lower() for t in question_types}
    g: Dict[Tuple[str, str], List[RLItem]] = defaultdict(list)
    for it in items:
        qt = str(it.meta.get("question_type") or "").lower()
        if it.source == "omnimedvqa" and it.n_images == 1 and it.meta.get("label") and (not types or qt in types):
            g[(str(it.meta.get("dataset")), str(it.meta["label"]).strip())].append(it)
    return dict(g)


def _valid(q: Dict[str, Any], label: str) -> Optional[Tuple[str, List[str], int]]:
    question = str(q.get("question") or "").strip()
    opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
    try:
        idx = int(q.get("answer_index"))
    except (TypeError, ValueError):
        return None
    if not question or not 4 <= len(opts) <= 5 or not 0 <= idx < len(opts):
        return None
    if len({o.lower() for o in opts}) != len(opts):
        return None
    leak = re.compile(r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(label.lower()))
    if leak.search(question.lower()) or leak.search(opts[idx].lower()):
        return None
    return question, opts, idx


def synthesize(items: Sequence[RLItem], cfg: Dict[str, Any], client: Any) -> List[RLItem]:
    """cfg: question_types (source OmniMedVQA types), max_labels, questions_per_label, images_per_question,
    verify (answer-key check, default on), seed."""
    rng = random.Random(int(cfg.get("seed", 0)))
    groups = _groups(items, cfg.get("question_types", ["Disease Diagnosis", "Lesion Grading"]))
    keys = sorted(groups)
    rng.shuffle(keys)
    keys = keys[: int(cfg.get("max_labels", 400))]
    n_q = int(cfg.get("questions_per_label", 5))
    labels_by_dataset: Dict[str, List[str]] = defaultdict(list)
    for ds, lab in groups:
        labels_by_dataset[ds].append(lab)

    def ask(key: Tuple[str, str]) -> Tuple[Tuple[str, str], List[Dict[str, Any]]]:
        ds, label = key
        modality = str(groups[key][0].meta.get("modality") or "medical image")
        types = ", ".join(QUESTION_TYPES[:n_q])
        try:
            obj = client.chat_json(PROMPT.format(modality=modality, label=label, n=n_q, types=types),
                                   max_tokens=2048, temperature=0.7)
        except Exception as e:
            print(f"[knowledge] {label}: {type(e).__name__}: {e}")
            return key, []
        qs = obj.get("questions") if isinstance(obj, dict) else obj
        return key, [q for q in (qs or []) if isinstance(q, dict)]

    def agrees(cand: Tuple[Tuple[str, str], Dict[str, Any], str, List[str], int]) -> bool:
        (ds, label), _, question, opts, idx = cand
        modality = str(groups[(ds, label)][0].meta.get("modality") or "medical")
        listing = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
        try:
            out = client.chat(VERIFY_PROMPT.format(modality=modality, label=label, question=question,
                                                   options=listing), max_tokens=5, temperature=0.0)
        except Exception as e:
            print(f"[knowledge] verify: {type(e).__name__}: {e}")
            return False
        m = re.match(r"\W*([A-H])\b", out.strip())
        return bool(m) and m.group(1) == LETTERS[idx]

    workers = int(getattr(client, "max_concurrency", 8))
    cands = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key, qs in pool.map(ask, keys):
            for q in qs:
                ok = _valid(q, key[1])
                if ok is not None:
                    cands.append((key, q) + ok)
        if cfg.get("verify", True):
            n0 = len(cands)
            cands = [c for c, keep in zip(cands, pool.map(agrees, cands)) if keep]
            print(f"[knowledge] answer-key check kept {len(cands)} / {n0} questions")

    out: List[RLItem] = []
    for (ds, label), q, question, opts, idx in cands:
        order = list(range(len(opts)))
        rng.shuffle(order)
        options = {LETTERS[i]: opts[j] for i, j in enumerate(order)}
        gold = LETTERS[order.index(idx)]
        images = groups[(ds, label)]
        for img_item in rng.sample(images, min(len(images), int(cfg.get("images_per_question", 2)))):
            out.append(RLItem(
                f"know_{len(out)}", "knowledge", question, options, gold, list(img_item.image_paths),
                {"template": "knowledge", "dataset": ds, "question_type": str(q.get("type") or ""),
                 "modality": img_item.meta.get("modality"), "modality_gold": img_item.meta.get("modality"),
                 "label": label, "conclusion_gold": label, "conclusion_set": sorted(labels_by_dataset[ds]),
                 "parts": [img_item.uid], "generator": getattr(client, "model", None)}))
    return out
