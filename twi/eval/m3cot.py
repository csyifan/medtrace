"""M3CoTBench evaluation following the official protocol.

Accuracy   : official `gpt_judge_match` (evaluation/scripts/accuracy.py), averaged over GPT-4o and Llama-3.3-70B
Correctness: official recall / precision prompts (evaluation/prompt/*.txt) judged by GPT-4o, aggregated as in
             evaluation/final_score/{recall,precision,correctness}.py
Consistency: official step-order prompt (evaluation/scripts/reasoning_analyzer.py) judged by GPT-4o and
             Gemini 2.5 Pro; mode-path LCS similarity per analysis type as in lcs_analyzer.py, averaged
Impact     : Acc(method) - Acc(direct);  Latency L = T_method / T_direct;  Efficiency E = matched steps / T_method
All judge outputs are cached per item, so re-running only pays for new items.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data.sample import Sample
from ..utils.io import dedup_latest, read_json, read_jsonl, write_json
from .stats import bootstrap_ci

TARGET_STEP_TYPES = ["modality or examination types", "image feature description", "key conclusions",
                     "additional analysis"]
_ORDER_KEYS = [("modality_order", "modality"), ("feature_order", "observation"),
               ("conclusion_order", "conclusion"), ("others_order", "knowledge")]


# =========================================================================== judge client

class JudgeClient:
    def __init__(self, name: str, cfg: Dict[str, Any]):
        from openai import OpenAI

        self.name = name
        self.model = cfg["model"]
        self.base_url = cfg["base_url"].rstrip("/")
        key = os.environ.get(cfg.get("api_key_env") or "", "") or cfg.get("api_key", "")
        if not key:
            raise RuntimeError(f"judge {name}: set {cfg.get('api_key_env')}")
        self.api_key = key
        self.client = OpenAI(base_url=self.base_url, api_key=key, timeout=300, max_retries=0)

    def chat(self, messages: List[Dict[str, Any]], max_tokens: Optional[int] = None,
             temperature: Optional[float] = None, retries: int = 6) -> str:
        kw: Dict[str, Any] = {"model": self.model, "messages": messages}
        if max_tokens is not None:
            kw["max_tokens"] = max_tokens
        if temperature is not None:
            kw["temperature"] = temperature
        last = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(**kw)
                return resp.choices[0].message.content or ""
            except Exception as e:
                last = e
                time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"judge {self.name} failed: {last}")


def _cached(path: Path, fn: Callable[[], Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Cached judge call; failures are not cached (returns None) so a re-run retries them."""
    if path.exists():
        try:
            return read_json(path)
        except Exception:
            pass
    try:
        out = fn()
    except Exception as e:
        print(f"[judge] {path.name}: {type(e).__name__}: {e}")
        return None
    write_json(path, out)
    return out


def _parallel(items: Sequence[Any], fn: Callable[[Any], Any], workers: int) -> List[Any]:
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


# =========================================================================== official-style parsing

def official_extract_array(text: Optional[str]) -> Optional[list]:
    """Same procedure as final_score/{recall,precision}.py: escape backslashes, take the first bracket-balanced
    [...] span, repair it, parse non-strictly."""
    if not text:
        return None
    t = text.replace("\\", "\\\\")
    start = t.find("[")
    if start == -1:
        return None
    depth, end = 0, -1
    for i in range(start, len(t)):
        if t[i] == "[":
            depth += 1
        elif t[i] == "]":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end == -1:
        return None
    frag = t[start:end + 1]
    try:
        from json_repair import repair_json

        frag = repair_json(frag)
    except ImportError:
        pass
    try:
        out = json.loads(frag, strict=False)
    except Exception:
        return None
    return out if isinstance(out, list) else None


def parse_order_json(text: str) -> Optional[Dict[str, Any]]:
    """Same procedure as reasoning_analyzer.py: strip code fences, take the first '{' .. last '}' span."""
    if not text:
        return None
    c = re.sub(r"```json\s*", "", text.strip())
    c = re.sub(r"```\s*$", "", c).strip()
    a, b = c.find("{"), c.rfind("}")
    if a != -1 and b > a:
        c = c[a:b + 1]
    for cand in (c, re.sub(r"[\x00-\x1f\x7f-\x9f]", "", c)):
        try:
            return json.loads(cand)
        except Exception:
            continue
    return None


def reasoning_path(order: Dict[str, Any]) -> List[str]:
    pairs = []
    for key, name in _ORDER_KEYS:
        try:
            v = int(order.get(key) or 0)
        except (TypeError, ValueError):
            v = 0
        if v > 0:
            pairs.append((v, name))
    return [n for _, n in sorted(pairs, key=lambda x: x[0])]


def lcs(a: Sequence[str], b: Sequence[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def path_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return lcs(a, b) / max(len(a), len(b))


def consistency_score(paths: Dict[str, List[str]], types: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Per analysis type: weighted similarity of every path to the most common path; then mean over types."""
    groups: Dict[str, List[Tuple[str, ...]]] = defaultdict(list)
    for uid, p in paths.items():
        t = types.get(uid)
        if t:
            groups[t].append(tuple(p))
    per_type = {}
    for t, ps in groups.items():
        counts = Counter(ps)
        mode = list(counts.most_common(1)[0][0])
        per_type[t] = {"n": len(ps), "mode_path": mode,
                       "similarity": sum(path_similarity(mode, list(p)) * c for p, c in counts.items()) / len(ps)}
    overall = float(np.mean([v["similarity"] for v in per_type.values()])) if per_type else None
    return {"overall": overall, "by_type": per_type}


# =========================================================================== evaluator

class M3CoTEvaluator:
    def __init__(self, official: Any, judges_cfg: Dict[str, Any], samples: List[Sample], cache_dir: Path,
                 workers: int = 16):
        self.official = official
        self.jcfg = judges_cfg
        self.samples = {s.uid: s for s in samples}
        self.cache = Path(cache_dir)
        self.workers = workers
        self._clients: Dict[str, JudgeClient] = {}
        self._acc_mods: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def client(self, name: str) -> JudgeClient:
        with self._lock:
            if name not in self._clients:
                self._clients[name] = JudgeClient(name, self.jcfg["judges"][name])
            return self._clients[name]

    # ------------------------------------------------------------------ accuracy
    def accuracy(self, records: List[Dict[str, Any]], run_key: str, judge: str) -> Dict[str, Optional[bool]]:
        cl = self.client(judge)
        with self._lock:
            if judge not in self._acc_mods:
                self._acc_mods[judge] = self.official.accuracy_module(re.sub(r"\W", "_", judge), cl.base_url,
                                                                      cl.api_key)
        mod = self._acc_mods[judge]

        def one(rec: Dict[str, Any]) -> Tuple[str, Optional[bool]]:
            s = self.samples[rec["uid"]]
            pred = (rec.get("prediction") or "").strip()
            if rec.get("status") != "success":
                pred = pred or "Final failure"
            if not pred:
                return rec["uid"], None  # the official script skips empty predictions

            def call() -> Dict[str, Any]:
                for _ in range(3):
                    match, final = mod.gpt_judge_match(s.raw_question, s.gold.get("answer", ""), pred, cl.model)
                    if match is not None:
                        return {"match": match, "final_answer": final}
                    time.sleep(2)
                raise RuntimeError("judge returned no verdict")

            res = _cached(self.cache / "accuracy" / judge / run_key / f"{rec['uid']}.json", call)
            m = None if res is None else res.get("match")
            return rec["uid"], (None if m is None else bool(m))

        return dict(_parallel(records, one, self.workers))

    # ------------------------------------------------------------------ correctness (recall / precision)
    def _gold_steps(self, s: Sample) -> Dict[str, Optional[str]]:
        st = s.gold.get("steps", {})
        return {"solution1": st.get("modality"), "solution2": st.get("feature"),
                "solution3": st.get("key_conclusion"), "solution4": st.get("additional_analysis")}

    def steps(self, records: List[Dict[str, Any]], run_key: str, kind: str) -> Dict[str, Dict[str, Any]]:
        judge = self.jcfg["m3cot"]["step_judge"]
        cl = self.client(judge)
        template = self.official.judge_prompt(kind)
        max_tokens = int(self.jcfg["m3cot"].get("step_max_tokens", 4096))

        def one(rec: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
            s = self.samples[rec["uid"]]
            gold = self._gold_steps(s)
            nonempty = {k: v for k, v in gold.items() if v is not None and str(v).strip()}
            if kind == "recall":
                gt = [{"step_index": i, "content": str(nonempty[k]).strip()} for i, k in enumerate(sorted(nonempty))]
            else:
                gt = [str(v).strip() for v in nonempty.values()]
            prompt = template.format(question=s.raw_question, answer=s.gold.get("answer", ""),
                                     solution=rec.get("prediction") or "", gt_annotation=json.dumps(gt))

            def call() -> Dict[str, Any]:
                out = cl.chat([{"role": "user", "content": [{"type": "text", "text": prompt}]}],
                              max_tokens=max_tokens, temperature=0)
                return {"valid_outputs": out}

            cached = _cached(self.cache / kind / judge / run_key / f"{rec['uid']}.json", call)
            steps = official_extract_array(cached["valid_outputs"]) if cached else None
            if steps is None:
                return rec["uid"], {"ok": False}
            if kind == "recall":
                total = len(nonempty)
                if total == 0:
                    return rec["uid"], {"ok": False}
                steps = (steps + [{}] * total)[:total]
                matched = sum(1 for st in steps if isinstance(st, dict) and st.get("judgment") == "Matched")
                return rec["uid"], {"ok": True, "recall": matched / total, "matched": matched, "total": total}
            kept = [st for st in steps if isinstance(st, dict) and st.get("step_type") in TARGET_STEP_TYPES]
            match = sum(1 for st in kept if st.get("judgment") == "Match")
            return rec["uid"], {"ok": True, "precision": (match / len(kept)) if kept else 0.0, "n_steps": len(kept),
                                "n_match": match}

        return dict(_parallel(records, one, self.workers))

    # ------------------------------------------------------------------ consistency
    def orders(self, records: List[Dict[str, Any]], run_key: str, judge: str) -> Dict[str, List[str]]:
        cl = self.client(judge)

        def one(rec: Dict[str, Any]) -> Tuple[str, Optional[List[str]]]:
            s = self.samples[rec["uid"]]
            sys_prompt = self.official.order_system_prompt(s.raw_question)

            def call() -> Dict[str, Any]:
                out = cl.chat([{"role": "system", "content": sys_prompt},
                               {"role": "user", "content": rec.get("prediction") or ""}])
                return {"raw": out}

            cached = _cached(self.cache / "order" / judge / run_key / f"{rec['uid']}.json", call)
            parsed = parse_order_json(cached["raw"]) if cached else None
            return rec["uid"], (reasoning_path(parsed) if parsed else None)

        return {u: p for u, p in _parallel(records, one, self.workers) if p is not None}

    # ------------------------------------------------------------------ full evaluation
    def evaluate(self, run_path: Path, direct_path: Optional[Path], do_steps: bool = True,
                 do_consistency: bool = True) -> Dict[str, Any]:
        run_key = _run_key(run_path)
        records = [r for r in dedup_latest(read_jsonl(run_path)) if r["uid"] in self.samples]
        acc_judges = list(self.jcfg["m3cot"]["accuracy_judges"])
        res: Dict[str, Any] = {"run": str(run_path), "n_records": len(records),
                               "n_failed": sum(r.get("status") != "success" for r in records)}

        per_judge, per_item = {}, {}
        for j in acc_judges:
            m = self.accuracy(records, run_key, j)
            judged = {u: v for u, v in m.items() if v is not None}
            per_judge[j] = 100.0 * sum(judged.values()) / max(1, len(judged))
            per_item[j] = judged
        res["accuracy_by_judge"] = per_judge
        res["accuracy"] = float(np.mean(list(per_judge.values())))
        main = per_item[acc_judges[0]]
        res["accuracy_ci95_judge0"] = [100 * x for x in bootstrap_ci([float(v) for v in main.values()])]
        res["by_task"] = _by_task(main, self.samples)

        ok = [r for r in records if r.get("status") == "success"]
        t_run = float(sum(r.get("latency_s", 0.0) for r in ok))
        res["time_total_s"] = t_run
        res["mean_calls"] = float(np.mean([r["usage"]["calls"] for r in ok])) if ok else None
        res["mean_completion_tokens"] = float(np.mean([r["usage"]["completion_tokens"] for r in ok])) if ok else None

        if direct_path is not None and Path(direct_path).exists():
            dkey = _run_key(direct_path)
            drecs = [r for r in dedup_latest(read_jsonl(direct_path)) if r["uid"] in self.samples]
            d_judge = {}
            d_item = {}
            for j in acc_judges:
                m = {u: v for u, v in self.accuracy(drecs, dkey, j).items() if v is not None}
                d_judge[j] = 100.0 * sum(m.values()) / max(1, len(m))
                d_item[j] = m
            res["direct_accuracy"] = float(np.mean(list(d_judge.values())))
            res["direct_accuracy_by_judge"] = d_judge
            res["impact"] = res["accuracy"] - res["direct_accuracy"]
            res["per_item_direct"] = d_item[acc_judges[0]]
            t_direct = float(sum(r.get("latency_s", 0.0) for r in drecs if r.get("status") == "success"))
            res["time_direct_s"] = t_direct
            res["latency_L"] = t_run / t_direct if t_direct > 0 else None

        if do_steps:
            rec = self.steps(records, run_key, "recall")
            prec = self.steps(records, run_key, "precision")
            R = [v["recall"] for v in rec.values() if v.get("ok")]
            Pv = [v["precision"] for v in prec.values() if v.get("ok")]
            p, r = (float(np.mean(Pv)) if Pv else None), (float(np.mean(R)) if R else None)
            res["precision"] = None if p is None else 100 * p
            res["recall"] = None if r is None else 100 * r
            res["f1"] = (100 * 2 * p * r / (p + r)) if p and r else None
            matched = int(sum(v.get("matched", 0) for v in rec.values() if v.get("ok")))
            res["total_matched_steps"] = matched
            res["efficiency_E"] = matched / t_run if t_run > 0 else None
            res["step_parse_failures"] = {"recall": sum(not v.get("ok") for v in rec.values()),
                                          "precision": sum(not v.get("ok") for v in prec.values())}

        if do_consistency:
            types = {u: s.meta.get("task") for u, s in self.samples.items()}
            if not any(types.values()):
                res["consistency"] = None
                res["consistency_note"] = "no analysis_type labels (type.xlsx) available"
            else:
                scores = {}
                for j in self.jcfg["m3cot"]["order_judges"]:
                    scores[j] = consistency_score(self.orders(records, run_key, j), types)
                vals = [v["overall"] for v in scores.values() if v["overall"] is not None]
                res["consistency_by_judge"] = {j: v["overall"] for j, v in scores.items()}
                res["consistency"] = 100 * float(np.mean(vals)) if vals else None
        # per-item verdicts of the first accuracy judge (used by pilots and paired statistics)
        res["per_item"] = main
        return res


def _run_key(path: Path) -> str:
    p = Path(path)
    return f"{p.parent.parent.name}__{p.parent.name}__{p.stem}"


def _by_task(correct: Dict[str, bool], samples: Dict[str, Sample]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[bool]] = defaultdict(list)
    for uid, ok in correct.items():
        groups[str(samples[uid].meta.get("task") or "unknown")].append(ok)
    return {t: {"acc": 100 * float(np.mean(v)), "n": len(v)} for t, v in sorted(groups.items())}


# =========================================================================== export for the official scripts

def export_official(run_path: Path, direct_path: Optional[Path], out_root: Path, name: str) -> Path:
    """Write final_output/<name>/<name>_{cot,direct,summary}.json in the official inference output format."""
    out_dir = Path(out_root) / name
    summary: Dict[str, Any] = {}
    for mode, path in (("cot", run_path), ("direct", direct_path)):
        if path is None or not Path(path).exists():
            continue
        recs = sorted(dedup_latest(read_jsonl(path)), key=lambda r: int(r["uid"]))
        items, stats = [], {"total_successful_time_s": 0.0, "total_wasted_time_s": 0.0,
                            "successful_item_count": 0, "failed_item_count": 0, "total_item_count": len(recs)}
        for r in recs:
            ok = r.get("status") == "success"
            items.append({"index": str(r["uid"]),
                          "prediction": r.get("prediction") if ok else f"Final failure: {r.get('error', '')}",
                          "status": "success" if ok else "failed",
                          "duration_s": r.get("latency_s", 0.0) if ok else 0.0,
                          "attempts": r.get("attempts", 1)})
            if ok:
                stats["total_successful_time_s"] += float(r.get("latency_s", 0.0))
                stats["successful_item_count"] += 1
            else:
                stats["failed_item_count"] += 1
        write_json(out_dir / f"{name}_{mode}.json", items)
        summary[mode] = stats
    write_json(out_dir / f"{name}_summary.json", summary)
    return out_dir
