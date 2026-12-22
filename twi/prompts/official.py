"""Official benchmark prompts and helpers, loaded at runtime from the official repositories.

Nothing is copied from those repositories: we import their modules / read their prompt files so that
benchmark prompts, answer parsing and judge prompts stay identical to the published protocol.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import sys
import threading
import types
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

_LOCK = threading.Lock()


def load_module(path: Path, name: str, extra_sys_path: Optional[Path] = None) -> types.ModuleType:
    if not path.exists():
        raise FileNotFoundError(f"official file not found: {path} (check official_repos in configs/paths.yaml)")
    with _LOCK:
        if name in sys.modules:
            return sys.modules[name]
        added = False
        if extra_sys_path is not None and str(extra_sys_path) not in sys.path:
            sys.path.insert(0, str(extra_sys_path))
            added = True
        try:
            spec = importlib.util.spec_from_file_location(name, str(path))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
        finally:
            if added:
                sys.path.remove(str(extra_sys_path))
        return mod


def official_m3cot_options(raw_question: str) -> Dict[str, str]:
    """Options as the official M3CoTBench dataset class extracts them (lines after the first one)."""
    options: Dict[str, str] = {}
    for line in str(raw_question).split("\n")[1:]:
        s = line.strip()
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            if s.startswith(f"{letter}.") or s.startswith(f"{letter})"):
                options[letter] = s[3:].strip()
    return options


class OfficialM3CoT:
    def __init__(self, repo: str):
        self.repo = Path(repo)
        self.templates = load_module(self.repo / "inference" / "data" / "prompt_templates.py",
                                     "m3cot_official_prompt_templates")

    def direct_prompt(self, raw_question: str) -> str:
        opts = official_m3cot_options(raw_question)
        return self.templates.get_direct_prompt(raw_question, opts or None)

    def cot_prompt(self, raw_question: str) -> str:
        opts = official_m3cot_options(raw_question)
        return self.templates.get_cot_prompt(raw_question, opts or None)

    def judge_prompt(self, kind: str) -> str:
        p = self.repo / "evaluation" / "prompt" / f"prompt_{kind}.txt"
        return p.read_text(encoding="utf-8").strip()

    def accuracy_module(self, tag: str, base_url: str, api_key: str) -> types.ModuleType:
        """A private instance of evaluation/scripts/accuracy.py whose globals point at one judge endpoint."""
        mod = load_module(self.repo / "evaluation" / "scripts" / "accuracy.py", f"m3cot_official_accuracy_{tag}")
        mod.api_key = api_key
        mod.base_url = base_url.rstrip("/")
        mod.CHAT_URL = f"{mod.base_url}/chat/completions"
        mod.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        return mod

    def order_system_prompt(self, question: Optional[str]) -> str:
        mod = load_module(self.repo / "evaluation" / "scripts" / "reasoning_analyzer.py",
                          "m3cot_official_reasoning_analyzer")
        return mod.get_system_prompt(question)


class OfficialMedFrameQA:
    def __init__(self, repo: str):
        self.repo = Path(repo)
        with open(self.repo / "config" / "prompt.yaml", encoding="utf-8") as f:
            self.prompts = yaml.safe_load(f)
        self._parse: Optional[Callable[..., str]] = None

    def system_prompt(self, keyword: str = "", variant: str = "eval") -> str:
        key = {"eval": "eval_system_prompt", "gemini": "gemini_system_prompt", "qvq": "qvq_system_prompt"}[variant]
        return self.prompts[key].format(keyword=keyword)

    def user_prompt(self, question: str, options_list: List[str]) -> str:
        lettered = [f"{chr(65 + i)}. {o}" for i, o in enumerate(options_list)]
        # the official script formats the Python list itself into the template
        return self.prompts["eval_prompt_template"].format(question=question, options=lettered)

    def parser(self) -> Callable[..., str]:
        if self._parse is None:
            if "openai_inference" not in sys.modules:
                stub = types.ModuleType("openai_inference")
                stub.OpenAIInference = object  # type: ignore[attr-defined]
                sys.modules["openai_inference"] = stub
            mod = load_module(self.repo / "src" / "eval_process.py", "medframeqa_official_eval_process",
                              extra_sys_path=self.repo / "src")
            self._parse = mod.parse_multi_choice_response
        return self._parse

    def parse(self, response: str, options_list: List[str], question_id: str = "") -> str:
        choices = [chr(65 + i) for i in range(len(options_list))]
        index2ans = {chr(65 + i): o for i, o in enumerate(options_list)}
        with contextlib.redirect_stdout(io.StringIO()):
            return self.parser()(response, choices, index2ans, question_id)


def maybe_official(kind: str, repo: Optional[str]) -> Optional[Any]:
    """Return the official helper if its repository is available, else None."""
    if not repo or not Path(repo).exists():
        return None
    return OfficialM3CoT(repo) if kind == "m3cot" else OfficialMedFrameQA(repo)
