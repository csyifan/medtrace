"""YAML configuration loading with ${ENV:-default} expansion and dotted overrides."""
from __future__ import annotations

import copy
import os
import re
import sysconfig
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import yaml

_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
_CHECKOUT_CONFIGS = _PACKAGE_PARENT / "configs"
_IN_CHECKOUT = (_CHECKOUT_CONFIGS / "rl.yaml").is_file() and (_PACKAGE_PARENT / "pyproject.toml").is_file()
ROOT = _PACKAGE_PARENT if _IN_CHECKOUT else Path.cwd()
CONFIG_DIR = (_CHECKOUT_CONFIGS if _IN_CHECKOUT else
              Path(sysconfig.get_path("data")) / "share" / "medtrace" / "configs")

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_yaml(path: Path | str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return _expand(yaml.safe_load(f) or {})


def deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (update or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Iterable[str]]) -> Dict[str, Any]:
    """Apply `a.b.c=value` overrides; values are parsed as YAML (numbers, lists, booleans)."""
    out = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key.path=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(raw)
    return out


def load_all(config_dir: Optional[Path | str] = None) -> Dict[str, Dict[str, Any]]:
    """Load every config file from `config_dir`, $TWI_CONFIG_DIR, or the repository's configs/."""
    cdir = Path(config_dir or os.environ.get("TWI_CONFIG_DIR") or CONFIG_DIR)
    return {
        name: load_yaml(cdir / f"{name}.yaml")
        for name in ("paths", "models", "benchmarks", "judges")
        if (cdir / f"{name}.yaml").exists()
    }


def model_config(all_cfg: Dict[str, Dict[str, Any]], model: str) -> Dict[str, Any]:
    models = all_cfg["models"]
    if model not in models.get("models", {}):
        known = ", ".join(sorted(models.get("models", {})))
        raise KeyError(f"unknown model {model!r}; configured: {known}")
    merged = deep_update(models.get("defaults", {}), models["models"][model])
    merged["name"] = model
    return merged


def resolve_output(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
