"""Load config.yaml (single source of all parameters)."""
from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | os.PathLike | None = None, overrides: dict | None = None) -> dict:
    """Read config.yaml and apply optional overrides (nested dict).

    Environment variables (handy on Colab / a server) override the file:
    WEALTHWELL_MODE, WEALTHWELL_PRICES_PATH, WEALTHWELL_SECTOR_MAP.
    """
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env = {}
    if os.environ.get("WEALTHWELL_MODE"):
        env.setdefault("data", {})["mode"] = os.environ["WEALTHWELL_MODE"]
    if os.environ.get("WEALTHWELL_PRICES_PATH"):
        env.setdefault("data", {})["prices_path"] = os.environ["WEALTHWELL_PRICES_PATH"]
    if os.environ.get("WEALTHWELL_SECTOR_MAP"):
        env.setdefault("data", {})["sector_map_paths"] = [os.environ["WEALTHWELL_SECTOR_MAP"]]
    cfg = _deep_merge(cfg, env)
    cfg = _deep_merge(cfg, overrides or {})
    if cfg["data"]["mode"] not in ("csv", "synthetic"):
        raise ValueError(f"data.mode must be 'csv' or 'synthetic', got {cfg['data']['mode']!r}")
    return cfg


def resolve_path(p: str | os.PathLike) -> Path:
    """Relative paths are taken from the project root."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
