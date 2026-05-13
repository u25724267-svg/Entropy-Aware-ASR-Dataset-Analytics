"""
configs/load.py
───────────────
Centralised config loader for all pipeline stages.

Usage
-----
    from configs.load import cfg, PATHS

    print(cfg.audio.sample_rate)     # 16000
    print(PATHS.master_metadata)     # "outputs/master_metadata.csv"

The loader resolves the YAML from the project root regardless of which
directory the calling script is run from.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

# ── Locate project root ───────────────────────────────────────────────────────
# The project root is the directory containing `configs/`.
_HERE = Path(__file__).resolve().parent          # …/configs/
PROJECT_ROOT = _HERE.parent                       # …/Entropy-Aware ASR Dataset Analytics/
CONFIG_PATH = _HERE / "pipeline.yaml"


def _dict_to_ns(d: dict[str, Any]) -> SimpleNamespace:
    """Recursively convert a nested dict to SimpleNamespace for dot-access."""
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, _dict_to_ns(v) if isinstance(v, dict) else v)
    return ns


def _load_raw() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


# ── Public API ────────────────────────────────────────────────────────────────
_raw = _load_raw()
cfg: SimpleNamespace = _dict_to_ns(_raw)

# Convenience: resolve all path strings to absolute Path objects
_raw_paths: dict[str, str] = _raw["paths"]
PATHS = SimpleNamespace(
    **{k: PROJECT_ROOT / v for k, v in _raw_paths.items()}
)

# Ensure all output directories exist on import
for _path_val in vars(PATHS).values():
    _p = Path(_path_val)
    if _p.suffix == "":          # only create directories (no extension = dir)
        _p.mkdir(parents=True, exist_ok=True)
