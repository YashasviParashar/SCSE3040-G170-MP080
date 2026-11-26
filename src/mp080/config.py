"""Paths and settings. Everything configurable lives in params.yaml."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]          # repo root (src/mp080/config.py -> ../..)


def load_params(path=None):
    """Read params.yaml with yaml.safe_load."""
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p):
    """Turn a path from params.yaml into an absolute path (relative to the repo root)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def resolve_first(candidates):
    """First existing path from a string or a list of strings in params.yaml, else None."""
    if isinstance(candidates, str):
        candidates = [candidates]
    for c in candidates:
        if resolve(c).exists():
            return resolve(c)
    return None
