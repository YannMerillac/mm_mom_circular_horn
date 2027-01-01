"""Sérialisation JSON commune aux scripts de validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _convert(obj):
    if isinstance(obj, dict):
        return {key: _convert(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_convert(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return _convert(obj.tolist())
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.complexfloating, complex)):
        return [float(np.real(obj)), float(np.imag(obj))]
    return obj


def write_json(path: Path, data) -> None:
    """Écrit du JSON indenté en convertissant les scalaires NumPy."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_convert(data), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path):
    """Lit un fichier JSON UTF-8."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
