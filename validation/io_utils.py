"""Chemins et sérialisation communs aux scripts de validation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

VALIDATION_DIR = Path(__file__).resolve().parent
PROJECT_DIR = VALIDATION_DIR.parent
OUTPUT_DIR = Path(
    os.environ.get("VALIDATION_OUTPUT", VALIDATION_DIR / "output")
).resolve()


def ensure_output_dir() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def simulation_path(name: str) -> Path:
    path = ensure_output_dir() / "simulations" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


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
    if obj is None:
        return None
    return obj


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_convert(data), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def complex_value(value):
    """Reconvertit une valeur JSON [réel, imaginaire] en complexe."""
    if isinstance(value, list) and len(value) == 2:
        return complex(value[0], value[1])
    return complex(value)
