"""Shared paths and helpers for the CameraCalibration case."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CASE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = CASE_ROOT.parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CONFIG_FILE = CASE_ROOT / "configs" / "planar_metrology.json"


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_case_config(path: str | Path | None = None) -> dict:
    config_path = resolve(path) if path is not None else CONFIG_FILE
    with open(config_path, encoding="utf-8") as fh:
        return json.load(fh)


def relative_to_project(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)
