"""Wczytywanie config.yaml i manifest.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path = "config.yaml", **overrides: Any) -> dict[str, Any]:
    """Wczytuje konfigurację; argumenty z CLI (nie-None) nadpisują wartości z pliku."""
    cfg = load_yaml(path)
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def index_path(cfg: dict[str, Any], chunk_size: int | None = None) -> Path:
    size = chunk_size or cfg["chunk_size"]
    return Path(cfg["index_dir"]) / f"chunk_{size}"
