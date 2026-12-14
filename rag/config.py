"""Wczytywanie config.yaml i manifest.yaml."""
from __future__ import annotations

import os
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


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimalny odczyt pliku .env (KLUCZ=wartość), bez dodatkowej biblioteki.
    Zmienne już ustawione w systemie mają pierwszeństwo."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


def index_path(cfg: dict[str, Any], chunk_size: int | None = None) -> Path:
    size = chunk_size or cfg["chunk_size"]
    return Path(cfg["index_dir"]) / f"chunk_{size}"
