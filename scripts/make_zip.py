"""Paczka do oddania (Etap 3): kod, testy, pytania, wyniki i dokumentacja.

    python scripts/make_zip.py            # -> dist/projekt_wzwi.zip

Pomija dokumenty źródłowe i indeksy (do odtworzenia komendami download / build-index),
środowisko, cache, logi oraz sekrety. Przed zapisem sprawdza, czy żaden dołączany plik
nie zawiera klucza API (wartości z .env / zmiennej środowiskowej ani wzorca klucza Google).
Klucza nigdy nie wypisuje.
"""
from __future__ import annotations

import fnmatch
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "projekt_wzwi.zip"

EXCLUDE_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "dist",
                "indexes", ".idea", ".vscode", ".claude"}
EXCLUDE_PATHS = {"data/raw"}               # pobierane komendą download
EXCLUDE_FILES = [".env", "*.pyc", "*.log", "*_log.txt", "*.key", "*api*.txt", "*.zip",
                 "~$*"]
KEEP_ANYWAY = {".env.example", "data/raw/.gitkeep", "indexes/.gitkeep"}

GOOGLE_KEY = re.compile(rb"AIza[0-9A-Za-z_\-]{35}")


def secret_values() -> list[bytes]:
    values = []
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, value = line.partition("=")
            if key.strip().endswith("API_KEY") and value.strip():
                values.append(value.strip().strip("\"'").encode())
    if os.environ.get("GEMINI_API_KEY"):
        values.append(os.environ["GEMINI_API_KEY"].encode())
    return [v for v in values if len(v) >= 10]


def wanted(rel: str) -> bool:
    if rel in KEEP_ANYWAY:
        return True
    parts = rel.split("/")
    if any(p in EXCLUDE_DIRS for p in parts[:-1]):
        return False
    if any(rel == p or rel.startswith(p + "/") for p in EXCLUDE_PATHS):
        return False
    return not any(fnmatch.fnmatch(parts[-1], pat) for pat in EXCLUDE_FILES)


def collect() -> list[str]:
    files = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS or
                             any(k.startswith(d + "/") for k in KEEP_ANYWAY))
        for name in sorted(filenames):
            rel = (Path(dirpath) / name).relative_to(ROOT).as_posix()
            if wanted(rel):
                files.append(rel)
    return files


def main() -> None:
    files = collect()
    secrets = secret_values()
    leaks = []
    for rel in files:
        data = (ROOT / rel).read_bytes()
        if GOOGLE_KEY.search(data) or any(s in data for s in secrets):
            leaks.append(rel)
    if leaks:
        sys.exit("Przerwano: możliwy klucz API w plikach: " + ", ".join(leaks))
    for required in ("README.md", "requirements.txt", "config.yaml", "rag/cli.py"):
        if required not in files:
            sys.exit(f"Przerwano: brak {required}")
    if "docs/dokumentacja.pdf" not in files:
        print("Uwaga: brak docs/dokumentacja.pdf (PDF oddaje się też osobno).")

    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            z.write(ROOT / rel, f"projekt_wzwi/{rel}")
    size = OUT.stat().st_size / 1024
    print(f"Zapisano {OUT.relative_to(ROOT)}: {len(files)} plików, {size:.0f} KB "
          f"(sprawdzono pod kątem klucza API: OK)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
