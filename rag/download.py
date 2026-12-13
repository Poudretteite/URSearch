"""Pobieranie korpusu dokumentów na podstawie manifest.yaml.

Dokumenty nie są częścią repozytorium ani archiwum .zip; ta komenda pozwala
odtworzyć korpus: python -m rag.cli download
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urljoin

import requests

# Oczekiwane typy treści - chroni przed zapisaniem strony błędu zamiast dokumentu.
EXPECTED_CONTENT_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "html": "text/html",
}

HEADERS = {"User-Agent": "rag-student-project/0.1 (python-requests)"}


def download_corpus(manifest: dict, raw_dir: str | Path, force: bool = False,
                    timeout: float = 30) -> list[str]:
    """Pobiera każdy dokument z manifestu do raw_dir pod nazwą z pola `file`.

    Pomija pliki, które już istnieją (chyba że force=True). Zwraca listę
    komunikatów o błędach; pusta lista oznacza, że wszystko się udało.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    base_url = manifest.get("base_url", "")
    errors: list[str] = []

    for doc in manifest["documents"]:
        target = raw_dir / doc["file"]
        if target.exists() and not force:
            print(f"  pominięto (istnieje)  {doc['file']}")
            continue

        url = urljoin(base_url, doc["url"])
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            errors.append(f"{doc['id']}: {exc}")
            print(f"  BŁĄD                  {doc['file']}: {exc}")
            continue

        expected = EXPECTED_CONTENT_TYPES[doc["type"]]
        content_type = resp.headers.get("Content-Type", "")
        if not content_type.startswith(expected):
            errors.append(f"{doc['id']}: nieoczekiwany typ treści {content_type!r}")
            print(f"  BŁĄD                  {doc['file']}: typ {content_type!r}, oczekiwano {expected!r}")
            continue

        target.write_bytes(resp.content)
        print(f"  pobrano {len(resp.content) / 1024:7.0f} KB  {doc['file']}")

    return errors
