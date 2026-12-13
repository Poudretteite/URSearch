"""Loader i cleaner: czyta pliki z manifestu i zwraca oczyszczony tekst strona po stronie."""
from __future__ import annotations

from pathlib import Path

from .models import Document


def load_manifest_documents(manifest: dict, raw_dir: str | Path) -> list[Document]:
    """Dla każdej pozycji manifestu wywołuje ekstraktor wg pola type (pdf/html/docx) i clean_pages()."""
    raise NotImplementedError


def extract_pdf(path: Path) -> list[str]:
    """pdfplumber: lista tekstów stron (page.extract_text())."""
    raise NotImplementedError


def extract_html(path: Path) -> list[str]:
    """BeautifulSoup: główny tekst strony (bez nav/footer/script) jako jedna 'strona'."""
    raise NotImplementedError


def extract_docx(path: Path) -> list[str]:
    """python-docx: akapity (doc.paragraphs) i tabele (doc.tables) jako jedna 'strona'.
    DOCX nie ma numerów stron, więc cytowania wskażą dokument (i ewentualnie paragraf §)."""
    raise NotImplementedError


def clean_pages(pages: list[str]) -> list[str]:
    """Usuwa:
    - powtarzające się nagłówki/stopki (linie występujące na większości stron),
    - same numery stron,
    - dzielenie wyrazów na końcu linii ("stypen-\\ndium" -> "stypendium"),
    oraz normalizuje białe znaki.
    """
    raise NotImplementedError
