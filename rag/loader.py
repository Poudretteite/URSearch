"""Loader i cleaner: czyta pliki z manifestu i zwraca oczyszczony tekst strona po stronie."""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urljoin

import docx
import pdfplumber
from bs4 import BeautifulSoup, NavigableString

from .models import Document

CELL_SEP = " | "


# --- Wspólne: zamiana tabeli (lista wierszy) na tekst ------------------------

def _cell(value: str | None) -> str:
    """Komórka bez łamania linii i nadmiarowych spacji; None -> ''."""
    return " ".join(value.split()) if value else ""


def _has_digit(row: list[str]) -> bool:
    return any(re.search(r"\d", c) for c in row)


def _is_section(row: list[str]) -> bool:
    """Wiersz-sekcja: jedyna niepusta komórka leży w pierwszej kolumnie (np. nazwa wydziału)."""
    return len(row) > 1 and bool(row[0]) and not any(row[1:])


def table_to_text(rows: list[list[str | None]]) -> str:
    """Zamienia tabelę na tekst: linia nagłówka + jeden wiersz tabeli na linię.

    - Początkowe wiersze bez cyfr traktowane są jako nagłówek; wielowierszowe
      nagłówki kolumn są sklejane w pionie.
    - Wiersz, którego jedyna niepusta komórka jest w pierwszej kolumnie, to
      wiersz-sekcja (np. nazwa wydziału); wypisywany osobno, zeruje
      uzupełnianie w dół.
    - Pustą komórkę w wierszu danych uzupełnia wartość z poprzedniego wiersza
      danych (komórki scalone w pionie), ale tylko w kolumnach, które w
      bieżącej sekcji miały już wartość.
    """
    rows = [[_cell(c) for c in row] for row in rows if row]
    if not rows:
        return ""

    n_header = 0
    while n_header < len(rows) - 1 and not _has_digit(rows[n_header]):
        if n_header > 0 and _is_section(rows[n_header]):
            break  # wiersz-sekcja kończy nagłówek
        n_header += 1

    lines = []
    if n_header:
        width = max(len(r) for r in rows)
        header = [" ".join(r[i] for r in rows[:n_header] if i < len(r) and r[i]) for i in range(width)]
        lines.append(CELL_SEP.join(h for h in header if h))

    previous: list[str] = []
    for row in rows[n_header:]:
        filled = [c for c in row if c]
        if not filled:
            continue
        if _is_section(row):
            lines.append(row[0])
            previous = []
            continue
        if previous:
            row = [c or (previous[i] if i < len(previous) else "") for i, c in enumerate(row)]
        lines.append(CELL_SEP.join(c for c in row if c))
        previous = row
    return "\n".join(lines)


# --- PDF ----------------------------------------------------------------------

def _pdf_page_text(page) -> str:
    """Tekst strony z zachowaniem kolejności: tekst - tabela - tekst ...

    Tekst poza tabelami pochodzi z poziomych pasów strony między tabelami,
    więc treść tabel nie jest powtarzana jako zwykły tekst.
    """
    tables = sorted(page.find_tables(), key=lambda t: t.bbox[1])
    if not tables:
        return page.extract_text() or ""

    parts = []
    top = page.bbox[1]
    for table in tables:
        x0, t_top, x1, t_bottom = table.bbox
        if t_top > top:
            band = page.crop((page.bbox[0], top, page.bbox[2], t_top))
            parts.append(band.extract_text() or "")
        parts.append(table_to_text(table.extract()))
        top = max(top, t_bottom)
    if top < page.bbox[3]:
        band = page.crop((page.bbox[0], top, page.bbox[2], page.bbox[3]))
        parts.append(band.extract_text() or "")
    return "\n".join(p for p in parts if p.strip())


def extract_pdf(path: Path) -> list[str]:
    """pdfplumber: lista tekstów stron; tabele zamienione na wiersze tekstu."""
    with pdfplumber.open(path) as pdf:
        return [_pdf_page_text(page) for page in pdf.pages]


# --- HTML ---------------------------------------------------------------------

BLOCK_TAGS = ["p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "br", "table", "ul", "ol"]
CELL_TAGS = ["td", "th"]


def extract_html(path: Path, selector: str = "div.main-content") -> list[str]:
    """BeautifulSoup: główna treść strony (bez menu, stopki, skryptów) jako jedna 'strona'.

    Znaczniki w środku zdania (span, strong, a) są sklejane bez separatora;
    elementy blokowe kończą się nową linią, komórki tabel separatorem ' | '.
    """
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    root = soup.select_one(selector) or soup.body or soup
    for tag in root.find_all(["script", "style", "nav", "noscript"]):
        tag.decompose()
    for tag in root.find_all(CELL_TAGS):
        tag.append(NavigableString(CELL_SEP))
    for tag in root.find_all(BLOCK_TAGS):
        tag.append(NavigableString("\n"))
    text = root.get_text("")
    lines = [" ".join(line.split()).strip(" |") for line in text.split("\n")]
    return ["\n".join(line for line in lines if line)]


# --- DOCX ---------------------------------------------------------------------

def extract_docx(path: Path) -> list[str]:
    """python-docx: akapity i tabele w kolejności z dokumentu, jako jedna 'strona'.

    DOCX nie ma numerów stron, więc cytowania wskażą dokument (i paragraf §).
    Uwaga: automatyczna numeracja list (1), 2)...) nie jest częścią tekstu
    akapitu i python-docx jej nie zwraca.
    """
    document = docx.Document(path)
    paragraphs = {p._p: p for p in document.paragraphs}
    tables = {t._tbl: t for t in document.tables}
    parts = []
    for element in document.element.body.iterchildren():
        if element in paragraphs:
            text = paragraphs[element].text.strip()
            if text:
                parts.append(text)
        elif element in tables:
            rows = [[cell.text for cell in row.cells] for row in tables[element].rows]
            parts.append(table_to_text(rows))
    return ["\n".join(parts)]


# --- Ładowanie korpusu --------------------------------------------------------

EXTRACTORS = {"pdf": extract_pdf, "html": extract_html, "docx": extract_docx}


def load_document(entry: dict, raw_dir: Path, base_url: str, download_date: str) -> Document:
    path = raw_dir / entry["file"]
    pages = EXTRACTORS[entry["type"]](path)
    return Document(
        id=entry["id"],
        title=entry["title"],
        url=urljoin(base_url, entry["url"]),
        download_date=str(download_date),
        pages=clean_pages(pages),
    )


def load_manifest_documents(manifest: dict, raw_dir: str | Path) -> list[Document]:
    """Dla każdej pozycji manifestu wywołuje ekstraktor wg pola type (pdf/html/docx) i clean_pages()."""
    raw_dir = Path(raw_dir)
    base_url = manifest.get("base_url", "")
    date = manifest.get("download_date", "")
    missing = [e["file"] for e in manifest["documents"] if not (raw_dir / e["file"]).exists()]
    if missing:
        raise FileNotFoundError(
            f"Brak {len(missing)} plików w {raw_dir} (np. {missing[0]}). "
            "Uruchom: python -m rag.cli download")
    return [load_document(e, raw_dir, base_url, date) for e in manifest["documents"]]


def clean_pages(pages: list[str]) -> list[str]:
    """Normalizuje białe znaki w każdej linii i usuwa puste linie.

    TODO (następny krok): usuwanie powtarzających się nagłówków/stopek,
    samych numerów stron i dzielenia wyrazów na końcu linii.
    """
    cleaned = []
    for page in pages:
        lines = (" ".join(line.split()) for line in page.split("\n"))
        cleaned.append("\n".join(line for line in lines if line))
    return cleaned
