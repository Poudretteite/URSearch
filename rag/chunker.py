"""Chunker: dzieli dokument na fragmenty o zadanej liczbie tokenów z zakładką.

Algorytm:
1. Strony dokumentu są sklejane w jeden tekst (separator PAGE_SEP); offsety chunków
   odnoszą się do tego tekstu, a numer strony to strona, na której chunk się zaczyna.
2. Linie PDF są sklejane w akapity/punkty (łamanie wiersza w PDF to nie koniec zdania),
   wiersze tabel zostają osobno. Akapity są dzielone na zdania - to są jednostki.
   Zdanie dłuższe niż limit jest cięte po słowach (rzadki przypadek awaryjny).
3. Jednostki są pakowane zachłannie do limitu tokenów. Kolejny chunk zaczyna się od
   ostatnich zdań poprzedniego, których łączna długość <= overlap_ratio * chunk_size;
   gdy ostatnie zdanie jest dłuższe niż zakładka, powtarzana jest jego końcówka (całe słowa).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .models import Chunk, Document

# Funkcja licząca tokeny - w praktyce tokenizer modelu e5 (patrz e5_token_counter).
TokenCounter = Callable[[str], int]

PAGE_SEP = "\n\n"
# Tokeny specjalne <s> i </s>, które model dokleja do każdego tekstu.
SPECIAL_TOKENS = 2

# Skróty, po których kropka nie kończy zdania (porównanie bez wielkości liter).
ABBREVIATIONS = {
    "ust", "pkt", "np", "r", "art", "tj", "m.in", "itp", "itd", "dr", "hab", "prof",
    "mgr", "inż", "godz", "poz", "nr", "tzw", "zm", "lit", "str", "s", "tys", "ok",
    "wg", "ww", "dz", "u", "zał", "al", "ul", "im", "tel", "jw", "lic", "pt", "sp",
    "zob", "por", "tab", "rys", "min", "max", "tzn", "późn", "cdn", "ds",
}
# Kandydat na koniec zdania: . ! ? (z ewentualnym nawiasem/cudzysłowem), spacja,
# a dalej wielka litera, cyfra, § lub nawias otwierający.
SENTENCE_END = re.compile(r"[.!?][\"”)]?\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ0-9§(„])")
WORD_BEFORE_DOT = re.compile(r"([\w.]+)\.$")


@dataclass
class _Unit:
    start: int
    end: int
    tokens: int


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Zakresy (start, end) zdań w tekście jednej linii."""
    spans = []
    start = 0
    for m in SENTENCE_END.finditer(text):
        end_punct = m.start() + 1
        word = WORD_BEFORE_DOT.search(text[start:end_punct])
        if text[m.start()] == "." and word:
            w = word.group(1).lower()
            # skrót ("ust.") albo liczba porządkowa / punkt listy ("1.", "§ 5.", "II.")
            if w in ABBREVIATIONS or w.isdigit() or re.fullmatch(r"[ivxlcdm]+", w):
                continue
        end = m.end()
        spans.append((start, len(text[:end].rstrip())))
        start = end
    if start < len(text):
        spans.append((start, len(text.rstrip())))
    return [(s, e) for s, e in spans if e > s]


def split_sentences(text: str) -> list[str]:
    """Prosty podział na zdania (uwaga na skróty: 'ust.', 'pkt', 'np.', 'r.')."""
    return [text[s:e] for s, e in _sentence_spans(text)]


def _word_units(text: str, offset: int, limit: int, count_tokens: TokenCounter) -> list[_Unit]:
    """Tnie zbyt długie zdanie na kawałki po słowach, każdy <= limit tokenów."""
    units: list[_Unit] = []
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    cur_start = cur_end = None
    cur_tokens = 0
    for ws, we in words:
        t = count_tokens(text[ws:we])
        if cur_start is not None and cur_tokens + t > limit:
            units.append(_Unit(offset + cur_start, offset + cur_end, cur_tokens))
            cur_start, cur_tokens = None, 0
        if cur_start is None:
            cur_start = ws
        cur_end = we
        cur_tokens += t
    if cur_start is not None:
        units.append(_Unit(offset + cur_start, offset + cur_end, cur_tokens))
    return units


# Linia zaczynająca nowy punkt: "1)", "2.", "a)", "§ 5", "Art. 3", "Rozdział", "- ", "II."
ITEM_START = re.compile(r"^(?:\d+[).]|[a-z]\)|§|Art\.|Rozdział|[-–•]\s|[IVXL]+\.\s)")
TABLE_ROW = " | "
HEADING_MAX_WORDS = 4


def _blocks(text: str) -> list[tuple[int, int]]:
    """Skleja linie PDF w akapity/punkty. Nowy blok zaczyna się, gdy poprzednia linia
    kończy się znakiem .:;!?, nowa linia zaczyna punkt listy albo któraś jest wierszem tabeli."""
    lines = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text) if m.group().strip()]
    blocks: list[tuple[int, int]] = []
    for ls, le in lines:
        line = text[ls:le].strip()
        if blocks:
            prev = text[blocks[-1][0]:blocks[-1][1]]
            prev_last = prev.rsplit("\n", 1)[-1]
            # krótki nagłówek ("§ 12", "Rozdział 1", "Przepisy ogólne") zawsze idzie
            # z następną linią, żeby nie został sam jako mini-chunk
            heading = len(prev.split()) <= HEADING_MAX_WORDS and prev.rstrip()[-1] not in ".:;!?"
            joined = (heading and TABLE_ROW not in line) or not (
                prev.rstrip()[-1] in ".:;!?"
                or ITEM_START.match(line)
                or TABLE_ROW in line
                or TABLE_ROW in prev_last
            )
            if joined:
                blocks[-1] = (blocks[-1][0], le)
                continue
        blocks.append((ls, le))
    return blocks


def _units(text: str, limit: int, count_tokens: TokenCounter) -> list[_Unit]:
    """Dzieli tekst dokumentu na jednostki: akapity/punkty -> zdania -> linie -> słowa.

    Linie są potrzebne dla list z DOCX: python-docx gubi automatyczną numerację, więc
    punkty listy bez kropek sklejają się w jedno "zdanie" dłuższe niż limit.
    """
    units: list[_Unit] = []
    for bs, be in _blocks(text):
        block = text[bs:be]
        for s, e in _sentence_spans(block):
            t = count_tokens(block[s:e])
            if t <= limit:
                units.append(_Unit(bs + s, bs + e, t))
                continue
            for line in re.finditer(r"[^\n]+", block[s:e]):
                ls, le = bs + s + line.start(), bs + s + line.end()
                t = count_tokens(line.group())
                if t <= limit:
                    units.append(_Unit(ls, le, t))
                else:
                    units.extend(_word_units(line.group(), ls, limit, count_tokens))
    return units


def _tail(unit: _Unit, text: str, budget: int, count_tokens: TokenCounter) -> _Unit | None:
    """Końcówka jednostki (całe słowa) o długości <= budget tokenów."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text[unit.start:unit.end])]
    start, tokens = None, 0
    for ws, we in reversed(words[1:]):          # nigdy cała jednostka
        t = count_tokens(text[unit.start + ws:unit.start + we])
        if tokens + t > budget:
            break
        start, tokens = unit.start + ws, tokens + t
    return _Unit(start, unit.end, tokens) if start is not None else None


def _page_of(offset: int, page_starts: list[int]) -> int:
    page = 1
    for i, start in enumerate(page_starts, 1):
        if start <= offset:
            page = i
        else:
            break
    return page


def chunk_document(
    doc: Document,
    chunk_size: int,
    overlap_ratio: float,
    count_tokens: TokenCounter,
    reserved_tokens: int = 0,
) -> list[Chunk]:
    """Tnie tekst na granicach akapitów/zdań tak, by chunk miał <= chunk_size tokenów.

    reserved_tokens: zapas na prefiks "passage: " i tokeny specjalne, żeby chunk 512
    po doklejeniu prefiksu zmieścił się w limicie 512 tokenów modelu e5.
    Kolejny chunk zaczyna się ~overlap_ratio * chunk_size tokenów przed końcem poprzedniego.
    Każdy chunk pamięta doc_id, stronę i offsety w tekście PAGE_SEP.join(doc.pages).
    """
    limit = chunk_size - reserved_tokens
    if limit <= 0:
        raise ValueError("chunk_size musi być większy niż reserved_tokens")
    overlap = int(overlap_ratio * chunk_size)

    text = PAGE_SEP.join(doc.pages)
    page_starts, pos = [], 0
    for page in doc.pages:
        page_starts.append(pos)
        pos += len(page) + len(PAGE_SEP)

    units = _units(text, limit, count_tokens)
    chunks: list[Chunk] = []
    i = 0
    new_from = 0                     # pierwsza jednostka, której nie ma jeszcze w żadnym chunku
    head: _Unit | None = None        # końcówka zdania z poprzedniego chunka (zakładka w słowach)
    while i < len(units):
        # pakowanie zachłanne
        j, total = i, head.tokens if head else 0
        while j < len(units) and total + units[j].tokens <= limit:
            total += units[j].tokens
            j += 1
        if j == i:                   # zakładka + następne zdanie nie mieszczą się - bez zakładki
            head = None
            continue
        first = head.start if head else units[i].start
        # suma tokenów jednostek to przybliżenie - sprawdzamy prawdziwą długość tekstu
        while j - i > 1 and count_tokens(text[first:units[j - 1].end]) > limit:
            j -= 1
        if head and count_tokens(text[first:units[j - 1].end]) > limit:
            head = None
            continue
        if j <= new_from:            # chunk z samej zakładki nic nie wnosi - zaczynamy bez niej
            i, head = new_from, None
            continue
        end = units[j - 1].end
        chunks.append(Chunk(
            id=f"{doc.id}-{len(chunks):04d}",
            doc_id=doc.id,
            page=_page_of(first, page_starts),
            text=text[first:end],
            start=first,
            end=end,
        ))
        if j >= len(units):
            break
        new_from = j
        # zakładka: najpierw całe zdania z końca chunka (zawsze idziemy do przodu) ...
        back, k = 0, j
        while k - 1 > i and back + units[k - 1].tokens <= overlap:
            k -= 1
            back += units[k].tokens
        if k < j:
            i, head = k, None
        else:
            # ... a gdy ostatnie zdanie jest dłuższe niż zakładka - jego końcówka w słowach
            i, head = j, _tail(units[j - 1], text, overlap, count_tokens) if overlap else None
    return chunks


def chunk_documents(
    docs: list[Document],
    chunk_size: int,
    overlap_ratio: float,
    count_tokens: TokenCounter,
    reserved_tokens: int = 0,
) -> list[Chunk]:
    return [c for d in docs
            for c in chunk_document(d, chunk_size, overlap_ratio, count_tokens, reserved_tokens)]


def e5_token_counter(model_name: str, passage_prefix: str = "passage: ") -> tuple[TokenCounter, int]:
    """Licznik tokenów tokenizera e5 i liczba tokenów do zarezerwowania (prefiks + <s></s>)."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def count(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    return count, count(passage_prefix) + SPECIAL_TOKENS
