"""Metryki ewaluacji (sekcja 5 specyfikacji).

Trafność chunka ustalana jest automatycznie na podstawie cytatu-dowodu z pytania
referencyjnego, a nie id chunka - dzięki temu ten sam zbiór pytań działa dla
każdego rozmiaru chunka (128/256/512).
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Sequence

from rag.models import Chunk, Evidence

# "1 000 zł" i "1000 zł" to ta sama kwota
THOUSANDS = re.compile(r"(?<=\d) (?=\d{3}\b)")


def normalize(text: str) -> str:
    """Małe litery, bez interpunkcji, pojedyncze spacje, scalone separatory tysięcy.
    Polskie znaki zostają - modele piszą je poprawnie, a ich usunięcie myliłoby słowa."""
    text = re.sub(r"[^\w\s]", " ", text.lower().replace(" ", " "))
    text = " ".join(text.split())
    return THOUSANDS.sub("", text)


def quote_overlap(chunk_text: str, quote: str) -> float:
    """Udział słów cytatu, które występują w chunku w tej samej kolejności
    (dopasowanie sekwencji, odporne na łamanie linii i drobne różnice ekstrakcji)."""
    q = normalize(quote).split()
    if not q:
        return 0.0
    c = normalize(chunk_text).split()
    blocks = SequenceMatcher(None, q, c, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks) / len(q)


def is_relevant(chunk_text: str, quote: str, threshold: float = 0.5) -> bool:
    """Chunk jest trafny, gdy zawiera >= threshold znormalizowanego cytatu-dowodu.
    Próg 0.5, a nie 1.0: cytat może zostać przecięty granicą chunka."""
    return quote_overlap(chunk_text, quote) >= threshold


def _matches(chunk: Chunk, ev: Evidence, threshold: float) -> bool:
    return chunk.doc_id == ev.doc_id and is_relevant(chunk.text, ev.quote, threshold)


def first_relevant_rank(retrieved: Sequence[Chunk], evidence: Sequence[Evidence],
                        threshold: float = 0.5) -> int | None:
    """Pozycja (od 1) pierwszego chunka pasującego do któregokolwiek dowodu albo None.
    Chunk musi pochodzić z tego samego dokumentu co dowód."""
    for rank, chunk in enumerate(retrieved, 1):
        if any(_matches(chunk, ev, threshold) for ev in evidence):
            return rank
    return None


def evidence_coverage(retrieved: Sequence[Chunk], evidence: Sequence[Evidence],
                      threshold: float = 0.5) -> float:
    """Udział dowodów znalezionych w retrieved - ważne dla pytań multi, gdzie
    odpowiedź wymaga kilku fragmentów (często z różnych dokumentów)."""
    if not evidence:
        return 0.0
    found = sum(any(_matches(c, ev, threshold) for c in retrieved) for ev in evidence)
    return found / len(evidence)


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Udział pytań (z odpowiedzią), dla których trafny chunk jest w top k."""
    if not ranks:
        return 0.0
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Średnia 1/rank; brak trafienia = 0."""
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r) / len(ranks)


def fact_present(answer: str, fact: str) -> bool:
    """Fakt może mieć warianty rozdzielone '|', np. "15 października|15.10"."""
    norm = f" {normalize(answer)} "
    return any(f" {normalize(v)} " in norm for v in fact.split("|") if v.strip())


def key_fact_coverage(answer: str, key_facts: list[str]) -> float:
    """Udział kluczowych faktów obecnych w odpowiedzi (po normalizacji)."""
    if not key_facts:
        return 0.0
    return sum(fact_present(answer, f) for f in key_facts) / len(key_facts)


def rate(flags: list[bool]) -> float:
    """Udział True - np. odsetek odmów dla pytań bez odpowiedzi (pożądane: 1.0)
    i dla pytań z odpowiedzią (fałszywe odmowy, pożądane: 0.0)."""
    return sum(flags) / len(flags) if flags else 0.0
