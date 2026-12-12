"""Metryki ewaluacji (sekcja 5 specyfikacji)."""
from __future__ import annotations


def normalize(text: str) -> str:
    """Małe litery, bez interpunkcji, pojedyncze spacje (opcjonalnie bez polskich znaków)."""
    raise NotImplementedError


def is_relevant(chunk_text: str, quote: str, threshold: float = 0.5) -> bool:
    """Chunk jest trafny, gdy zawiera >= threshold znormalizowanego cytatu-dowodu
    (np. udział tokenów cytatu obecnych w chunku)."""
    raise NotImplementedError


def first_relevant_rank(retrieved_texts: list[str], quotes: list[str]) -> int | None:
    """Pozycja (od 1) pierwszego trafnego chunka albo None."""
    raise NotImplementedError


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Udział pytań (z odpowiedzią), dla których trafny chunk jest w top k."""
    raise NotImplementedError


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Średnia 1/rank; brak trafienia = 0."""
    raise NotImplementedError


def key_fact_coverage(answer: str, key_facts: list[str]) -> float:
    """Udział kluczowych faktów obecnych w odpowiedzi (po normalizacji)."""
    raise NotImplementedError
