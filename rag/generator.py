"""Generator: prompt z ponumerowanymi fragmentami, wywołanie LLM, parsowanie cytowań."""
from __future__ import annotations

from .llm.base import LLMClient
from .models import Citation, RetrievedChunk

PROMPT_TEMPLATE = """Jesteś asystentem odpowiadającym na pytania studentów Uniwersytetu Rzeszowskiego.
Odpowiadaj WYŁĄCZNIE na podstawie poniższych fragmentów dokumentów.
Po każdym stwierdzeniu podaj numer fragmentu, z którego pochodzi, np. [1] lub [2][3].
Jeśli fragmenty nie zawierają odpowiedzi, odpowiedz dokładnie zdaniem:
"{refusal}"

Fragmenty:
{passages}

Pytanie: {question}
Odpowiedź:"""


def build_prompt(question: str, retrieved: list[RetrievedChunk], refusal: str) -> str:
    """Wstawia fragmenty jako '[n] (tytuł, s. X)\\n tekst'."""
    raise NotImplementedError


def parse_citations(answer: str) -> list[int]:
    """Wyciąga numery [n] z odpowiedzi (unikalne, w kolejności wystąpienia).
    Ignoruje numery spoza zakresu 1..len(retrieved)."""
    raise NotImplementedError


def is_refusal(answer: str, refusal: str) -> bool:
    """Czy odpowiedź jest odmową (po normalizacji tekstu)."""
    raise NotImplementedError


class Generator:
    def __init__(self, llm: LLMClient, refusal: str, doc_meta: dict[str, dict]):
        """doc_meta: doc_id -> {"title": ..., "url": ...} z manifestu."""
        self.llm = llm
        self.refusal = refusal
        self.doc_meta = doc_meta

    def answer(self, question: str, retrieved: list[RetrievedChunk]):
        """Zwraca (LLMResponse, list[Citation], refused: bool)."""
        raise NotImplementedError
