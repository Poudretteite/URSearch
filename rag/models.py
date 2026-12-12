"""Główne struktury danych (sekcja 4.2 specyfikacji)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Document:
    id: str
    title: str
    url: str
    download_date: str
    pages: list[str]                 # oczyszczony tekst; pages[0] = strona 1


@dataclass
class Chunk:
    id: str                          # np. "regulamin_studiow-0042"
    doc_id: str
    page: int                        # numer strony (od 1), na której zaczyna się chunk
    text: str
    start: int                       # offset znakowy w dokumencie
    end: int


@dataclass
class Evidence:
    doc_id: str
    page: int
    quote: str


@dataclass
class ReferenceQuestion:
    id: str
    question: str
    type: str                        # single / multi / unanswerable
    expected_answer: str | None
    key_facts: list[str] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int                        # od 1


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


@dataclass
class Citation:
    number: int                      # [n] z odpowiedzi
    chunk: Chunk
    title: str
    url: str


@dataclass
class AnswerRecord:
    question_id: str
    config: str                      # np. "chunk256_k5_semantic"
    model: str
    retrieved: list[RetrievedChunk]
    answer: str
    citations: list[Citation]
    refused: bool
    latency_s: float
    input_tokens: int
    output_tokens: int
