"""Chunker: dzieli dokument na fragmenty o zadanej liczbie tokenów z zakładką."""
from __future__ import annotations

from typing import Callable

from .models import Chunk, Document

# Funkcja licząca tokeny - w praktyce tokenizer modelu e5:
#   lambda s: len(tokenizer.encode(s, add_special_tokens=False))
TokenCounter = Callable[[str], int]


def chunk_document(
    doc: Document,
    chunk_size: int,
    overlap_ratio: float,
    count_tokens: TokenCounter,
) -> list[Chunk]:
    """Tnie tekst na granicach akapitów/zdań tak, by chunk miał <= chunk_size tokenów
    (zostaw zapas na prefiks "passage: "). Kolejny chunk zaczyna się ~overlap_ratio
    przed końcem poprzedniego. Każdy chunk pamięta doc_id, stronę i offsety.
    """
    raise NotImplementedError


def split_sentences(text: str) -> list[str]:
    """Prosty podział na zdania (uwaga na skróty: 'ust.', 'pkt', 'np.', 'r.')."""
    raise NotImplementedError
