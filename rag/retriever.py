"""Retriever: keyword (BM25), semantic (FAISS) i hybrid (Reciprocal Rank Fusion)."""
from __future__ import annotations

from pathlib import Path

from .models import Chunk, RetrievedChunk


def reciprocal_rank_fusion(rankings: list[list[str]], rrf_k: int = 60) -> list[tuple[str, float]]:
    """score(chunk) = suma po rankingach 1 / (rrf_k + rank), rank liczony od 1.
    Zwraca (chunk_id, score) posortowane malejąco.
    """
    raise NotImplementedError


class Retriever:
    def __init__(self, index_dir: Path, embedding_model: str, query_prefix: str,
                 rrf_k: int = 60, rrf_candidates: int = 50):
        """Wczytuje FAISS, BM25 i chunks.jsonl z index_dir oraz model embeddingów."""
        raise NotImplementedError

    def keyword(self, question: str, k: int) -> list[RetrievedChunk]:
        raise NotImplementedError

    def semantic(self, question: str, k: int) -> list[RetrievedChunk]:
        """Pamiętaj o query_prefix ("query: ") i normalize_embeddings=True."""
        raise NotImplementedError

    def hybrid(self, question: str, k: int) -> list[RetrievedChunk]:
        """Bierze top rrf_candidates z keyword i semantic, łączy RRF, zwraca top k."""
        raise NotImplementedError

    def retrieve(self, question: str, k: int, method: str) -> list[RetrievedChunk]:
        methods = {"keyword": self.keyword, "semantic": self.semantic, "hybrid": self.hybrid}
        if method not in methods:
            raise ValueError(f"Nieznana metoda: {method}")
        return methods[method](question, k)
