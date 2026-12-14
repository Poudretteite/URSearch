"""Retriever: keyword (BM25), semantic (FAISS) i hybrid (Reciprocal Rank Fusion)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .indexer import (BM25_FILE, CHUNKS_FILE, FAISS_FILE, Encoder, load_bm25, load_chunks,
                      tokenize_for_bm25)
from .models import Chunk, RetrievedChunk


def reciprocal_rank_fusion(rankings: list[list[str]], rrf_k: int = 60) -> list[tuple[str, float]]:
    """score(chunk) = suma po rankingach 1 / (rrf_k + rank), rank liczony od 1.
    Zwraca (chunk_id, score) posortowane malejąco; przy remisie wygrywa chunk,
    który wcześniej pojawił się w rankingach (wynik deterministyczny).

    RRF łączy same pozycje, nie wyniki - dzięki temu nie trzeba normalizować
    nieporównywalnych skal BM25 (0..kilkanaście) i cosinusa (0..1).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])     # sorted jest stabilne


class Retriever:
    def __init__(self, index_dir: Path, embedding_model: str, query_prefix: str,
                 rrf_k: int = 60, rrf_candidates: int = 50, model: Encoder | None = None):
        """Wczytuje FAISS, BM25 i chunks.jsonl z index_dir. Model embeddingów ładuje się
        dopiero przy pierwszym zapytaniu semantycznym (keyword go nie potrzebuje);
        w testach można podać atrapę przez `model`."""
        import faiss

        index_dir = Path(index_dir)
        if not (index_dir / FAISS_FILE).exists():
            raise FileNotFoundError(
                f"Brak indeksu w {index_dir} - uruchom: python -m rag.cli build-index --all")
        self.index = faiss.read_index(str(index_dir / FAISS_FILE))
        self.bm25 = load_bm25(index_dir / BM25_FILE)
        self.chunks: list[Chunk] = load_chunks(index_dir / CHUNKS_FILE)
        if not (self.index.ntotal == len(self.chunks) == len(self.bm25.doc_len)):
            raise ValueError(f"Niespójny indeks w {index_dir} - zbuduj go ponownie")
        self.by_id = {c.id: c for c in self.chunks}
        self.embedding_model = embedding_model
        self.query_prefix = query_prefix
        self.rrf_k = rrf_k
        self.rrf_candidates = rrf_candidates
        self._model = model

    @classmethod
    def from_config(cls, cfg: dict[str, Any], chunk_size: int | None = None) -> "Retriever":
        from .config import index_path
        return cls(index_path(cfg, chunk_size), cfg["embedding_model"], cfg["query_prefix"],
                   cfg.get("rrf_k", 60), cfg.get("rrf_candidates", 50))

    @property
    def model(self) -> Encoder:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.embedding_model, device="cpu")
        return self._model

    def _results(self, ids: list[int], scores: list[float]) -> list[RetrievedChunk]:
        return [RetrievedChunk(self.chunks[i], float(s), rank)
                for rank, (i, s) in enumerate(zip(ids, scores), 1)]

    def keyword(self, question: str, k: int) -> list[RetrievedChunk]:
        """BM25. Zwraca tylko chunki z wynikiem > 0: chunk bez żadnego wspólnego słowa
        z pytaniem nie jest "trafieniem", więc lista może być krótsza niż k."""
        scores = self.bm25.get_scores(tokenize_for_bm25(question))
        order = np.argsort(-scores, kind="stable")[:k]
        order = [int(i) for i in order if scores[i] > 0]
        return self._results(order, [scores[i] for i in order])

    def semantic(self, question: str, k: int) -> list[RetrievedChunk]:
        """Pamiętaj o query_prefix ("query: ") i normalize_embeddings=True."""
        q = self.model.encode([self.query_prefix + question], normalize_embeddings=True,
                              convert_to_numpy=True)
        scores, ids = self.index.search(np.asarray(q, dtype="float32"), min(k, len(self.chunks)))
        pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        return self._results([i for i, _ in pairs], [s for _, s in pairs])

    def hybrid(self, question: str, k: int) -> list[RetrievedChunk]:
        """Bierze top rrf_candidates z keyword i semantic, łączy RRF, zwraca top k."""
        n = max(k, self.rrf_candidates)
        rankings = [[r.chunk.id for r in self.keyword(question, n)],
                    [r.chunk.id for r in self.semantic(question, n)]]
        fused = reciprocal_rank_fusion(rankings, self.rrf_k)[:k]
        return [RetrievedChunk(self.by_id[cid], score, rank)
                for rank, (cid, score) in enumerate(fused, 1)]

    def retrieve(self, question: str, k: int, method: str) -> list[RetrievedChunk]:
        methods = {"keyword": self.keyword, "semantic": self.semantic, "hybrid": self.hybrid}
        if method not in methods:
            raise ValueError(f"Nieznana metoda: {method}")
        return methods[method](question, k)
