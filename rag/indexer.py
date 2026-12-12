"""Indexer: embeddingi + FAISS, BM25, zapis chunks.jsonl (ta sama kolejność co wektory)."""
from __future__ import annotations

from pathlib import Path

from .models import Chunk

# Pliki w indexes/chunk_<size>/
FAISS_FILE = "faiss.index"
CHUNKS_FILE = "chunks.jsonl"
BM25_FILE = "bm25.pkl"


def tokenize_for_bm25(text: str) -> list[str]:
    """Małe litery, bez interpunkcji, podział po białych znakach (opcjonalnie stopwords)."""
    raise NotImplementedError


def build_index(chunks: list[Chunk], out_dir: Path, embedding_model: str, passage_prefix: str) -> None:
    """1. embeddingi: SentenceTransformer(...).encode([passage_prefix + c.text ...],
          normalize_embeddings=True)
    2. faiss.IndexFlatIP(dim) + add + faiss.write_index
    3. BM25Okapi(tokenized) -> pickle
    4. chunks.jsonl
    """
    raise NotImplementedError


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    raise NotImplementedError


def load_chunks(path: Path) -> list[Chunk]:
    raise NotImplementedError
