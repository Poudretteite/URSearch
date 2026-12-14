"""Indexer: embeddingi + FAISS, BM25, zapis chunks.jsonl (ta sama kolejność co wektory).

Wiersz i w faiss.index, pozycja i w BM25 i linia i w chunks.jsonl to ten sam chunk -
retriever mapuje wyniki obu wyszukiwarek na chunki po tym indeksie.
"""
from __future__ import annotations

import json
import pickle
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .models import Chunk

# Pliki w indexes/chunk_<size>/
FAISS_FILE = "faiss.index"
CHUNKS_FILE = "chunks.jsonl"
BM25_FILE = "bm25.pkl"
META_FILE = "meta.json"

TOKEN = re.compile(r"\w+")
# Najczęstsze polskie słowa funkcyjne - nie niosą treści, a w BM25 zawyżałyby
# podobieństwo długich chunków. Lista celowo krótka: bez "nie" (zmienia sens)
# i bez liczebników/skrótów (daty, kwoty, "ust", "pkt" bywają kluczowe).
STOPWORDS = {
    "a", "aby", "albo", "ale", "ani", "bo", "by", "być", "czy", "dla", "do", "go", "i",
    "ich", "jak", "jako", "je", "jego", "jej", "jest", "jeśli", "jeżeli", "już",
    "lub", "ma", "mu", "na", "nad", "o", "od", "oraz", "po", "pod", "przez", "przy",
    "się", "są", "ta", "tak", "te", "ten", "to", "tym", "u", "w", "we", "z", "za", "ze",
    "że", "który", "która", "które", "którego", "której", "których", "którym",
}


class Encoder(Protocol):
    """To, czego indexer potrzebuje od SentenceTransformer (w testach - atrapa)."""
    def encode(self, sentences: list[str], **kwargs: Any) -> np.ndarray: ...


def tokenize_for_bm25(text: str) -> list[str]:
    """Małe litery, bez interpunkcji, podział na słowa, bez stopwords.

    Bez stemmingu: polska fleksja ("stypendium" / "stypendia" / "stypendiów") obniża
    trafność BM25 - to ograniczenie wyszukiwania słownikowego, które wychodzi w E2.
    """
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def embed_passages(model: Encoder, texts: list[str], passage_prefix: str,
                   batch_size: int = 16) -> np.ndarray:
    """Embeddingi e5: prefiks "passage: " i normalizacja (iloczyn skalarny = cosinus)."""
    vectors = model.encode(
        [passage_prefix + t for t in texts],
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    return np.asarray(vectors, dtype="float32")


def build_index(chunks: list[Chunk], out_dir: Path, model: Encoder, passage_prefix: str,
                meta: dict[str, Any] | None = None) -> None:
    """1. embeddingi chunków
    2. faiss.IndexFlatIP(dim) - wyszukiwanie dokładne; przy ~1-2 tys. wektorów
       przybliżone indeksy (IVF, HNSW) nic nie dają, a wprowadzają błąd
    3. BM25Okapi(tokenized) -> pickle
    4. chunks.jsonl i meta.json (parametry budowy, żeby wyniki dało się odtworzyć)
    """
    import faiss
    from rank_bm25 import BM25Okapi

    if not chunks:
        raise ValueError("Brak chunków do zaindeksowania")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    vectors = embed_passages(model, [c.text for c in chunks], passage_prefix)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(out_dir / FAISS_FILE))

    bm25 = BM25Okapi([tokenize_for_bm25(c.text) for c in chunks])
    with open(out_dir / BM25_FILE, "wb") as f:
        pickle.dump(bm25, f)

    save_chunks(chunks, out_dir / CHUNKS_FILE)
    meta = {**(meta or {}), "n_chunks": len(chunks), "dim": int(vectors.shape[1])}
    (out_dir / META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def load_bm25(path: Path):
    """Plik powstaje lokalnie w build_index - pickle z własnego źródła jest bezpieczny."""
    with open(path, "rb") as f:
        return pickle.load(f)
