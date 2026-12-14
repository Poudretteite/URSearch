import json

import faiss
import numpy as np

from rag.indexer import (BM25_FILE, CHUNKS_FILE, FAISS_FILE, META_FILE, build_index,
                         load_bm25, load_chunks, save_chunks, tokenize_for_bm25)
from rag.models import Chunk


class FakeEncoder:
    """Atrapa SentenceTransformer: wektor = liczności liter a/b/c, znormalizowany."""
    def __init__(self):
        self.seen = []

    def encode(self, sentences, normalize_embeddings=False, **kwargs):
        self.seen.extend(sentences)
        v = np.array([[s.count(ch) for ch in "abc"] for s in sentences], dtype="float32") + 1e-6
        return v / np.linalg.norm(v, axis=1, keepdims=True) if normalize_embeddings else v


def make_chunks():
    texts = ["aaa stypendium socjalne", "bbb opłata za powtarzanie", "ccc dom studenta"]
    return [Chunk(id=f"d-{i:04d}", doc_id="d", page=i + 1, text=t, start=i * 30, end=i * 30 + len(t))
            for i, t in enumerate(texts)]


def test_tokenize_for_bm25():
    assert tokenize_for_bm25("Wniosek o stypendium Rektora (§ 5 ust. 2) składa się do 15.10.") == \
        ["wniosek", "stypendium", "rektora", "5", "ust", "2", "składa", "15", "10"]


def test_save_and_load_chunks_roundtrip(tmp_path):
    chunks = make_chunks()
    save_chunks(chunks, tmp_path / "c.jsonl")
    assert load_chunks(tmp_path / "c.jsonl") == chunks


def test_build_index_files_and_order(tmp_path):
    chunks = make_chunks()
    enc = FakeEncoder()
    build_index(chunks, tmp_path, enc, "passage: ", meta={"chunk_size": 128})

    assert all(s.startswith("passage: ") for s in enc.seen)
    assert load_chunks(tmp_path / CHUNKS_FILE) == chunks
    meta = json.loads((tmp_path / META_FILE).read_text(encoding="utf-8"))
    assert meta == {"chunk_size": 128, "n_chunks": 3, "dim": 3}

    # wiersz i w FAISS = chunk i: zapytanie "bbb" trafia w chunk 1
    index = faiss.read_index(str(tmp_path / FAISS_FILE))
    q = enc.encode(["bbb"], normalize_embeddings=True)
    _, ids = index.search(q, 1)
    assert ids[0][0] == 1

    # pozycja i w BM25 = chunk i
    scores = load_bm25(tmp_path / BM25_FILE).get_scores(tokenize_for_bm25("dom studenta"))
    assert int(np.argmax(scores)) == 2
