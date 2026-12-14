import pytest

from rag.indexer import build_index
from rag.models import Chunk
from rag.retriever import Retriever, reciprocal_rank_fusion
from tests.test_indexer import FakeEncoder


def test_rrf_scores_and_order():
    result = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], rrf_k=60))
    assert result["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert result["a"] == pytest.approx(1 / 61)
    order = [cid for cid, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]])]
    assert order[0] == "b"


def test_rrf_ties_keep_first_seen_order():
    order = [cid for cid, _ in reciprocal_rank_fusion([["x", "y"], ["y", "x"]])]
    assert order == ["x", "y"]


@pytest.fixture
def retriever(tmp_path):
    # FakeEncoder: wektor = liczności liter a/b/c, więc "semantycznie" bliskie są
    # teksty z tą samą dominującą literą, a BM25 widzi tylko wspólne słowa.
    texts = [
        "aaaa regulamin studiów urlop dziekański",     # 0: semantycznie "a"
        "bbbb opłata za powtarzanie zajęć",            # 1: semantycznie "b"
        "cccc dom studenta miejsce",                   # 2: semantycznie "c"
        "bbbb urlop zdrowotny",                        # 3: "b" i słowo "urlop"
        "cccc stypendium rektora",                     # 4
    ]
    # 5 chunków, nie 4: w BM25 Okapi słowo obecne w dokładnie połowie chunków
    # ma IDF = log(1) = 0, więc "urlop" (2 z 4) dawałby wynik 0.
    chunks = [Chunk(f"d-{i:04d}", "d", 1, t, 0, len(t)) for i, t in enumerate(texts)]
    enc = FakeEncoder()
    build_index(chunks, tmp_path, enc, "passage: ")
    return Retriever(tmp_path, "fake", "query: ", rrf_k=60, rrf_candidates=10, model=enc)


def test_keyword_returns_only_matching_chunks(retriever):
    res = retriever.keyword("urlop", 5)
    assert {r.chunk.id for r in res} == {"d-0000", "d-0003"}
    assert [r.rank for r in res] == [1, 2]
    assert retriever.keyword("xyz", 5) == []


def test_semantic_uses_query_prefix_and_ranks(retriever):
    res = retriever.semantic("bbb", 2)
    assert {r.chunk.id for r in res} == {"d-0001", "d-0003"}
    assert res[0].score >= res[1].score
    assert retriever.model.seen[-1] == "query: bbb"


def test_hybrid_prefers_chunk_found_by_both(retriever):
    # "urlop" (BM25: 0 i 3) + litery "b" (semantycznie: 1 i 3) -> chunk 3 w obu rankingach
    res = retriever.hybrid("bbbb urlop", 3)
    assert res[0].chunk.id == "d-0003"
    assert [r.rank for r in res] == [1, 2, 3]


def test_retrieve_unknown_method(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("x", 3, "magic")


def test_missing_index_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-index"):
        Retriever(tmp_path / "brak", "fake", "query: ")
