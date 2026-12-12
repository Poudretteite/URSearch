import pytest

from rag.retriever import reciprocal_rank_fusion


def test_rrf_scores_and_order():
    result = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], rrf_k=60))
    assert result["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert result["a"] == pytest.approx(1 / 61)
    order = [cid for cid, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]])]
    assert order[0] == "b"
