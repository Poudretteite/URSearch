import pytest

from eval.metrics import key_fact_coverage, mean_reciprocal_rank, recall_at_k


def test_recall_at_k():
    assert recall_at_k([1, 3, None, 6], k=5) == pytest.approx(0.5)


def test_mrr():
    assert mean_reciprocal_rank([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_key_fact_coverage():
    answer = "Wniosek składa się w dziekanacie do 15 października."
    assert key_fact_coverage(answer, ["dziekanacie", "15 października"]) == 1.0
    assert key_fact_coverage(answer, ["dziekanacie", "USOS"]) == 0.5
