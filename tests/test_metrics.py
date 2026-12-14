import pytest

from eval.metrics import (evidence_coverage, first_relevant_rank, is_relevant, key_fact_coverage,
                          mean_reciprocal_rank, normalize, quote_overlap, rate, recall_at_k)
from rag.models import Chunk, Evidence


def chunk(doc, text):
    return Chunk(f"{doc}-0", doc, 1, text, 0, len(text))


def test_recall_at_k():
    assert recall_at_k([1, 3, None, 6], k=5) == pytest.approx(0.5)


def test_mrr():
    assert mean_reciprocal_rank([1, 2, None, 4]) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)


def test_key_fact_coverage():
    answer = "Wniosek składa się w dziekanacie do 15 października."
    assert key_fact_coverage(answer, ["dziekanacie", "15 października"]) == 1.0
    assert key_fact_coverage(answer, ["dziekanacie", "USOS"]) == 0.5


def test_key_fact_variants_and_whole_words():
    assert key_fact_coverage("Opłata wynosi 1000 zł [2].", ["1 000 zł"]) == 1.0
    assert key_fact_coverage("Termin: 15.10.2026 [1]", ["15 października|15.10"]) == 1.0
    assert key_fact_coverage("Kwota 1500 zł", ["500 zł"]) == 0.0       # całe słowa, nie podciąg


def test_normalize():
    assert normalize("Opłata:\n1 000,00 zł (brutto)!") == "opłata 1000 00 zł brutto"


def test_quote_overlap_tolerates_line_breaks_and_cut():
    text = "§ 44\n1. Na uzasadniony i udokumentowany wniosek studenta, Dziekan może udzielić"
    assert quote_overlap(text, "na uzasadniony i udokumentowany wniosek studenta Dziekan") == 1.0
    # cytat przecięty granicą chunka: połowa słów obecna
    assert is_relevant("wniosek studenta Dziekan może", "uzasadniony i udokumentowany wniosek studenta Dziekan może")
    assert not is_relevant("zupełnie inny tekst o opłatach", "wniosek studenta Dziekan może")


def test_first_relevant_rank_requires_same_document():
    ev = [Evidence("reg", 28, "Dziekan może udzielić zgody na urlop")]
    retrieved = [chunk("inny", "Dziekan może udzielić zgody na urlop"),
                 chunk("reg", "opłaty za studia"),
                 chunk("reg", "1. Dziekan może udzielić zgody na urlop krótkoterminowy")]
    assert first_relevant_rank(retrieved, ev) == 3
    assert first_relevant_rank(retrieved[:2], ev) is None


def test_evidence_coverage_for_multi_questions():
    ev = [Evidence("a", 1, "stypendium socjalne"), Evidence("b", 1, "zapomoga losowa")]
    assert evidence_coverage([chunk("a", "o stypendium socjalne")], ev) == 0.5
    assert evidence_coverage([chunk("a", "stypendium socjalne"), chunk("b", "zapomoga losowa")], ev) == 1.0


def test_rate():
    assert rate([True, False, True, True]) == 0.75
    assert rate([]) == 0.0
