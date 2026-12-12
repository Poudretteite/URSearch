from rag.generator import is_refusal, parse_citations

REFUSAL = "Dokumenty nie zawierają odpowiedzi na to pytanie."


def test_parse_citations():
    assert parse_citations("Termin to 15 X [2]. Wniosek w dziekanacie [1][2].") == [2, 1]


def test_is_refusal():
    assert is_refusal("dokumenty nie zawierają odpowiedzi na to pytanie", REFUSAL)
    assert not is_refusal("Termin to 15 października [1].", REFUSAL)
