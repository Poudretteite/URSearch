from rag.chunker import chunk_document, split_sentences, PAGE_SEP
from rag.models import Document


def words(s: str) -> int:
    """Licznik 'tokenów' do testów: 1 słowo = 1 token (bez pobierania tokenizera)."""
    return len(s.split())


def make_doc(pages: list[str]) -> Document:
    return Document(id="doc", title="T", url="u", download_date="d", pages=pages)


def test_split_sentences_respects_abbreviations():
    text = "Zgodnie z ust. 2 pkt 3 student składa wniosek do 30 września 2026 r. Dziekan decyduje. Opłata wynosi 100 zł."
    assert split_sentences(text) == [
        "Zgodnie z ust. 2 pkt 3 student składa wniosek do 30 września 2026 r. Dziekan decyduje.",
        "Opłata wynosi 100 zł.",
    ]


def test_split_sentences_keeps_numbered_points():
    assert split_sentences("§ 5. Student ma prawo do urlopu. II. Opłaty") == [
        "§ 5. Student ma prawo do urlopu.",
        "II. Opłaty",
    ]


def test_chunks_respect_limit_and_cover_text():
    lines = [f"Zdanie numer {i} ma sześć słów." for i in range(40)]
    doc = make_doc(["\n".join(lines)])
    chunks = chunk_document(doc, chunk_size=30, overlap_ratio=0.15, count_tokens=words)
    assert len(chunks) > 1
    assert all(words(c.text) <= 30 for c in chunks)
    # każdy wiersz trafia do jakiegoś chunka
    joined = " ".join(c.text for c in chunks)
    assert all(line in joined for line in lines)


def test_overlap_starts_on_sentence_boundary():
    lines = [f"Zdanie {i} a b c d." for i in range(30)]     # 6 "tokenów" na zdanie
    doc = make_doc(["\n".join(lines)])
    chunks = chunk_document(doc, chunk_size=40, overlap_ratio=0.15, count_tokens=words)
    for prev, nxt in zip(chunks, chunks[1:]):
        # zakładka 6 tokenów = dokładnie ostatnie zdanie poprzedniego chunka
        assert nxt.text.split("\n")[0] == prev.text.split("\n")[-1]
        assert nxt.start < prev.end


def test_long_last_sentence_gives_word_overlap():
    sents = [" ".join(f"s{n}w{i}" for i in range(10)) + "." for n in range(6)]   # 10 "tokenów"
    doc = make_doc(["\n".join(sents)])
    chunks = chunk_document(doc, chunk_size=20, overlap_ratio=0.15, count_tokens=words)
    for prev, nxt in zip(chunks, chunks[1:]):
        # zakładka 3 tokeny: końcówka ostatniego zdania, całe słowa
        assert nxt.text.split()[:3] == prev.text.split()[-3:]
        assert all(words(c.text) <= 20 for c in chunks)


def test_pdf_lines_are_joined_into_sentences():
    page = ("Student ma prawo do urlopu\nod zajęć w przypadku choroby.\n"
            "1) pierwszy punkt\n2) drugi punkt;\nRok | Opłata\n2026 | 100 zł")
    doc = make_doc([page])
    chunks = chunk_document(doc, chunk_size=10, overlap_ratio=0.0, count_tokens=words)
    assert [c.text for c in chunks] == [
        "Student ma prawo do urlopu\nod zajęć w przypadku choroby.",
        "1) pierwszy punkt\n2) drugi punkt;\nRok | Opłata",
        "2026 | 100 zł",
    ]


def test_short_heading_sticks_to_next_text():
    page = "Wstęp kończy się tutaj.\n§ 12\nRozdział 1\n1. Student składa wniosek o stypendium w terminie."
    chunks = chunk_document(make_doc([page]), chunk_size=12, overlap_ratio=0.0, count_tokens=words)
    assert [c.text for c in chunks] == [
        "Wstęp kończy się tutaj.",
        "§ 12\nRozdział 1\n1. Student składa wniosek o stypendium w terminie.",
    ]


def test_list_without_markers_is_split_by_lines():
    # lista z DOCX: python-docx gubi numerację, więc punkty nie mają "1)" ani kropek
    page = "Do zadań KS należy:\nustalanie list a b,\nrozpatrywanie wniosków c d,\nprowadzenie spraw e f."
    chunks = chunk_document(make_doc([page]), chunk_size=8, overlap_ratio=0.0, count_tokens=words)
    assert [c.text for c in chunks] == [
        "Do zadań KS należy:\nustalanie list a b,",
        "rozpatrywanie wniosków c d,\nprowadzenie spraw e f.",
    ]


def test_no_chunk_made_only_of_overlap():
    page = "a1 b1.\na2 b2.\na3 b3.\n" + " ".join(f"w{i}" for i in range(8)) + " koniec."
    chunks = chunk_document(make_doc([page]), chunk_size=10, overlap_ratio=0.4, count_tokens=words)
    assert [c.text for c in chunks] == ["a1 b1.\na2 b2.\na3 b3.", page.split("\n")[-1]]


def test_reserved_tokens_shrink_limit():
    doc = make_doc(["\n".join(f"w{i} x y z." for i in range(20))])
    chunks = chunk_document(doc, chunk_size=20, overlap_ratio=0.0, count_tokens=words, reserved_tokens=4)
    assert all(words(c.text) <= 16 for c in chunks)


def test_long_sentence_is_split_by_words():
    doc = make_doc([" ".join(f"slowo{i}" for i in range(50))])
    chunks = chunk_document(doc, chunk_size=20, overlap_ratio=0.0, count_tokens=words)
    assert all(words(c.text) <= 20 for c in chunks)
    assert sum(words(c.text) for c in chunks) == 50


def test_page_and_offsets():
    pages = ["Strona pierwsza tekst.", "Strona druga tekst.", "Strona trzecia tekst."]
    doc = make_doc(pages)
    chunks = chunk_document(doc, chunk_size=3, overlap_ratio=0.0, count_tokens=words)
    full = PAGE_SEP.join(pages)
    assert [c.page for c in chunks] == [1, 2, 3]
    assert all(full[c.start:c.end] == c.text for c in chunks)
    assert [c.id for c in chunks] == ["doc-0000", "doc-0001", "doc-0002"]


def test_empty_document_gives_no_chunks():
    assert chunk_document(make_doc(["", ""]), 50, 0.15, words) == []
