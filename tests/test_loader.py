"""Testy ekstrakcji tekstu. Nie korzystają z data/raw (pliki nie są w repozytorium):
każdy test tworzy własne małe pliki w katalogu tymczasowym."""
import docx

from rag.loader import clean_pages, extract_docx, extract_html, table_to_text


def test_table_header_fill_down_and_sections():
    rows = [
        ["Nazwa kierunku", "Poziom\nkształcenia", "Opłata", None],
        [None, None, "rok", "semestr"],
        ["Wydział Ekonomii", None, None, None],
        ["Ekonomia", "I stopień", "4 500,00 zł", "2 250,00 zł"],
        [None, "II stopień", "5 020,00 zł", "2 510,00 zł"],
        ["Wydział Filologiczny", None, None, None],
        [None, "II stopień", "5 800,00 zł", "2 900,00 zł"],
    ]
    lines = table_to_text(rows).split("\n")
    assert lines[0] == "Nazwa kierunku | Poziom kształcenia | Opłata rok | semestr"
    assert lines[1] == "Wydział Ekonomii"
    assert lines[3] == "Ekonomia | II stopień | 5 020,00 zł | 2 510,00 zł"
    # po wierszu-sekcji nie przenosimy nazwy kierunku z poprzedniego wydziału
    assert lines[5] == "II stopień | 5 800,00 zł | 2 900,00 zł"


def test_html_main_content_without_split_words(tmp_path):
    page = tmp_path / "page.html"
    page.write_text(
        "<html><body><nav>Menu</nav><div class='main-content'>"
        "<h1>Zapomoga</h1><p><strong>I</strong>nformacje ogólne</p>"
        "<ul><li>Wniosek składa się w <a href='#'>dziekanacie</a>.</li></ul>"
        "<table><tr><td>Stypendium socjalne</td><td>1400 zł</td></tr></table>"
        "</div><footer>Stopka</footer></body></html>",
        encoding="utf-8",
    )
    text = extract_html(page)[0]
    assert text.split("\n") == [
        "Zapomoga",
        "Informacje ogólne",
        "Wniosek składa się w dziekanacie.",
        "Stypendium socjalne | 1400 zł",
    ]


def test_docx_keeps_order_of_paragraphs_and_tables(tmp_path):
    path = tmp_path / "doc.docx"
    d = docx.Document()
    d.add_heading("§ 1", level=2)
    d.add_paragraph("Przed tabelą.")
    table = d.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Stypendium Rektora"
    table.cell(0, 1).text = "1500 zł"
    d.add_paragraph("Po tabeli.")
    d.save(path)
    assert extract_docx(path)[0].split("\n") == [
        "§ 1", "Przed tabelą.", "Stypendium Rektora | 1500 zł", "Po tabeli.",
    ]


def test_clean_pages_normalizes_whitespace():
    assert clean_pages(["  a   b \n\n\n c\t"]) == ["a b\nc"]
