from rag.generator import (Generator, build_prompt, build_system, doc_meta_from_manifest,
                           is_refusal, parse_citations)
from rag.llm.base import LLMClient
from rag.models import Chunk, LLMResponse, RetrievedChunk

REFUSAL = "Dokumenty nie zawierają odpowiedzi na to pytanie."
DOC_META = {
    "reg": {"title": "Regulamin", "url": "https://x/reg.pdf", "type": "pdf"},
    "ds": {"title": "Miejsca w DS", "url": "https://x/ds", "type": "html"},
}


def retrieved():
    return [
        RetrievedChunk(Chunk("reg-0001", "reg", 7, "Urlop udziela Dziekan.", 0, 10), 0.9, 1),
        RetrievedChunk(Chunk("ds-0000", "ds", 1, "Miejsce kosztuje 500 zł.", 0, 10), 0.8, 2),
    ]


class FakeLLM(LLMClient):
    name = "fake"

    def __init__(self, text):
        self.text, self.prompts, self.systems = text, [], []

    def generate(self, prompt, system=None):
        self.prompts.append(prompt)
        self.systems.append(system)
        return LLMResponse(self.text, 100, 10, 0.1)


def test_parse_citations():
    assert parse_citations("Termin to 15 X [2]. Wniosek w dziekanacie [1][2].") == [2, 1]


def test_parse_citations_lists_ranges_and_out_of_range():
    assert parse_citations("A [1, 3]. B [4-5]. C [9].", n_passages=5) == [1, 3, 4, 5]
    assert parse_citations("Rok [2026] i [0].", n_passages=5) == []


def test_is_refusal():
    assert is_refusal("dokumenty nie zawierają odpowiedzi na to pytanie", REFUSAL)
    assert is_refusal("Dokumenty nie zawierają odpowiedzi na to pytanie. Fragmenty dotyczą opłat.", REFUSAL)
    assert not is_refusal("Termin to 15 października [1].", REFUSAL)


def test_build_prompt_numbers_passages_with_sources():
    prompt = build_prompt("Kto udziela urlopu?", retrieved(), DOC_META)
    assert "[1] (Regulamin, s. 7)\nUrlop udziela Dziekan." in prompt
    assert "[2] (Miejsca w DS)\nMiejsce kosztuje" in prompt     # HTML bez numeru strony
    assert prompt.endswith("Pytanie: Kto udziela urlopu?")
    assert f'"{REFUSAL}"' in build_system(REFUSAL)


def test_generator_maps_citations_to_chunks():
    llm = FakeLLM("Urlopu udziela Dziekan [1].")
    resp, citations, refused = Generator(llm, REFUSAL, DOC_META).answer("Kto?", retrieved())
    assert not refused
    assert [(c.number, c.chunk.id, c.url) for c in citations] == [(1, "reg-0001", "https://x/reg.pdf")]
    assert resp.input_tokens == 100
    assert REFUSAL in llm.systems[0] and "Kto?" in llm.prompts[0]


def test_generator_refusal_has_no_citations():
    llm = FakeLLM(REFUSAL + " [1]")
    _, citations, refused = Generator(llm, REFUSAL, DOC_META).answer("Ile kosztuje parking?", retrieved())
    assert refused and citations == []


def test_doc_meta_from_manifest_builds_urls():
    manifest = {"base_url": "https://www.ur.edu.pl",
                "documents": [{"id": "a", "title": "A", "url": "/files/a.pdf", "type": "pdf"}]}
    assert doc_meta_from_manifest(manifest) == {
        "a": {"title": "A", "url": "https://www.ur.edu.pl/files/a.pdf", "type": "pdf"}}
