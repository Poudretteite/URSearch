"""Generator: prompt z ponumerowanymi fragmentami, wywołanie LLM, parsowanie cytowań."""
from __future__ import annotations

import re
from urllib.parse import urljoin

from .llm.base import LLMClient
from .models import Citation, LLMResponse, RetrievedChunk

# Instrukcje idą jako wiadomość systemowa, a fragmenty i pytanie jako wiadomość
# użytkownika. W porównaniu na qwen2.5:7b (dokumentacja, rozdz. generacja) ten układ
# jako jedyny odpowiadał na pytania z nazwą potoczną ("urlop dziekański" ->
# "urlop krótkoterminowy"), nie dopisując informacji spoza fragmentów.
SYSTEM_TEMPLATE = """Jesteś asystentem odpowiadającym na pytania studentów Uniwersytetu Rzeszowskiego na podstawie fragmentów dokumentów uczelni.
Zasady:
- Korzystaj tylko z informacji zawartych we fragmentach. Pytania mogą używać nazw potocznych; jeśli fragment opisuje tę samą rzecz pod nazwą urzędową, odpowiedz na jego podstawie.
- Po każdym stwierdzeniu podaj numer fragmentu w nawiasie kwadratowym, np. [1] lub [2][3].
- Odpowiadaj po polsku, zwięźle.
- Tylko jeśli żaden fragment nie zawiera informacji potrzebnych do odpowiedzi, napisz dokładnie: "{refusal}\""""

USER_TEMPLATE = """Fragmenty:
{passages}

Pytanie: {question}"""


def build_system(refusal: str) -> str:
    return SYSTEM_TEMPLATE.format(refusal=refusal)


# [1], [1][2], [1, 2], [1-3] (zakres), [1–3] (półpauza)
CITATION = re.compile(r"\[(\d+(?:\s*(?:[,;]|[-–])\s*\d+)*)\]")


def doc_meta_from_manifest(manifest: dict) -> dict[str, dict]:
    """doc_id -> {"title", "url", "type"} - do opisu fragmentów i listy źródeł."""
    base = manifest.get("base_url", "")
    return {e["id"]: {"title": e["title"], "url": urljoin(base, e["url"]), "type": e["type"]}
            for e in manifest["documents"]}


def source_label(doc_meta: dict[str, dict], doc_id: str, page: int) -> str:
    """'Tytuł, s. X' - numer strony tylko dla PDF (HTML i DOCX nie mają stron)."""
    meta = doc_meta.get(doc_id, {"title": doc_id})
    if meta.get("type") == "pdf":
        return f"{meta['title']}, s. {page}"
    return meta["title"]


def build_prompt(question: str, retrieved: list[RetrievedChunk],
                 doc_meta: dict[str, dict] | None = None) -> str:
    """Wiadomość użytkownika: fragmenty jako '[n] (tytuł, s. X)\\n tekst' i pytanie."""
    doc_meta = doc_meta or {}
    passages = "\n\n".join(
        f"[{n}] ({source_label(doc_meta, r.chunk.doc_id, r.chunk.page)})\n{r.chunk.text}"
        for n, r in enumerate(retrieved, 1)
    )
    return USER_TEMPLATE.format(passages=passages, question=question)


def parse_citations(answer: str, n_passages: int | None = None) -> list[int]:
    """Wyciąga numery [n] z odpowiedzi (unikalne, w kolejności wystąpienia).
    Ignoruje numery spoza zakresu 1..n_passages (model czasem zmyśla numery)."""
    found: list[int] = []
    for group in CITATION.findall(answer):
        for part in re.split(r"\s*[,;]\s*", group):
            if re.search(r"[-–]", part):
                lo, hi = (int(x) for x in re.split(r"\s*[-–]\s*", part))
                nums = range(lo, hi + 1) if hi - lo < 20 else [lo, hi]
            else:
                nums = [int(part)]
            for n in nums:
                if n not in found and (n_passages is None or 1 <= n <= n_passages):
                    found.append(n)
    return found


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def is_refusal(answer: str, refusal: str) -> bool:
    """Czy odpowiedź jest odmową (po normalizacji tekstu).

    Wystarczy, że odpowiedź ZAWIERA zdanie odmowy - modele często dodają wyjaśnienie
    ("Dokumenty nie zawierają... Fragmenty dotyczą jedynie...")."""
    return _normalize(refusal) in _normalize(answer)


class Generator:
    def __init__(self, llm: LLMClient, refusal: str, doc_meta: dict[str, dict]):
        """doc_meta: doc_id -> {"title": ..., "url": ..., "type": ...} z manifestu."""
        self.llm = llm
        self.refusal = refusal
        self.doc_meta = doc_meta

    def answer(self, question: str, retrieved: list[RetrievedChunk]
               ) -> tuple[LLMResponse, list[Citation], bool]:
        """Zwraca (LLMResponse, list[Citation], refused: bool)."""
        prompt = build_prompt(question, retrieved, self.doc_meta)
        response = self.llm.generate(prompt, system=build_system(self.refusal))
        refused = is_refusal(response.text, self.refusal)
        citations = [] if refused else [
            Citation(
                number=n,
                chunk=retrieved[n - 1].chunk,
                title=self.doc_meta.get(retrieved[n - 1].chunk.doc_id, {}).get("title", ""),
                url=self.doc_meta.get(retrieved[n - 1].chunk.doc_id, {}).get("url", ""),
            )
            for n in parse_citations(response.text, len(retrieved))
        ]
        return response, citations, refused
