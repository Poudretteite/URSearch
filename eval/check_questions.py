"""Kontrola zbioru pytań referencyjnych przed eksperymentami.

Dla każdego dowodu sprawdza:
1. czy cytat występuje w dokumencie na podanej stronie (dopasowanie >= 90% słów),
2. czy w indeksie każdego rozmiaru istnieje chunk, który reguła trafności z metrics.py
   uzna za trafny - inaczej recall@k dla tego pytania byłby zawsze 0 z powodu błędu
   w zbiorze, a nie w systemie.

Uruchomienie: python -m eval.check_questions
"""
from __future__ import annotations

import sys

from rag.config import index_path, load_config, load_yaml
from rag.indexer import CHUNKS_FILE, load_chunks
from rag.loader import load_manifest_documents

from .metrics import first_relevant_rank, quote_overlap
from .run_experiments import load_questions

PAGE_MATCH = 0.9


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config()
    questions = load_questions(cfg["questions"])
    docs = {d.id: d for d in load_manifest_documents(load_yaml(cfg["manifest"]), cfg["raw_dir"])}
    sizes = cfg["experiments"]["E1"]["chunk_sizes"]
    indexes = {s: load_chunks(index_path(cfg, s) / CHUNKS_FILE)
               for s in sizes if (index_path(cfg, s) / CHUNKS_FILE).exists()}

    counts: dict[str, int] = {}
    problems = 0
    for q in questions:
        counts[q.type] = counts.get(q.type, 0) + 1
        if q.type == "unanswerable":
            if q.evidence or q.key_facts:
                print(f"{q.id}: pytanie bez odpowiedzi nie powinno mieć dowodów ani faktów")
                problems += 1
            continue
        if not q.evidence or not q.key_facts:
            print(f"{q.id}: brak dowodów lub kluczowych faktów")
            problems += 1
        for ev in q.evidence:
            doc = docs.get(ev.doc_id)
            if doc is None:
                print(f"{q.id}: nieznany dokument {ev.doc_id}")
                problems += 1
                continue
            scores = [quote_overlap(p, ev.quote) for p in doc.pages]
            best = max(range(len(scores)), key=scores.__getitem__) + 1
            if not 1 <= ev.page <= len(doc.pages) or scores[ev.page - 1] < PAGE_MATCH:
                print(f"{q.id}: cytat nie pasuje do {ev.doc_id} s.{ev.page} "
                      f"(najlepiej s.{best}: {scores[best - 1]:.0%}) - {ev.quote[:60]!r}")
                problems += 1
            for size, chunks in indexes.items():
                if first_relevant_rank(chunks, [ev]) is None:
                    print(f"{q.id}: w indeksie chunk_{size} żaden chunk nie pasuje do dowodu "
                          f"{ev.doc_id} - {ev.quote[:60]!r}")
                    problems += 1

    summary = ", ".join(f"{t}: {n}" for t, n in sorted(counts.items()))
    print(f"\n{len(questions)} pytań ({summary}); indeksy: {sorted(indexes)}; problemów: {problems}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
