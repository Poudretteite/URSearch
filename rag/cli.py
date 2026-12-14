"""CLI: build-index, ask, evaluate.

Przykłady:
    python -m rag.cli download
    python -m rag.cli build-index --chunk-size 256
    python -m rag.cli build-index --all
    python -m rag.cli ask "Jak złożyć wniosek o egzamin poprawkowy?" --method hybrid --k 5
    python -m rag.cli evaluate --experiment E1
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config, load_dotenv


def cmd_download(cfg: dict, force: bool) -> None:
    """Pobiera dokumenty z manifestu do raw_dir."""
    from .config import load_yaml
    from .download import download_corpus
    errors = download_corpus(load_yaml(cfg["manifest"]), cfg["raw_dir"], force=force)
    if errors:
        raise SystemExit(f"Nie pobrano {len(errors)} dokumentów")


def cmd_build_index(cfg: dict, all_sizes: bool = False) -> None:
    """loader -> chunker -> indexer dla cfg['chunk_size'] (lub wszystkich rozmiarów z E1).

    Dokumenty, tokenizer i model embeddingów wczytywane są raz dla wszystkich rozmiarów.
    """
    import time
    from datetime import date

    from sentence_transformers import SentenceTransformer

    from .chunker import chunk_documents, e5_token_counter
    from .config import index_path, load_yaml
    from .indexer import build_index
    from .loader import load_manifest_documents

    manifest = load_yaml(cfg["manifest"])
    docs = load_manifest_documents(manifest, cfg["raw_dir"])
    print(f"Wczytano {len(docs)} dokumentów")
    count_tokens, reserved = e5_token_counter(cfg["embedding_model"], cfg["passage_prefix"])
    model = SentenceTransformer(cfg["embedding_model"], device="cpu")

    sizes = cfg["experiments"]["E1"]["chunk_sizes"] if all_sizes else [cfg["chunk_size"]]
    for size in sizes:
        t0 = time.perf_counter()
        chunks = chunk_documents(docs, size, cfg["overlap_ratio"], count_tokens, reserved)
        out = index_path(cfg, size)
        meta = {
            "chunk_size": size,
            "overlap_ratio": cfg["overlap_ratio"],
            "reserved_tokens": reserved,
            "embedding_model": cfg["embedding_model"],
            "corpus_download_date": str(manifest.get("download_date")),
            "documents": [d.id for d in docs],
            "built": date.today().isoformat(),
        }
        print(f"chunk_size={size}: {len(chunks)} chunków -> {out}")
        build_index(chunks, out, model, cfg["passage_prefix"], meta)
        print(f"  gotowe w {time.perf_counter() - t0:.0f} s")


def cmd_ask(cfg: dict, question: str, show_chunks: bool = False) -> None:
    """retriever -> generator; drukuje odpowiedź i listę źródeł [n] tytuł, s. X, URL."""
    from .config import load_yaml
    from .generator import Generator, doc_meta_from_manifest, source_label
    from .llm import make_client
    from .retriever import Retriever

    retriever = Retriever.from_config(cfg)
    retrieved = retriever.retrieve(question, cfg["k"], cfg["method"])
    doc_meta = doc_meta_from_manifest(load_yaml(cfg["manifest"]))
    llm = make_client(cfg)
    response, citations, refused = Generator(llm, cfg["refusal_sentence"], doc_meta).answer(
        question, retrieved)

    if show_chunks:
        print("Znalezione fragmenty:")
        for n, r in enumerate(retrieved, 1):
            label = source_label(doc_meta, r.chunk.doc_id, r.chunk.page)
            print(f"  [{n}] {r.score:.3f} {label}\n      {r.chunk.text[:200]!r}")
        print()
    print(response.text)
    if citations:
        print("\nŹródła:")
        for c in citations:
            print(f"  [{c.number}] {source_label(doc_meta, c.chunk.doc_id, c.chunk.page)} - {c.url}")
    elif not refused:
        print("\n(odpowiedź bez cytowań)")
    print(f"\n[{llm.name} | {cfg['method']}, k={cfg['k']}, chunk={cfg['chunk_size']} | "
          f"{response.latency_s:.1f} s | tokeny: {response.input_tokens} wej. / "
          f"{response.output_tokens} wyj.]")


def cmd_evaluate(cfg: dict, experiment: str, limit: int | None = None) -> None:
    from eval.run_experiments import run_experiment
    run_experiment(cfg, experiment, limit)


def main(argv: list[str] | None = None) -> None:
    # Polskie znaki w konsoli Windows niezależnie od jej strony kodowej.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    p = argparse.ArgumentParser(prog="rag", description="RAG nad regulaminami UR")
    p.add_argument("--config", default="config.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="pobierz dokumenty z manifestu do data/raw")
    d.add_argument("--force", action="store_true", help="pobierz ponownie istniejące pliki")

    b = sub.add_parser("build-index", help="zbuduj indeksy dla danego rozmiaru chunka")
    b.add_argument("--chunk-size", type=int, dest="chunk_size")
    b.add_argument("--all", action="store_true", dest="all_sizes",
                   help="zbuduj indeksy dla wszystkich rozmiarów z eksperymentu E1")

    a = sub.add_parser("ask", help="zadaj pytanie")
    a.add_argument("question")
    a.add_argument("--method", choices=["keyword", "semantic", "hybrid"])
    a.add_argument("--k", type=int)
    a.add_argument("--chunk-size", type=int, dest="chunk_size")
    a.add_argument("--llm", choices=["local", "api"])
    a.add_argument("--show-chunks", action="store_true", help="pokaż znalezione fragmenty")

    e = sub.add_parser("evaluate", help="uruchom eksperyment")
    e.add_argument("--experiment", choices=["E1", "E2", "E3", "E4"], required=True)
    e.add_argument("--limit", type=int, help="tylko pierwsze N pytań (próba)")

    args = p.parse_args(argv)
    load_dotenv()
    overrides = {k: getattr(args, k, None) for k in ("chunk_size", "method", "k", "llm")}
    cfg = load_config(args.config, **overrides)

    from .llm.api_client import DailyQuotaExceeded
    try:
        if args.command == "download":
            cmd_download(cfg, args.force)
        elif args.command == "build-index":
            cmd_build_index(cfg, args.all_sizes)
        elif args.command == "ask":
            cmd_ask(cfg, args.question, args.show_chunks)
        elif args.command == "evaluate":
            cmd_evaluate(cfg, args.experiment, args.limit)
    except DailyQuotaExceeded as e:
        sys.exit(f"Błąd: {e}")


if __name__ == "__main__":
    main()
