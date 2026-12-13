"""CLI: build-index, ask, evaluate.

Przykłady:
    python -m rag.cli download
    python -m rag.cli build-index --chunk-size 256
    python -m rag.cli ask "Jak złożyć wniosek o egzamin poprawkowy?" --method hybrid --k 5
    python -m rag.cli evaluate --experiment E1
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config


def cmd_download(cfg: dict, force: bool) -> None:
    """Pobiera dokumenty z manifestu do raw_dir."""
    from .config import load_yaml
    from .download import download_corpus
    errors = download_corpus(load_yaml(cfg["manifest"]), cfg["raw_dir"], force=force)
    if errors:
        raise SystemExit(f"Nie pobrano {len(errors)} dokumentów")


def cmd_build_index(cfg: dict) -> None:
    """loader -> chunker -> indexer dla cfg['chunk_size']."""
    raise NotImplementedError


def cmd_ask(cfg: dict, question: str) -> None:
    """retriever -> generator; drukuje odpowiedź i listę źródeł [n] tytuł, s. X, URL."""
    raise NotImplementedError


def cmd_evaluate(cfg: dict, experiment: str) -> None:
    from eval.run_experiments import run_experiment
    run_experiment(cfg, experiment)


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

    a = sub.add_parser("ask", help="zadaj pytanie")
    a.add_argument("question")
    a.add_argument("--method", choices=["keyword", "semantic", "hybrid"])
    a.add_argument("--k", type=int)
    a.add_argument("--chunk-size", type=int, dest="chunk_size")
    a.add_argument("--llm", choices=["local", "api"])

    e = sub.add_parser("evaluate", help="uruchom eksperyment")
    e.add_argument("--experiment", choices=["E1", "E2", "E3"], required=True)

    args = p.parse_args(argv)
    overrides = {k: getattr(args, k, None) for k in ("chunk_size", "method", "k", "llm")}
    cfg = load_config(args.config, **overrides)

    if args.command == "download":
        cmd_download(cfg, args.force)
    elif args.command == "build-index":
        cmd_build_index(cfg)
    elif args.command == "ask":
        cmd_ask(cfg, args.question)
    elif args.command == "evaluate":
        cmd_evaluate(cfg, args.experiment)


if __name__ == "__main__":
    main()
