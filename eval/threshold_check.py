"""Czułość recall@k i MRR na próg trafności chunka (0.5 używany w E1-E3, 0.9 = prawie cały cytat).

    python -m eval.threshold_check      # liczy z results/answers.csv, nic nie generuje
"""
from __future__ import annotations

import sys
from pathlib import Path

from rag.config import index_path, load_config
from rag.indexer import CHUNKS_FILE, load_chunks

from .metrics import quote_overlap
from .run_experiments import load_questions, read_csv, write_csv

THRESHOLDS = (0.5, 0.7, 0.9)


def main() -> None:
    cfg = load_config()
    results = Path(cfg["results_dir"])
    questions = {q.id: q for q in load_questions(cfg["questions"]) if q.type != "unanswerable"}
    configs: dict[tuple, dict[str, list[str]]] = {}
    for r in read_csv(results / "answers.csv"):
        if r["question_id"] in questions:
            key = (int(r["chunk_size"]), int(r["k"]), r["method"])
            configs.setdefault(key, {})[r["question_id"]] = r["retrieved_ids"].split(";")

    chunks = {size: {c.id: c for c in load_chunks(index_path(cfg, size) / CHUNKS_FILE)}
              for size in {key[0] for key in configs}}
    out = []
    for (size, k, method), by_q in sorted(configs.items()):
        row = {"chunk_size": size, "k": k, "method": method, "n": len(by_q)}
        for t in THRESHOLDS:
            ranks = []
            for qid, ids in by_q.items():
                hit = [rank for rank, cid in enumerate(ids, 1) if cid and any(
                    chunks[size][cid].doc_id == e.doc_id
                    and quote_overlap(chunks[size][cid].text, e.quote) >= t
                    for e in questions[qid].evidence)]
                ranks.append(hit[0] if hit else None)
            row[f"recall_{t}"] = round(sum(r is not None for r in ranks) / len(ranks), 3)
            row[f"mrr_{t}"] = round(sum(1 / r for r in ranks if r) / len(ranks), 3)
            multi = [sum(any(chunks[size][c].doc_id == e.doc_id
                             and quote_overlap(chunks[size][c].text, e.quote) >= t
                             for c in ids if c) for e in questions[qid].evidence)
                     / len(questions[qid].evidence)
                     for qid, ids in by_q.items() if questions[qid].type == "multi"]
            row[f"multi_coverage_{t}"] = round(sum(multi) / len(multi), 3) if multi else None
        out.append(row)
        print(row)
    write_csv(results / "threshold_check.csv", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
