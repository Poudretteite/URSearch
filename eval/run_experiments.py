"""Eksperymenty E1-E3. Wyniki: results/<eksperyment>_*.csv.

E1: chunk_size x k, semantic, model lokalny  -> recall@k, MRR, key-fact coverage, refusal
E2: najlepszy chunk_size, keyword/semantic/hybrid -> te same metryki, też per typ pytania
E3: najlepsza konfiguracja, model lokalny vs API -> CSV z pustymi kolumnami do oceny ręcznej
E4: analiza błędów na ręcznie ocenionym pliku z E3 (run_e4 liczy podsumowanie).

Wszystkie odpowiedzi trafiają do jednej pamięci podręcznej results/answers.csv
(klucz: model + konfiguracja + pytanie), zapisywanej po każdym pytaniu:
- przerwany eksperyment wznawia się od miejsca przerwania,
- E2 nie liczy ponownie konfiguracji semantic, którą policzył E1, a E3 - modelu lokalnego,
- w cache są tylko surowe dane (id chunków, odpowiedź, cytowania); metryki liczone są
  przy każdym podsumowaniu, więc poprawka w metrics.py nie wymaga ponownej generacji.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

from rag.config import index_path, load_yaml
from rag.indexer import CHUNKS_FILE, load_chunks
from rag.models import Chunk, Evidence, ReferenceQuestion, RetrievedChunk

from .metrics import (evidence_coverage, first_relevant_rank, key_fact_coverage,
                      mean_reciprocal_rank, rate, recall_at_k)

MANUAL_COLUMNS = ["score", "citation_ok", "error_cause", "notes"]
# score: correct / partial / incorrect
# error_cause: retrieval / generation / missing_refusal / wrong_refusal / extraction

ANSWERS_FILE = "answers.csv"
ANSWER_COLUMNS = ["model", "config", "chunk_size", "k", "method", "question_id", "type",
                  "retrieved_ids", "answer", "cited_numbers", "refused", "latency_s",
                  "input_tokens", "output_tokens", "cost_usd_paid_tier", "timestamp"]
QUESTION_TYPES = ["single", "multi", "unanswerable"]


def load_questions(path: str | Path) -> list[ReferenceQuestion]:
    data = load_yaml(path)
    out = []
    for q in data["questions"]:
        ev = [Evidence(**e) for e in q.get("evidence", [])]
        out.append(ReferenceQuestion(
            id=q["id"], question=q["question"], type=q["type"],
            expected_answer=q.get("expected_answer"),
            key_facts=q.get("key_facts", []), evidence=ev,
        ))
    return out


def config_name(chunk_size: int, k: int, method: str) -> str:
    return f"chunk{chunk_size}_k{k}_{method}"


# --- pamięć podręczna odpowiedzi ------------------------------------------------

class AnswerCache:
    """results/answers.csv: wiersz dopisywany i zapisywany na dysk po każdym pytaniu."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.rows: dict[tuple[str, str, str], dict[str, str]] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.rows[(row["model"], row["config"], row["question_id"])] = row

    def get(self, model: str, config: str, qid: str) -> dict[str, str] | None:
        return self.rows.get((model, config, qid))

    def retrieved_ids(self, config: str, qid: str) -> list[str] | None:
        """Fragmenty znalezione już dla tej konfiguracji i pytania (przy dowolnym modelu)."""
        for (_, cfg_name, question_id), row in self.rows.items():
            if cfg_name == config and question_id == qid:
                return [c for c in row["retrieved_ids"].split(";") if c]
        return None

    def add(self, row: dict[str, Any]) -> None:
        new_file = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ANSWER_COLUMNS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        self.rows[(row["model"], row["config"], row["question_id"])] = {
            k: str(v) for k, v in row.items()}


class Runner:
    """Wspólne zasoby eksperymentów: pytania, cache, retrievery (po jednym na rozmiar,
    ze wspólnym modelem embeddingów), klienci LLM i metadane dokumentów."""

    def __init__(self, cfg: dict, limit: int | None = None):
        from rag.generator import doc_meta_from_manifest

        self.cfg = cfg
        self.questions = load_questions(cfg["questions"])[:limit]
        self.results = Path(cfg["results_dir"])
        self.cache = AnswerCache(self.results / ANSWERS_FILE)
        self.doc_meta = doc_meta_from_manifest(load_yaml(cfg["manifest"]))
        self._retrievers: dict[int, Any] = {}
        self._clients: dict[str, Any] = {}
        self._chunks: dict[int, dict[str, Chunk]] = {}

    def retriever(self, size: int):
        from rag.retriever import Retriever
        if size not in self._retrievers:
            r = Retriever.from_config(self.cfg, size)
            shared = next(iter(self._retrievers.values()), None)
            if shared is not None:
                r._model = shared._model      # jeden model e5 w pamięci, nie trzy
            self._retrievers[size] = r
        return self._retrievers[size]

    def client(self, llm: str):
        from rag.llm import make_client
        if llm not in self._clients:
            self._clients[llm] = make_client({**self.cfg, "llm": llm})
        return self._clients[llm]

    def chunks(self, size: int) -> dict[str, Chunk]:
        if size not in self._chunks:
            self._chunks[size] = {c.id: c for c in load_chunks(index_path(self.cfg, size) / CHUNKS_FILE)}
        return self._chunks[size]

    def retrieve(self, q: ReferenceQuestion, size: int, k: int, method: str) -> list[RetrievedChunk]:
        """Wyszukiwanie nie zależy od LLM, więc wynik zapisany przy innym modelu jest używany
        ponownie - w E3 oba modele dostają dokładnie te same fragmenty. Score nie jest
        zapisywany w answers.csv (i nie trafia do promptu), stąd 0.0."""
        ids = self.cache.retrieved_ids(config_name(size, k, method), q.id)
        if ids is None:
            return self.retriever(size).retrieve(q.question, k, method)
        return [RetrievedChunk(self.chunks(size)[c], 0.0, rank) for rank, c in enumerate(ids, 1)]

    def run(self, size: int, k: int, method: str, llm: str) -> list[dict[str, str]]:
        """Odpowiedzi na wszystkie pytania w danej konfiguracji (z cache albo nowe)."""
        from rag.generator import Generator

        client = self.client(llm)
        config = config_name(size, k, method)
        todo = [q for q in self.questions if self.cache.get(client.name, config, q.id) is None]
        print(f"[{client.name} | {config}] do wygenerowania: {len(todo)}/{len(self.questions)}")
        generator = Generator(client, self.cfg["refusal_sentence"], self.doc_meta)
        t_start = time.perf_counter()
        for i, q in enumerate(todo, 1):
            retrieved = self.retrieve(q, size, k, method)
            response, citations, refused = generator.answer(q.question, retrieved)
            self.cache.add({
                "model": client.name, "config": config, "chunk_size": size, "k": k,
                "method": method, "question_id": q.id, "type": q.type,
                "retrieved_ids": ";".join(r.chunk.id for r in retrieved),
                "answer": response.text,
                "cited_numbers": ";".join(str(c.number) for c in citations),
                "refused": refused, "latency_s": round(response.latency_s, 2),
                "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                "cost_usd_paid_tier": round(client.cost(response), 6),
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            })
            elapsed = time.perf_counter() - t_start
            eta = elapsed / i * (len(todo) - i)
            print(f"  {q.id} {response.latency_s:5.1f} s  {'ODMOWA' if refused else 'odp.'}"
                  f"  ({i}/{len(todo)}, zostało ~{eta / 60:.0f} min)")
        return [self.cache.get(client.name, config, q.id) for q in self.questions]


# --- metryki per odpowiedź i podsumowania ---------------------------------------

def score_row(row: dict[str, str], q: ReferenceQuestion, chunks: dict[str, Chunk]) -> dict[str, Any]:
    """Metryki jednej odpowiedzi, liczone z surowych danych z cache."""
    retrieved = [chunks[cid] for cid in row["retrieved_ids"].split(";") if cid]
    cited = [retrieved[int(n) - 1] for n in row["cited_numbers"].split(";")
             if n and 1 <= int(n) <= len(retrieved)]
    refused = row["refused"] == "True"
    answerable = q.type != "unanswerable"
    return {
        "rank": first_relevant_rank(retrieved, q.evidence) if answerable else None,
        "evidence_coverage": evidence_coverage(retrieved, q.evidence) if answerable else None,
        "key_fact_coverage": key_fact_coverage(row["answer"], q.key_facts) if answerable else None,
        "refused": refused,
        "has_citation": bool(cited),
        # czy choć jedno cytowanie wskazuje trafny chunk (automatyczna kontrola cytowań)
        "cited_relevant": (first_relevant_rank(cited, q.evidence) is not None) if answerable and cited else None,
        "latency_s": float(row["latency_s"]),
        "input_tokens": int(row["input_tokens"]),
        "output_tokens": int(row["output_tokens"]),
        "cost_usd_paid_tier": float(row["cost_usd_paid_tier"]),
    }


def summarize(scored: list[tuple[ReferenceQuestion, dict[str, Any]]], k: int) -> dict[str, Any]:
    """Agregaty dla jednej konfiguracji. Metryki retrievalu i faktów liczone tylko na
    pytaniach z odpowiedzią; poprawne odmowy - na pytaniach bez odpowiedzi."""
    ans = [s for q, s in scored if q.type != "unanswerable"]
    unans = [s for q, s in scored if q.type == "unanswerable"]
    multi = [s for q, s in scored if q.type == "multi"]
    answered = [s for s in ans if not s["refused"]]
    ranks = [s["rank"] for s in ans]
    cited = [s["cited_relevant"] for s in answered if s["cited_relevant"] is not None]

    def avg(values: Iterable[float]) -> float | None:
        values = list(values)
        return round(mean(values), 3) if values else None

    return {
        "n_questions": len(scored),
        "recall_at_k": round(recall_at_k(ranks, k), 3) if ranks else None,
        "mrr": round(mean_reciprocal_rank(ranks), 3) if ranks else None,
        "multi_evidence_coverage": avg(s["evidence_coverage"] for s in multi),
        "key_fact_coverage": avg(s["key_fact_coverage"] for s in ans),
        "false_refusal_rate": round(rate([s["refused"] for s in ans]), 3) if ans else None,
        "correct_refusal_rate": round(rate([s["refused"] for s in unans]), 3) if unans else None,
        "citation_rate": round(rate([s["has_citation"] for s in answered]), 3) if answered else None,
        "cited_relevant_rate": round(rate(cited), 3) if cited else None,
        "mean_latency_s": avg(s["latency_s"] for _, s in scored),
        "median_latency_s": round(median(s["latency_s"] for _, s in scored), 2) if scored else None,
        "mean_input_tokens": avg(s["input_tokens"] for _, s in scored),
        "mean_output_tokens": avg(s["output_tokens"] for _, s in scored),
        "cost_usd_paid_tier_total": round(sum(s["cost_usd_paid_tier"] for _, s in scored), 4),
    }


def _score_all(runner: Runner, rows: list[dict[str, str]], size: int):
    chunks = runner.chunks(size)
    return [(q, score_row(r, q, chunks)) for q, r in zip(runner.questions, rows)]


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(c for r in rows for c in r))
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    print(f"Zapisano {path}")


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _num(value: Any) -> float:
    return float(value) if value not in (None, "") else -1.0


def best_e1_config(results_dir: Path) -> tuple[int, int]:
    """Najlepszy (chunk_size, k) z E1: najwyższe pokrycie kluczowych faktów (jakość
    odpowiedzi end-to-end), przy remisie wyższy recall@k, potem mniej tokenów wejścia."""
    rows = read_csv(results_dir / "E1_summary.csv")
    best = max(rows, key=lambda r: (_num(r["key_fact_coverage"]), _num(r["recall_at_k"]),
                                    -_num(r["mean_input_tokens"])))
    return int(best["chunk_size"]), int(best["k"])


def best_e2_method(results_dir: Path) -> str:
    rows = [r for r in read_csv(results_dir / "E2_summary.csv") if r["question_type"] == "all"]
    return max(rows, key=lambda r: (_num(r["key_fact_coverage"]), _num(r["recall_at_k"])))["method"]


# --- eksperymenty ---------------------------------------------------------------

def run_e1(runner: Runner) -> None:
    e1 = runner.cfg["experiments"]["E1"]
    llm = e1.get("llm", runner.cfg["llm"])
    summary = []
    for size in e1["chunk_sizes"]:
        for k in e1["ks"]:
            rows = runner.run(size, k, e1["method"], llm)
            summary.append({"chunk_size": size, "k": k, "method": e1["method"],
                            "model": runner.client(llm).name,
                            **summarize(_score_all(runner, rows, size), k)})
    write_csv(runner.results / "E1_summary.csv", summary)
    from .plots import plot_e1
    plot_e1(runner.results / "E1_summary.csv", runner.results / "E1.png")


def run_e2(runner: Runner) -> None:
    e2 = runner.cfg["experiments"]["E2"]
    size, k = e2.get("chunk_size"), e2.get("k")
    if not (size and k):
        size, k = best_e1_config(runner.results)
        print(f"E2: najlepsza konfiguracja z E1: chunk_size={size}, k={k}")
    llm = e2.get("llm", runner.cfg["llm"])
    summary = []
    for method in e2["methods"]:
        scored = _score_all(runner, runner.run(size, k, method, llm), size)
        for qtype in ["all", *QUESTION_TYPES]:
            part = [(q, s) for q, s in scored if qtype == "all" or q.type == qtype]
            if part:
                summary.append({"method": method, "question_type": qtype, "chunk_size": size,
                                "k": k, "model": runner.client(llm).name, **summarize(part, k)})
    write_csv(runner.results / "E2_summary.csv", summary)
    from .plots import plot_e2
    plot_e2(runner.results / "E2_summary.csv", runner.results / "E2.png")


def run_e3(runner: Runner) -> None:
    """Model lokalny vs API w najlepszej konfiguracji. E3_answers.csv ma kolumny do oceny
    ręcznej; przy ponownym uruchomieniu wpisane oceny są zachowywane."""
    e3 = runner.cfg["experiments"].get("E3", {})
    size, k = e3.get("chunk_size"), e3.get("k")
    if not (size and k):
        size, k = best_e1_config(runner.results)
    method = e3.get("method") or best_e2_method(runner.results)
    print(f"E3: chunk_size={size}, k={k}, method={method}")

    out = runner.results / "E3_answers.csv"
    manual: dict[tuple[str, str], dict[str, str]] = {}
    if out.exists():
        for r in read_csv(out):
            manual[(r["model"], r["question_id"])] = {c: r.get(c, "") for c in MANUAL_COLUMNS}

    answers, summary = [], []
    for llm in e3.get("llms", ["local", "api"]):
        rows = runner.run(size, k, method, llm)
        scored = _score_all(runner, rows, size)
        model = runner.client(llm).name
        summary.append({"model": model, "chunk_size": size, "k": k, "method": method,
                        **summarize(scored, k)})
        chunks = runner.chunks(size)
        for (q, s), r in zip(scored, rows):
            retrieved = [chunks[c] for c in r["retrieved_ids"].split(";") if c]
            answers.append({
                "model": model, "question_id": q.id, "type": q.type, "question": q.question,
                "expected_answer": q.expected_answer or "", "answer": r["answer"],
                "sources": " | ".join(f"[{n}] {chunks_label(retrieved, n, runner.doc_meta)}"
                                      for n in map(int, filter(None, r["cited_numbers"].split(";")))
                                      if 1 <= n <= len(retrieved)),
                "retrieval_rank": s["rank"] if s["rank"] is not None else "",
                "key_fact_coverage": s["key_fact_coverage"] if s["key_fact_coverage"] is not None else "",
                "refused": s["refused"], "latency_s": s["latency_s"],
                **manual.get((model, q.id), {c: "" for c in MANUAL_COLUMNS}),
            })
    write_csv(out, answers)
    write_csv(runner.results / "E3_summary.csv", summary)


def chunks_label(retrieved: list[Chunk], n: int, doc_meta: dict) -> str:
    from rag.generator import source_label
    c = retrieved[n - 1]
    return source_label(doc_meta, c.doc_id, c.page)


SCORES = ["correct", "partial", "incorrect"]
ERROR_CAUSES = ["retrieval", "generation", "missing_refusal", "wrong_refusal", "extraction"]


def run_e4(cfg: dict) -> None:
    """Analiza błędów na ręcznie ocenionym E3_answers.csv (bez generowania).

    Wypełnij w E3_answers.csv: score (correct/partial/incorrect), citation_ok (yes/no,
    puste gdy brak cytowań lub odmowa), error_cause dla partial/incorrect
    (retrieval/generation/missing_refusal/wrong_refusal/extraction).
    """
    results = Path(cfg["results_dir"])
    rows = read_csv(results / "E3_answers.csv")
    problems = []
    for r in rows:
        tag = f"{r['model']} {r['question_id']}"
        if r["score"] not in SCORES:
            problems.append(f"{tag}: score={r['score']!r}")
        elif r["score"] != "correct" and r["error_cause"] not in ERROR_CAUSES:
            problems.append(f"{tag}: brak/zła error_cause={r['error_cause']!r}")
        if r["citation_ok"] not in ("yes", "no", ""):
            problems.append(f"{tag}: citation_ok={r['citation_ok']!r}")
    if problems:
        print(f"Niekompletna ocena ręczna ({len(problems)}):")
        for msg in problems[:20]:
            print("  " + msg)
        raise SystemExit(1)

    summary, agreement = [], []
    for model in dict.fromkeys(r["model"] for r in rows):
        mine = [r for r in rows if r["model"] == model]
        n = len(mine)
        row: dict[str, Any] = {"model": model, "n": n}
        for sc in SCORES:
            c = sum(r["score"] == sc for r in mine)
            row[sc] = c
            row[f"{sc}_pct"] = round(100 * c / n, 1)
        cit = [r["citation_ok"] == "yes" for r in mine if r["citation_ok"]]
        row["citations_checked"] = len(cit)
        row["citation_ok_pct"] = round(100 * rate(cit), 1) if cit else None
        for cause in ERROR_CAUSES:
            row[f"cause_{cause}"] = sum(r["error_cause"] == cause for r in mine if r["score"] != "correct")
        for qtype in QUESTION_TYPES:
            part = [r for r in mine if r["type"] == qtype]
            row[f"correct_pct_{qtype}"] = round(100 * rate([r["score"] == "correct" for r in part]), 1) if part else None
        summary.append(row)
        # zgodność metryki automatycznej z oceną ręczną (pytania z odpowiedzią)
        for sc in SCORES:
            kf = [float(r["key_fact_coverage"]) for r in mine
                  if r["score"] == sc and r["key_fact_coverage"] != ""]
            agreement.append({"model": model, "score": sc, "n": len(kf),
                              "mean_key_fact_coverage": round(mean(kf), 3) if kf else None})
    write_csv(results / "E4_summary.csv", summary)
    write_csv(results / "E4_agreement.csv", agreement)


def run_experiment(cfg: dict, name: str, limit: int | None = None) -> None:
    if name == "E4":
        run_e4(cfg)
        return
    runner = Runner(cfg, limit)
    {"E1": run_e1, "E2": run_e2, "E3": run_e3}[name](runner)
