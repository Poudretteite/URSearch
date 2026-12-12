"""Eksperymenty E1-E3. Wyniki: results/<eksperyment>_*.csv.

E1: chunk_size x k, semantic, model lokalny  -> recall@k, MRR, key-fact coverage, refusal
E2: najlepszy chunk_size, keyword/semantic/hybrid -> te same metryki, też per typ pytania
E3: najlepsza konfiguracja, model lokalny vs API -> CSV z pustymi kolumnami do oceny ręcznej
E4 (analiza błędów) robisz ręcznie na pliku z E3 (kolumna error_cause).

Zapisuj wyniki przyrostowo (po każdym pytaniu), żeby przerwany E1 dało się wznowić.
"""
from __future__ import annotations

from pathlib import Path

from rag.config import load_yaml
from rag.models import Evidence, ReferenceQuestion

MANUAL_COLUMNS = ["score", "citation_ok", "error_cause", "notes"]
# score: correct / partial / incorrect
# error_cause: retrieval / generation / missing_refusal / wrong_refusal / extraction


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


def run_e1(cfg: dict) -> None:
    raise NotImplementedError


def run_e2(cfg: dict) -> None:
    raise NotImplementedError


def run_e3(cfg: dict) -> None:
    raise NotImplementedError


def run_experiment(cfg: dict, name: str) -> None:
    {"E1": run_e1, "E2": run_e2, "E3": run_e3}[name](cfg)
