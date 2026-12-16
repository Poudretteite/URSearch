import csv

import pytest
import yaml

from eval import run_experiments as rx
from rag.indexer import build_index
from rag.llm.base import LLMClient
from rag.models import Chunk, LLMResponse
from rag.retriever import Retriever
from tests.test_indexer import FakeEncoder

REFUSAL = "Dokumenty nie zawierają odpowiedzi na to pytanie."


class ScriptedLLM(LLMClient):
    """Odpowiada [1] z tekstem pierwszego fragmentu, a na pytanie o parking odmawia."""
    name = "fake:llm"

    def __init__(self):
        self.calls = 0

    def generate(self, prompt, system=None):
        self.calls += 1
        if "parking" in prompt:
            return LLMResponse(REFUSAL, 50, 5, 0.1)
        first = prompt.split("\n")[2]           # pierwsza linia tekstu fragmentu [1]
        return LLMResponse(f"{first} [1].", 100, 20, 0.2)


@pytest.fixture
def setup(tmp_path):
    texts = ["aaaa urlop krótkoterminowy trwa jeden miesiąc",
             "bbbb stypendium socjalne wynosi 1400 zł",
             "cccc opłata za akademik do 15 dnia miesiąca"]
    chunks = [Chunk(f"doc-{i:04d}", "doc", 1, t, 0, len(t)) for i, t in enumerate(texts)]
    index_dir = tmp_path / "indexes" / "chunk_128"
    enc = FakeEncoder()
    build_index(chunks, index_dir, enc, "passage: ")

    questions = {"questions": [
        {"id": "q1", "question": "aaaa urlop", "type": "single", "expected_answer": "miesiąc",
         "key_facts": ["jeden miesiąc"], "evidence": [{"doc_id": "doc", "page": 1, "quote": "urlop krótkoterminowy trwa jeden miesiąc"}]},
        {"id": "q2", "question": "bbbb stypendium", "type": "single", "expected_answer": "1400 zł",
         "key_facts": ["1400 zł", "15 lipca"], "evidence": [{"doc_id": "doc", "page": 1, "quote": "stypendium socjalne wynosi 1400 zł"}]},
        {"id": "q3", "question": "parking", "type": "unanswerable", "expected_answer": None,
         "key_facts": [], "evidence": []},
    ]}
    (tmp_path / "q.yaml").write_text(yaml.safe_dump(questions, allow_unicode=True), encoding="utf-8")
    manifest = {"base_url": "https://x", "documents": [{"id": "doc", "title": "Dok", "url": "/d.pdf", "type": "pdf"}]}
    (tmp_path / "m.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    cfg = {"questions": str(tmp_path / "q.yaml"), "manifest": str(tmp_path / "m.yaml"),
           "results_dir": str(tmp_path / "results"), "index_dir": str(tmp_path / "indexes"),
           "refusal_sentence": REFUSAL, "llm": "local",
           "embedding_model": "fake", "query_prefix": "query: ",
           "experiments": {"E1": {"chunk_sizes": [128], "ks": [1, 2], "method": "semantic"},
                           "E2": {"methods": ["keyword", "semantic"]},
                           "E3": {"llms": ["local"]}}}

    def make_runner():
        runner = rx.Runner(cfg)
        runner._retrievers[128] = Retriever(index_dir, "fake", "query: ", model=enc)
        runner._clients["local"] = llm
        return runner

    llm = ScriptedLLM()
    return cfg, make_runner, llm, tmp_path


def test_second_model_reuses_saved_retrieval(setup):
    _, make_runner, _, _ = setup
    first = make_runner().run(128, 2, "semantic", "local")
    other = ScriptedLLM()
    other.name = "fake:other"
    runner = make_runner()
    runner._clients["api"] = other
    runner._retrievers.clear()
    runner.retriever = lambda size: pytest.fail("wyszukiwanie nie powinno być powtarzane")
    second = runner.run(128, 2, "semantic", "api")
    assert other.calls == 3
    assert [r["retrieved_ids"] for r in second] == [r["retrieved_ids"] for r in first]


def test_run_caches_and_resumes(setup):
    cfg, make_runner, llm, _ = setup
    rows = make_runner().run(128, 2, "semantic", "local")
    assert [r["question_id"] for r in rows] == ["q1", "q2", "q3"]
    assert llm.calls == 3
    # nowy Runner czyta cache z dysku - nic nie generuje ponownie
    make_runner().run(128, 2, "semantic", "local")
    assert llm.calls == 3


def test_score_and_summary(setup):
    cfg, make_runner, llm, _ = setup
    runner = make_runner()
    scored = rx._score_all(runner, runner.run(128, 2, "semantic", "local"), 128)
    s = rx.summarize(scored, k=2)
    assert s["recall_at_k"] == 1.0
    assert s["mrr"] == 1.0
    assert s["key_fact_coverage"] == pytest.approx((1.0 + 0.5) / 2)   # q2: 1 z 2 faktów
    assert s["correct_refusal_rate"] == 1.0
    assert s["false_refusal_rate"] == 0.0
    assert s["cited_relevant_rate"] == 1.0


def test_e1_e2_e3_end_to_end_keeps_manual_scores(setup, monkeypatch):
    cfg, make_runner, llm, tmp = setup
    monkeypatch.setattr("eval.plots.plot_e1", lambda *a: None)
    monkeypatch.setattr("eval.plots.plot_e2", lambda *a: None)
    rx.run_e1(make_runner())
    assert rx.best_e1_config(tmp / "results")[0] == 128
    rx.run_e2(make_runner())
    rx.run_e3(make_runner())

    path = tmp / "results" / "E3_answers.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert {c for c in rx.MANUAL_COLUMNS} <= set(rows[0])
    rows[0]["score"] = "correct"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # E4 odmawia liczenia, dopóki ocena ręczna jest niekompletna
    with pytest.raises(SystemExit):
        rx.run_e4(cfg)

    calls = llm.calls
    rx.run_e3(make_runner())                     # ponowne uruchomienie
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert rows[0]["score"] == "correct"          # ocena ręczna zachowana
    assert llm.calls == calls                     # wszystko z cache

    # pełna ocena ręczna -> podsumowanie E4
    for r in rows[1:]:
        r["score"], r["error_cause"] = "incorrect", "generation"
    rows[0]["citation_ok"] = "yes"
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    rx.run_e4(cfg)
    e4 = list(csv.DictReader(open(tmp / "results" / "E4_summary.csv", encoding="utf-8")))
    assert e4[0]["correct"] == "1" and e4[0]["incorrect"] == "2"
    assert e4[0]["cause_generation"] == "2" and e4[0]["citation_ok_pct"] == "100.0"
