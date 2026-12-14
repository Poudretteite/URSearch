import os
from types import SimpleNamespace

import pytest
from google.genai import errors

from rag.config import load_dotenv
from rag.llm import make_client
from rag.llm.api_client import ApiClient, DailyQuotaExceeded
from rag.llm.ollama_client import OllamaClient
from rag.models import LLMResponse


# --- Ollama --------------------------------------------------------------------

def test_ollama_sends_options_and_reads_tokens(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, json=json)
        return SimpleNamespace(status_code=200, raise_for_status=lambda: None,
                               json=lambda: {"message": {"content": " Odpowiedź [1]. "},
                                             "prompt_eval_count": 812, "eval_count": 40})

    monkeypatch.setattr("rag.llm.ollama_client.requests.post", fake_post)
    resp = OllamaClient("http://localhost:11434/", "qwen2.5:7b", num_ctx=8192,
                        stop=["<|im_start|>"]).generate("P", system="S")
    assert sent["json"]["options"]["stop"] == ["<|im_start|>"]
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["json"]["messages"] == [{"role": "system", "content": "S"}, {"role": "user", "content": "P"}]
    assert sent["json"]["stream"] is False
    assert sent["json"]["options"]["num_ctx"] == 8192
    assert sent["json"]["options"]["temperature"] == 0
    assert (resp.text, resp.input_tokens, resp.output_tokens) == ("Odpowiedź [1].", 812, 40)


# --- Gemini --------------------------------------------------------------------

def make_api(sleeps, **kw):
    params = dict(provider="gemini", model="gemini-test", api_key_env="TEST_KEY", max_tokens=100,
                  price_input_per_mtok=0.75, price_output_per_mtok=3.75,
                  min_interval_s=0, max_retries=2)
    params.update(kw)
    return ApiClient(**params, sleep=sleeps.append)


def fake_response(text="OK [1]."):
    usage = SimpleNamespace(prompt_token_count=1000, candidates_token_count=50,
                            thoughts_token_count=150)
    return SimpleNamespace(text=text, usage_metadata=usage)


def test_api_counts_thinking_tokens_as_output(monkeypatch):
    api = make_api([])
    monkeypatch.setattr(api, "_call", lambda prompt, system=None: fake_response())
    resp = api.generate("P")
    assert (resp.input_tokens, resp.output_tokens) == (1000, 200)
    assert api.cost(resp) == pytest.approx((1000 * 0.75 + 200 * 3.75) / 1e6)


def test_api_retries_on_rate_limit(monkeypatch):
    sleeps, calls = [], []

    def flaky(prompt, system=None):
        calls.append(prompt)
        if len(calls) < 3:
            raise errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        return fake_response()

    api = make_api(sleeps)
    monkeypatch.setattr(api, "_call", flaky)
    assert api.generate("P").text == "OK [1]."
    assert len(calls) == 3 and sleeps == [10, 20]       # rosnący odstęp


def test_api_gives_up_after_max_retries(monkeypatch):
    def always_429(prompt, system=None):
        raise errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    api = make_api([])
    monkeypatch.setattr(api, "_call", always_429)
    with pytest.raises(errors.ClientError):
        api.generate("P")


def test_api_does_not_retry_bad_request(monkeypatch):
    calls = []

    def bad(prompt, system=None):
        calls.append(1)
        raise errors.ClientError(400, {"error": {"message": "bad", "status": "INVALID_ARGUMENT"}})

    api = make_api([])
    monkeypatch.setattr(api, "_call", bad)
    with pytest.raises(errors.ClientError):
        api.generate("P")
    assert len(calls) == 1


def test_api_stops_at_once_on_daily_quota(monkeypatch):
    calls = []

    def daily(prompt, system=None):
        calls.append(1)
        raise errors.ClientError(429, {"error": {
            "message": "Generate content requests per day limit exceeded on Free Tier.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}})

    api = make_api([])
    monkeypatch.setattr(api, "_call", daily)
    with pytest.raises(DailyQuotaExceeded):
        api.generate("P")
    assert len(calls) == 1                               # bez ponawiania


def test_api_waits_min_interval_between_calls(monkeypatch):
    sleeps = []
    api = make_api(sleeps, min_interval_s=7)
    monkeypatch.setattr(api, "_call", lambda prompt, system=None: fake_response())
    api.generate("P1")
    api.generate("P2")
    assert len(sleeps) == 1 and 6 < sleeps[0] <= 7


def test_api_missing_key_message(monkeypatch):
    monkeypatch.delenv("TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TEST_KEY"):
        make_api([])._api_key()


# --- konfiguracja --------------------------------------------------------------

def test_make_client_local_and_api():
    cfg = {"llm": "local", "temperature": 0,
           "local": {"base_url": "http://x", "model": "m", "num_ctx": 8192},
           "api": dict(provider="gemini", model="g", api_key_env="K", max_tokens=10,
                       price_input_per_mtok=1, price_output_per_mtok=1)}
    assert make_client(cfg).name == "ollama:m"
    assert make_client({**cfg, "llm": "api"}).name == "gemini:g"


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# komentarz\nNEW_VAR="abc"\nSET_VAR=z_pliku\nEMPTY_VAR=\n', encoding="utf-8")
    monkeypatch.delenv("NEW_VAR", raising=False)
    monkeypatch.delenv("EMPTY_VAR", raising=False)
    monkeypatch.setenv("SET_VAR", "z_systemu")
    load_dotenv(env)
    assert os.environ["NEW_VAR"] == "abc"
    assert os.environ["SET_VAR"] == "z_systemu"
    assert "EMPTY_VAR" not in os.environ
