"""Komercyjny model przez darmowy tier Gemini API. Klucz czytany ze zmiennej środowiskowej.

Darmowy tier ma limity zapytań (na minutę i na dzień), więc klient:
- czeka min_interval_s między kolejnymi zapytaniami,
- po błędzie 429 ponawia zapytanie z rosnącym odstępem (max_retries razy).
Uwaga: na darmowym tierze Google może używać treści zapytań do ulepszania usług -
tu to nie problem, bo dokumenty są publiczne.
"""
from __future__ import annotations

import os

from ..models import LLMResponse
from .base import LLMClient


class ApiClient(LLMClient):
    def __init__(self, provider: str, model: str, api_key_env: str, max_tokens: int,
                 price_input_per_mtok: float, price_output_per_mtok: float,
                 min_interval_s: float = 7, max_retries: int = 5,
                 temperature: float = 0):
        self.provider = provider
        self.model = model
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.price_in = price_input_per_mtok
        self.price_out = price_output_per_mtok
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.temperature = temperature
        self.name = f"{provider}:{model}"
        self._last_call = 0.0           # time.monotonic() ostatniego zapytania

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"Brak klucza API w zmiennej środowiskowej {self.api_key_env}")
        return key

    def generate(self, prompt: str) -> LLMResponse:
        """Szkic z SDK google-genai:

            from google import genai
            from google.genai import types
            client = genai.Client(api_key=self._api_key())
            resp = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                ),
            )
            text = resp.text
            input_tokens = resp.usage_metadata.prompt_token_count
            # cennik liczy tokeny "thinking" jako wyjście - dodaj je, jeśli są
            output_tokens = (resp.usage_metadata.candidates_token_count or 0) + \
                            (resp.usage_metadata.thoughts_token_count or 0)

        Przed zapytaniem: odczekaj, aż minie min_interval_s od self._last_call.
        Czas odpowiedzi mierz time.perf_counter() tylko wokół samego zapytania
        (bez czekania na limit), żeby nie zawyżać latency w E3.
        Błąd 429 (google.genai.errors.ClientError z code == 429): odczekaj i ponów.
        """
        raise NotImplementedError

    def cost(self, response: LLMResponse) -> float:
        """Koszt według cen płatnego tieru (na darmowym tierze faktycznie 0 USD).
        W E3 raportuj oba: faktyczny (0) i szacowany dla płatnego tieru."""
        return (response.input_tokens * self.price_in
                + response.output_tokens * self.price_out) / 1_000_000
