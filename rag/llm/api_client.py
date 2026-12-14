"""Komercyjny model przez darmowy tier Gemini API. Klucz czytany ze zmiennej środowiskowej.

Darmowy tier ma limity zapytań (na minutę i na dzień), więc klient:
- czeka min_interval_s między kolejnymi zapytaniami,
- po błędzie 429 (limit na minutę) lub 5xx (przeciążenie) ponawia zapytanie z rosnącym
  odstępem (max_retries razy),
- po wyczerpaniu limitu dziennego (20 zapytań/dobę dla gemini-3.8-flash) kończy od razu
  wyjątkiem DailyQuotaExceeded, bo ponawianie tylko zużywałoby kolejne próby.
Uwaga: na darmowym tierze Google może używać treści zapytań do ulepszania usług -
tu to nie problem, bo dokumenty są publiczne.
"""
from __future__ import annotations

import os
import time
from typing import Callable

from ..models import LLMResponse
from .base import LLMClient

RETRY_CODES = {429, 500, 503}
MAX_BACKOFF_S = 60


class DailyQuotaExceeded(RuntimeError):
    """Dzienny limit darmowego tieru (np. 20 zapytań/dobę na model) - ponawianie nic nie da,
    a każda próba też zużywa limit. Odpowiedzi już zapisane zostają w cache."""


def _is_daily_quota(e) -> bool:
    return e.code == 429 and "PerDay" in str(e)


class ApiClient(LLMClient):
    def __init__(self, provider: str, model: str, api_key_env: str, max_tokens: int,
                 price_input_per_mtok: float, price_output_per_mtok: float,
                 min_interval_s: float = 7, max_retries: int = 5,
                 temperature: float = 0, sleep: Callable[[float], None] = time.sleep):
        if provider != "gemini":
            raise ValueError(f"Obsługiwany jest tylko provider 'gemini', nie '{provider}'")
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
        self._last_call = float("-inf")  # time.monotonic() ostatniego zapytania
        self._sleep = sleep              # w testach: atrapa, żeby nie czekać naprawdę
        self._client = None

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise RuntimeError(f"Brak klucza API w zmiennej środowiskowej {self.api_key_env} "
                               "(darmowy klucz: https://aistudio.google.com/apikey)")
        return key

    def _get_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self._api_key())
        return self._client

    def _wait_for_slot(self) -> None:
        wait = self._last_call + self.min_interval_s - time.monotonic()
        if wait > 0:
            self._sleep(wait)

    def _call(self, prompt: str, system: str | None = None):
        from google.genai import types
        return self._get_client().models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
            ),
        )

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        """Czas odpowiedzi mierzony tylko wokół udanego zapytania (bez czekania na limit
        i bez nieudanych prób), żeby nie zawyżać latency w E3."""
        from google.genai import errors

        for attempt in range(self.max_retries + 1):
            self._wait_for_slot()
            t0 = time.perf_counter()
            try:
                resp = self._call(prompt, system)
            except errors.APIError as e:
                self._last_call = time.monotonic()
                if _is_daily_quota(e):
                    raise DailyQuotaExceeded(
                        f"Wyczerpany dzienny limit darmowego tieru dla {self.model}. Limit odnawia "
                        "się o północy czasu pacyficznego (ok. 9:00 w Polsce); uruchom ponownie "
                        "później - zapisane odpowiedzi nie będą generowane drugi raz.") from e
                if e.code not in RETRY_CODES or attempt == self.max_retries:
                    raise
                self._sleep(min(MAX_BACKOFF_S, 10 * 2 ** attempt))
                continue
            latency = time.perf_counter() - t0
            self._last_call = time.monotonic()
            usage = resp.usage_metadata
            return LLMResponse(
                text=(resp.text or "").strip(),
                input_tokens=(usage.prompt_token_count or 0) if usage else 0,
                # cennik liczy tokeny "thinking" jako wyjście
                output_tokens=((usage.candidates_token_count or 0)
                               + (usage.thoughts_token_count or 0)) if usage else 0,
                latency_s=latency,
            )
        raise RuntimeError("unreachable")

    def cost(self, response: LLMResponse) -> float:
        """Koszt według cen płatnego tieru (na darmowym tierze faktycznie 0 USD).
        W E3 raportuj oba: faktyczny (0) i szacowany dla płatnego tieru."""
        return (response.input_tokens * self.price_in
                + response.output_tokens * self.price_out) / 1_000_000
