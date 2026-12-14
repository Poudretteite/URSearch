"""Wspólny interfejs dla lokalnego modelu i API."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import LLMResponse


class LLMClient(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        """Zwraca tekst odpowiedzi, liczbę tokenów wejścia/wyjścia i czas odpowiedzi.
        system: instrukcje jako osobna wiadomość systemowa (modele trzymają się ich lepiej
        niż instrukcji wklejonych w treść pytania)."""

    def cost(self, response: LLMResponse) -> float:
        """Koszt wywołania w USD (lokalny model: 0)."""
        return 0.0
