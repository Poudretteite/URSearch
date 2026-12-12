"""Wspólny interfejs dla lokalnego modelu i API."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..models import LLMResponse


class LLMClient(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str) -> LLMResponse:
        """Zwraca tekst odpowiedzi, liczbę tokenów wejścia/wyjścia i czas odpowiedzi."""

    def cost(self, response: LLMResponse) -> float:
        """Koszt wywołania w USD (lokalny model: 0)."""
        return 0.0
