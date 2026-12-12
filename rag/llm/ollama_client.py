"""Lokalny model przez Ollama HTTP API."""
from __future__ import annotations

from ..models import LLMResponse
from .base import LLMClient


class OllamaClient(LLMClient):
    def __init__(self, base_url: str, model: str, temperature: float = 0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.name = f"ollama:{model}"

    def generate(self, prompt: str) -> LLMResponse:
        """POST {base_url}/api/generate z {"model", "prompt", "stream": False,
        "options": {"temperature": ...}}. Tokeny: prompt_eval_count / eval_count.
        Czas mierz time.perf_counter() wokół zapytania."""
        raise NotImplementedError
