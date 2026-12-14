"""Lokalny model przez Ollama HTTP API."""
from __future__ import annotations

import time

import requests

from ..models import LLMResponse
from .base import LLMClient


class OllamaClient(LLMClient):
    def __init__(self, base_url: str, model: str, temperature: float = 0,
                 num_ctx: int = 8192, num_predict: int = 512, seed: int = 42,
                 timeout_s: float = 600, stop: list[str] | None = None):
        """num_ctx: domyślne okno Ollamy (4096) jest za małe na k=5 chunków po 512 tokenów
        + instrukcję - Ollama po cichu obcięłaby początek promptu, czyli instrukcję.
        seed + temperature 0: powtarzalne odpowiedzi w eksperymentach."""
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.seed = seed
        self.timeout_s = timeout_s
        # qwen2.5 przy tabelach potrafi nie zakończyć tury i dopisywać kolejną
        # ("user\nFragmenty: ...") aż do num_predict - stop ucina to od razu
        self.stop = stop or []
        self.name = f"ollama:{model}"

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "seed": self.seed,
                **({"stop": self.stop} if self.stop else {}),
            },
        }
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
        except requests.ConnectionError as e:
            raise RuntimeError(f"Brak połączenia z Ollamą pod {self.base_url} - "
                               "czy Ollama jest uruchomiona?") from e
        latency = time.perf_counter() - t0
        if r.status_code == 404:
            raise RuntimeError(f"Ollama nie ma modelu {self.model} - uruchom: ollama pull {self.model}")
        r.raise_for_status()
        data = r.json()
        return LLMResponse(
            text=data.get("message", {}).get("content", "").strip(),
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            latency_s=latency,
        )
