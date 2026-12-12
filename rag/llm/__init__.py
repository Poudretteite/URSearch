from .base import LLMClient


def make_client(cfg: dict) -> LLMClient:
    """Wybiera implementację na podstawie cfg['llm'] (local / api)."""
    if cfg["llm"] == "local":
        from .ollama_client import OllamaClient
        return OllamaClient(**cfg["local"], temperature=cfg["temperature"])
    if cfg["llm"] == "api":
        from .api_client import ApiClient
        return ApiClient(**cfg["api"], temperature=cfg["temperature"])
    raise ValueError(f"Nieznany llm: {cfg['llm']}")
