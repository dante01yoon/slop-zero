from __future__ import annotations

from typing import Any

from worker.core.llm import LLMClient
from worker.rewriters.base import BaseRewriter


class OpenAILLMRewriter(BaseRewriter):
    """OpenAI-compatible LLM rewriter (Ollama, vLLM, llama.cpp, or hosted endpoints).

    Supports both standard (`llm`) and high-entropy (`high_entropy_llm`) sampling modes
    to perturb RLHF token probability distributions.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout_seconds: float = 120.0,
        high_entropy: bool = False,
    ) -> None:
        self.name = "high_entropy_llm" if high_entropy else "llm"
        self.client = LLMClient(base_url, model, api_key, timeout_seconds)
        self.high_entropy = high_entropy

    async def rewrite(
        self,
        *,
        text: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.85,
        top_p: float = 0.92,
        extra: dict[str, Any] | None = None,
    ) -> str:
        _ = text
        if self.high_entropy:
            # Perturb top-1/top-3 RLHF token selection for higher human-like perplexity
            temperature, top_p = max(temperature, 1.15), 0.96
            extra = {"frequency_penalty": 0.35, "presence_penalty": 0.25, **(extra or {})}
        return await self.client.complete(system_prompt, user_prompt, temperature, top_p, extra)
