from __future__ import annotations

from typing import Any

from worker.core.llm import LLMClient
from worker.rewriters.base import BaseRewriter


class OpenAILLMRewriter(BaseRewriter):
    """OpenAI-compatible LLM rewriter (Ollama, vLLM, llama.cpp, or hosted endpoints).

    Supports both standard (`llm`) and high-entropy (`high_entropy_llm`) sampling modes
    to perturb RLHF token probability distributions.
    """

    def __init__(self, client: LLMClient, high_entropy: bool = False) -> None:
        self.name = "high_entropy_llm" if high_entropy else "llm"
        self.client = client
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
            # Less predictable wording. min_p drops unlikely tokens, so the text stays coherent when hot
            temperature, top_p = max(temperature, 1.5), 1.0
            extra = {"min_p": 0.05, **(extra or {})}
        return await self.client.complete(system_prompt, user_prompt, temperature, top_p, extra)
