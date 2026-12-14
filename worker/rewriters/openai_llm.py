from __future__ import annotations

from typing import Any

import httpx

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
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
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
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": max(temperature, 1.15) if self.high_entropy else temperature,
            "top_p": 0.96 if self.high_entropy else top_p,
        }
        if self.high_entropy:
            # Perturb top-1/top-3 RLHF token selection for higher human-like perplexity
            payload["frequency_penalty"] = 0.35
            payload["presence_penalty"] = 0.25
        if extra:
            payload.update(extra)

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
