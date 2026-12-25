from __future__ import annotations

import re
from typing import Any

import httpx

_THINKING_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


class LLMClient:
    """Minimal async client for any OpenAI-compatible chat endpoint (Ollama, vLLM, llama.cpp, hosted)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout_seconds: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.85,
        top_p: float = 0.92,
        extra: dict[str, Any] | None = None,
    ) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        sampling = {"temperature": temperature, "top_p": top_p, **(extra or {})}
        url = f"{self.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(url, json={**payload, **sampling}, headers=headers)
            if resp.status_code == 400:
                # Reasoning models and some hosts reject sampling parameters
                resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
        choice = resp.json()["choices"][0]
        if choice.get("finish_reason") == "length":
            raise httpx.DecodingError("the model stopped at its token limit before finishing the text")
        return _THINKING_RE.sub("", choice["message"]["content"] or "").strip()
