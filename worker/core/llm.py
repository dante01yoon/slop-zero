from __future__ import annotations

import re
from typing import Any

import httpx

_THINKING_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)


class TextTooLongError(ValueError):
    """The prompt leaves too little of the context for a full rewrite."""


class LLMClient:
    """Minimal async client for any OpenAI-compatible chat endpoint (Ollama, vLLM, llama.cpp, hosted).

    With `context_tokens` set, an Ollama server is called through its native API instead, because its
    OpenAI-compatible API cannot limit the context. Ollama's own default can reach 32k tokens or more,
    which multiplies the memory a model takes.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "ollama",
        timeout_seconds: float = 120.0,
        context_tokens: int | None = None,
        keep_alive: str = "1m",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.context_tokens = context_tokens
        self.keep_alive = keep_alive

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
        async with httpx.AsyncClient(timeout=self.timeout_seconds, headers=headers) as client:
            if self.context_tokens and await self._is_ollama(client):
                content, stop_reason = await self._ollama_chat(client, payload, sampling)
            else:
                content, stop_reason = await self._openai_chat(client, payload, sampling)
        if stop_reason == "length":
            raise httpx.DecodingError("the model stopped at its token limit before finishing the text")
        return _THINKING_RE.sub("", content or "").strip()

    @property
    def _ollama_root(self) -> str:
        return self.base_url.removesuffix("/v1")

    async def _is_ollama(self, client: httpx.AsyncClient) -> bool:
        resp = await client.get(f"{self._ollama_root}/api/version")
        is_json = resp.headers.get("content-type", "").startswith("application/json")
        return resp.is_success and is_json and list(resp.json()) == ["version"]

    async def _ollama_chat(
        self, client: httpx.AsyncClient, payload: dict[str, Any], sampling: dict[str, Any]
    ) -> tuple[str | None, str | None]:
        assert self.context_tokens
        # Ollama's MLX runner accepts num_ctx but does not enforce it, so bound prompt + reply here.
        # Qwen3.5 averaged 3.9 to 6.6 UTF-8 bytes per token across en/ko/zh/es; 3 leaves a margin.
        prompt_tokens = sum(len(m["content"].encode()) for m in payload["messages"]) // 3
        reply_tokens = self.context_tokens - prompt_tokens
        if reply_tokens < prompt_tokens / 2:
            raise TextTooLongError(
                f"The text is too long for a {self.context_tokens}-token context. "
                "Split it, or raise LLM_CONTEXT_TOKENS (takes more memory)."
            )
        resp = await client.post(
            f"{self._ollama_root}/api/chat",
            json={
                **payload,
                "stream": False,
                "think": False,
                "keep_alive": self.keep_alive,
                # Fail on text that does not fit instead of silently dropping its beginning
                "truncate": False,
                "shift": False,
                "options": {**sampling, "num_ctx": self.context_tokens, "num_predict": reply_tokens},
            },
        )
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"], data.get("done_reason")

    async def _openai_chat(
        self, client: httpx.AsyncClient, payload: dict[str, Any], sampling: dict[str, Any]
    ) -> tuple[str | None, str | None]:
        url = f"{self.base_url}/chat/completions"
        resp = await client.post(url, json={**payload, **sampling})
        if resp.status_code == 400:
            # Reasoning models and some hosts reject sampling parameters
            resp = await client.post(url, json=payload)
        resp.raise_for_status()
        choice = resp.json()["choices"][0]
        return choice["message"]["content"], choice.get("finish_reason")
