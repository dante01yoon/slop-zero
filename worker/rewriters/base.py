from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseRewriter(ABC):
    """Pluggable rewriter backend interface.

    Subclass BaseRewriter and register it in `worker.rewriters.registry` to add any
    custom paraphrasing model, LoRA adapter, or external API.
    """

    name: str

    def load(self) -> None:
        """Optional eager/lazy model weight loading."""

    @abstractmethod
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
        """Generate a rewritten candidate string."""
