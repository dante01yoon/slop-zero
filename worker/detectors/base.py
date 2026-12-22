from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from worker.core.language import Lang


class DetectorResult(BaseModel):
    name: str
    ai_pct: float = Field(ge=0.0, le=100.0, description="Estimated AI/slop probability (0-100%)")
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    feedback: list[str] = Field(default_factory=list)


class BaseDetector(ABC):
    name: str
    languages: frozenset[Lang] = frozenset({"en"})

    def load(self) -> None:
        """Optional lazy/eager model initialization."""

    @abstractmethod
    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        """Evaluate text and return a DetectorResult with 0..100 ai_pct."""
