from __future__ import annotations

import math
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
    logit: float | None = Field(
        default=None,
        exclude=True,
        description="Unrounded score. ai_pct reads 100.0 for most AI text and cannot rank two rewrites",
    )

    def distance(self, threshold_pct: float) -> float:
        """How far above the threshold the score is, in logits. 0 when it passes."""
        logit = self.logit if self.logit is not None else _logit(self.ai_pct)
        return max(0.0, logit - _logit(threshold_pct))


def _logit(pct: float) -> float:
    p = min(max(pct / 100.0, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


class BaseDetector(ABC):
    name: str
    languages: frozenset[Lang] = frozenset({"en"})

    def load(self) -> None:
        """Optional lazy/eager model initialization."""

    @abstractmethod
    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        """Evaluate text and return a DetectorResult with 0..100 ai_pct."""
