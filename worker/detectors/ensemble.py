from __future__ import annotations

import logging

from pydantic import BaseModel, Field

from worker.core.highlights import SlopSpan, find_slop_spans
from worker.detectors.base import BaseDetector, DetectorResult
from worker.detectors.fast_detectgpt import FastDetectGPTDetector
from worker.detectors.hf_classifiers import DesklibDebertaDetector, RobertaAIDetector
from worker.detectors.perplexity import PerplexityGateDetector
from worker.detectors.slop_heuristics import WORD_RE, SlopHeuristicsDetector

logger = logging.getLogger(__name__)


class EnsembleReport(BaseModel):
    passed: bool
    avg_ai_pct: float
    max_ai_pct: float
    target_avg_pct: float
    target_max_pct: float
    word_count: int
    short_text_warning: bool
    detectors: dict[str, DetectorResult] = Field(default_factory=dict)
    feedback: list[str] = Field(default_factory=list)
    slop_spans: list[SlopSpan] = Field(
        default_factory=list,
        description="Exact character-offset spans flagged as AI slop for red UI highlighting",
    )


class DetectorEnsemble:
    """Runs multiple independent detectors and produces per-detector % + pass verdict."""

    def __init__(self, detectors: list[BaseDetector]) -> None:
        self.detectors = detectors

    @classmethod
    def from_names(
        cls,
        names: list[str],
        fast_detectgpt_model: str = "gpt2-medium",
        preload: bool = False,
    ) -> DetectorEnsemble:
        registry: dict[str, BaseDetector] = {
            "slop_heuristics": SlopHeuristicsDetector(),
            "desklib_deberta": DesklibDebertaDetector(),
            "roberta_detector": RobertaAIDetector(),
            "fast_detectgpt": FastDetectGPTDetector(model_id=fast_detectgpt_model),
            "perplexity_gate": PerplexityGateDetector(model_id=fast_detectgpt_model),
        }
        chosen: list[BaseDetector] = []
        for name in names:
            det = registry.get(name)
            if det is None:
                logger.warning("Unknown detector '%s', skipping.", name)
                continue
            if preload:
                det.load()
            chosen.append(det)
        if not chosen:
            chosen = [SlopHeuristicsDetector()]
        return cls(chosen)

    def evaluate(
        self,
        text: str,
        target_avg_pct: float = 25.0,
        target_max_pct: float = 35.0,
    ) -> EnsembleReport:
        word_count = len(WORD_RE.findall(text))
        results: dict[str, DetectorResult] = {}
        all_feedback: list[str] = []

        for det in self.detectors:
            res = det.score(text, threshold_pct=target_max_pct)
            results[det.name] = res
            all_feedback.extend(res.feedback)

        scores = [r.ai_pct for r in results.values()]
        avg_pct = round(sum(scores) / max(len(scores), 1), 2)
        max_pct = round(max(scores) if scores else 0.0, 2)
        passed = avg_pct <= target_avg_pct and max_pct <= target_max_pct

        # Deduplicate feedback while preserving order
        deduped_feedback = list(dict.fromkeys(all_feedback))

        return EnsembleReport(
            passed=passed,
            avg_ai_pct=avg_pct,
            max_ai_pct=max_pct,
            target_avg_pct=target_avg_pct,
            target_max_pct=target_max_pct,
            word_count=word_count,
            short_text_warning=word_count < 100,
            detectors=results,
            feedback=deduped_feedback,
            slop_spans=find_slop_spans(text),
        )
