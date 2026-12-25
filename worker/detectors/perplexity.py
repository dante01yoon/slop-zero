from __future__ import annotations

import logging
import math
from typing import Any

from worker.core.language import Lang
from worker.detectors.base import BaseDetector, DetectorResult
from worker.detectors.hf_classifiers import _pick_device

logger = logging.getLogger(__name__)


class PerplexityGateDetector(BaseDetector):
    """Measures document-level perplexity (PPL) using a small causal LM.

    Overly smooth RLHF prose typically has low PPL (10-25), which triggers ZeroGPT / Turnitin.
    Natural human prose usually sits higher (35-90). Maps low PPL -> high AI %.
    """

    name = "perplexity_gate"

    def __init__(self, model_id: str = "openai-community/gpt2-medium", max_length: int = 768) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = _pick_device()
        logger.info("Loading PerplexityGate backbone %s on %s", self.model_id, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id)
        self._model.to(self._device)
        self._model.eval()

    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        import torch

        self.load()
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self._device)

        input_ids = encoded["input_ids"]
        if input_ids.shape[1] < 8:
            return DetectorResult(
                name=self.name,
                ai_pct=50.0,
                passed=50.0 < threshold_pct,
                details={"model": self.model_id, "ppl": None},
                feedback=[],
            )

        with torch.no_grad():
            loss = self._model(input_ids=input_ids, labels=input_ids).loss
            ppl = float(math.exp(min(loss.item(), 20.0)))

        # Map PPL -> AI probability: PPL <= 18 -> ~85%+, PPL ~ 32 -> ~50%, PPL >= 50 -> ~10%
        prob = 1.0 / (1.0 + math.exp(0.11 * (ppl - 32.0)))
        ai_pct = round(prob * 100.0, 2)

        feedback = []
        if ai_pct >= threshold_pct:
            feedback.append(
                f"Perplexity is too smooth (PPL={ppl:.1f}, target >= 38); "
                "use less predictable phrasing, concrete examples, or switch to high_entropy_llm / dipper / lora backend."
            )

        return DetectorResult(
            name=self.name,
            ai_pct=ai_pct,
            passed=ai_pct < threshold_pct,
            details={"model": self.model_id, "device": self._device, "ppl": round(ppl, 2)},
            feedback=feedback,
        )
