from __future__ import annotations

import logging
import math
from typing import Any

from worker.core.language import Lang
from worker.detectors.base import BaseDetector, DetectorResult
from worker.detectors.hf_classifiers import _pick_device

logger = logging.getLogger(__name__)

# Curvature that maps to 50% AI. Fitted to Qwen2.5-1.5B; see "Languages" in README.md.
# "en" (gpt2-medium) is kept only so eval/false_positives.py can reproduce the old default
CURVATURE_MIDPOINT: dict[Lang, float] = {"en": 1.75, "ko": 2.3, "es": 1.25}


class FastDetectGPTDetector(BaseDetector):
    """Zero-shot conditional probability curvature detector (Fast-DetectGPT style).

    Measures how much more likely the exact tokens are compared to the expected
    log-probability under the model's own conditional distribution. High positive
    z-score indicates machine-like token predictability.
    """

    name = "fast_detectgpt"
    # Chinese: curvature barely separates human from AI text (AUROC 0.73).
    # English: gpt2-medium flagged 74% of human texts (docs/detector-evaluation.md).
    languages = frozenset({"ko", "es"})

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B",
        max_length: int = 768,
    ) -> None:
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
        logger.info("Loading Fast-DetectGPT backbone %s on %s", self.model_id, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype="auto")
        self._model.to(self._device)
        self._model.eval()

    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "ko") -> DetectorResult:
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
                details={"model": self.model_id, "note": "too_short_for_curvature"},
                feedback=[],
            )

        with torch.no_grad():
            logits = self._model(**encoded).logits[:, :-1, :].float()
            labels = input_ids[:, 1:].unsqueeze(-1)
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)

            # Log-prob of the actual tokens
            token_ll = log_probs.gather(dim=-1, index=labels).squeeze(-1)
            # Expected log-prob and variance under the model's conditional distribution
            mean_ll = (probs * log_probs).sum(dim=-1)
            var_ll = (probs * (log_probs ** 2)).sum(dim=-1) - (mean_ll ** 2)

            # Conditional probability curvature discrepancy
            discrepancy = (token_ll.sum(dim=-1) - mean_ll.sum(dim=-1)) / torch.sqrt(
                torch.clamp(var_ll.sum(dim=-1), min=1e-6)
            )
            curvature = float(discrepancy.item())

        # Calibrated logistic mapping: human prose typically < 1.2, LLM prose > 2.2
        prob = 1.0 / (1.0 + math.exp(-1.15 * (curvature - CURVATURE_MIDPOINT[lang])))
        ai_pct = round(prob * 100.0, 2)

        feedback = []
        if ai_pct >= threshold_pct:
            feedback.append(
                "Token predictability (Fast-DetectGPT curvature) is high; replace overly predictable phrasing with fresher word choices and varied syntax."
            )

        return DetectorResult(
            name=self.name,
            ai_pct=ai_pct,
            passed=ai_pct < threshold_pct,
            details={
                "model": self.model_id,
                "device": self._device,
                "curvature": round(curvature, 3),
            },
            feedback=feedback,
        )
