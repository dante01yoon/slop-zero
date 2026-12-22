from __future__ import annotations

import logging
import math
from typing import Any

from worker.core.language import Lang
from worker.detectors.base import BaseDetector, DetectorResult
from worker.detectors.hf_classifiers import _pick_device

logger = logging.getLogger(__name__)

# Curvature that maps to 50% AI. ko/es are fitted to Qwen2.5-1.5B; see "Languages" in README.md
CURVATURE_MIDPOINT: dict[Lang, float] = {"en": 1.75, "ko": 2.3, "es": 1.25}


class FastDetectGPTDetector(BaseDetector):
    """Zero-shot conditional probability curvature detector (Fast-DetectGPT style).

    Measures how much more likely the exact tokens are compared to the expected
    log-probability under the model's own conditional distribution. High positive
    z-score indicates machine-like token predictability.
    """

    name = "fast_detectgpt"
    # Chinese is left out: curvature barely separates human from AI text there (AUROC 0.73)
    languages = frozenset(CURVATURE_MIDPOINT)

    def __init__(
        self,
        model_id: str = "gpt2-medium",
        max_length: int = 768,
        multilingual_model_id: str = "Qwen/Qwen2.5-1.5B",
    ) -> None:
        self.model_id = model_id
        self.multilingual_model_id = multilingual_model_id
        self.max_length = max_length
        self._backbones: dict[str, tuple[Any, Any]] = {}
        self._device: str = "cpu"

    def load(self, lang: Lang = "en") -> None:
        model_id = self._model_id_for(lang)
        if model_id in self._backbones:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = _pick_device()
        logger.info("Loading Fast-DetectGPT backbone %s on %s", model_id, self._device)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="auto")
        model.to(self._device)
        model.eval()
        self._backbones[model_id] = (tokenizer, model)

    def _model_id_for(self, lang: Lang) -> str:
        return self.model_id if lang == "en" else self.multilingual_model_id

    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        import torch

        self.load(lang)
        model_id = self._model_id_for(lang)
        tokenizer, model = self._backbones[model_id]
        encoded = tokenizer(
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
                details={"model": model_id, "note": "too_short_for_curvature"},
                feedback=[],
            )

        with torch.no_grad():
            logits = model(**encoded).logits[:, :-1, :].float()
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
                "model": model_id,
                "device": self._device,
                "curvature": round(curvature, 3),
            },
            feedback=feedback,
        )
