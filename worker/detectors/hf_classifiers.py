from __future__ import annotations

import logging
import math
from typing import Any, ClassVar

from worker.core.language import Lang
from worker.detectors.base import BaseDetector, DetectorResult

logger = logging.getLogger(__name__)


def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _pct(logit: float) -> float:
    return round(100.0 / (1.0 + math.exp(-logit)), 2)


class DesklibDebertaDetector(BaseDetector):
    """Desklib DeBERTa-v3-large English AI text detector (RAID benchmark top tier)."""

    name = "desklib_deberta"
    model_id = "desklib/ai-text-detector-v1.01"

    def __init__(self, model_id: str | None = None, max_length: int = 768) -> None:
        if model_id:
            self.model_id = model_id
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from torch import nn
        from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

        class DesklibAIDetectionModel(PreTrainedModel):
            config_class = AutoConfig
            _tied_weights_keys: ClassVar[dict[str, str]] = {}

            def __init__(self, config: Any) -> None:
                super().__init__(config)
                self.model = AutoModel.from_config(config)
                self.classifier = nn.Linear(config.hidden_size, 1)
                self.post_init()

            def forward(self, input_ids: Any, attention_mask: Any = None) -> dict[str, Any]:
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                last_hidden = outputs[0]
                mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
                sum_embeddings = torch.sum(last_hidden * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                pooled = sum_embeddings / sum_mask
                logits = self.classifier(pooled)
                return {"logits": logits}

        self._device = _pick_device()
        logger.info("Loading %s on %s", self.model_id, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = DesklibAIDetectionModel.from_pretrained(self.model_id)
        self._model.to(self._device)
        self._model.eval()

    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        import torch

        self.load()
        encoded = self._tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)

        with torch.no_grad():
            logits = self._model(input_ids=input_ids, attention_mask=attention_mask)["logits"]
            logit = logits.float().squeeze().item()

        ai_pct = _pct(logit)
        feedback = []
        if ai_pct >= threshold_pct:
            feedback.append(
                "DeBERTa classifier flagged formal/predictable AI phrasing; restructure clauses and use more concrete, idiomatic wording."
            )
        return DetectorResult(
            name=self.name,
            ai_pct=ai_pct,
            passed=ai_pct < threshold_pct,
            details={"model": self.model_id, "device": self._device},
            feedback=feedback,
            logit=logit,
        )


class RobertaAIDetector(BaseDetector):
    """RoBERTa-based English AI detector for cross-architecture verification."""

    name = "roberta_detector"
    model_id = "fakespot-ai/roberta-base-ai-text-detection-v1"

    def __init__(self, model_id: str | None = None, max_length: int = 512) -> None:
        if model_id:
            self.model_id = model_id
        self.max_length = max_length
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._ai_label_idx: int = 1

    def load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = _pick_device()
        logger.info("Loading %s on %s", self.model_id, self._device)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        self._model.to(self._device)
        self._model.eval()

        id2label = getattr(self._model.config, "id2label", {}) or {}
        for idx, label in id2label.items():
            if any(tok in str(label).lower() for tok in ("ai", "fake", "generated", "machine", "chatgpt")):
                self._ai_label_idx = int(idx)
                break

    def _ai_logit(self, logits: Any) -> float:
        ai = self._ai_label_idx
        return (logits[ai] - logits[1 - ai]).item()

    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        import torch

        self.load()
        encoded = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            logits = self._model(**encoded).logits
            logit = self._ai_logit(logits[0].float())

        ai_pct = _pct(logit)
        feedback = []
        if ai_pct >= threshold_pct:
            feedback.append(
                "Classifier flagged AI-like transitions and tone; break symmetrical paragraph structures and avoid generic summaries."
            )
        return DetectorResult(
            name=self.name,
            ai_pct=ai_pct,
            passed=ai_pct < threshold_pct,
            details={"model": self.model_id, "device": self._device},
            feedback=feedback,
            logit=logit,
        )


class VanguardDetector(RobertaAIDetector):
    """ModernBERT-large English detector with a single AI logit."""

    name = "vanguard"
    model_id = "ShantanuT01/vanguard-ai-text-detector"
    # The raw model flags a third of human texts at 35%. See docs/detector-evaluation.md
    logit_offset = 6.49

    def _ai_logit(self, logits: Any) -> float:
        return logits[0].item() - self.logit_offset


class ChineseAIGCDetector(RobertaAIDetector):
    """Chinese RoBERTa detector; the English classifiers above do not transfer to Chinese."""

    name = "aigc_detector_zh"
    model_id = "yuchuantian/AIGC_detector_zhv3"
    languages = frozenset({"zh"})
