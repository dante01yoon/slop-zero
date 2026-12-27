from __future__ import annotations

import logging
from importlib.util import find_spec
from typing import Any

from pydantic import BaseModel, Field

from worker.core.language import Lang, split_sentences
from worker.core.similarity import SimilarityGuard

logger = logging.getLogger(__name__)

# A single sentence as evidence misses merged sentences; a whole text as evidence makes the model unreliable
EVIDENCE_SENTENCES = 3
MIN_ENTAILMENT = 0.5
MIN_SHARE = 0.8


class MeaningCheckError(RuntimeError):
    """The meaning check is installed but could not run, so no rewrite can be approved."""


class MeaningReport(BaseModel):
    kept: float = Field(description="Share of source sentences that the rewrite still supports")
    supported: float = Field(description="Share of rewritten sentences that the source supports")
    dropped_or_changed: list[str] = Field(default_factory=list, description="Source sentences to check")
    unsupported: list[str] = Field(default_factory=list, description="Rewritten sentences to check")

    @property
    def passed(self) -> bool:
        return min(self.kept, self.supported) >= MIN_SHARE


class MeaningGuard:
    """Checks with an entailment model that a rewrite drops, changes, and adds no claims.

    Embedding similarity stays high when a rewrite drops half the text or invents a detail.
    """

    def __init__(self, similarity: SimilarityGuard, model_id: str) -> None:
        self.similarity = similarity
        self.model_id = model_id
        self._model: Any = None
        self._tokenizer: Any = None
        self._device = "cpu"
        self._unavailable = not model_id

    def load(self) -> None:
        if self._model is not None or self._unavailable:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            from worker.detectors.hf_classifiers import _pick_device

            self._device = _pick_device()
            logger.info("Loading meaning model %s on %s", self.model_id, self._device)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            dtype = torch.float32 if self._device == "cpu" else torch.float16
            model = AutoModelForSequenceClassification.from_pretrained(self.model_id, dtype=dtype)
            self._model = model.to(self._device).eval()
        except ImportError as exc:
            logger.warning("Meaning check not installed (%s); only similarity and lost terms are checked", exc)
            self._unavailable = True
        except Exception as exc:
            raise MeaningCheckError(
                f"Meaning model {self.model_id} failed to load: {exc}. Free some memory and try again, "
                "or leave MEANING_MODEL empty to accept rewrites without the check."
            ) from exc

    def check(self, original: str, rewritten: str, lang: Lang = "en") -> MeaningReport | None:
        """Return None when the models are not installed. Raise MeaningCheckError when they fail to load."""
        source, result = split_sentences(original, lang), split_sentences(rewritten, lang)
        if not source or not result:
            return MeaningReport(kept=0.0, supported=0.0)
        self.load()
        embedder = self.similarity.embedder(lang)
        if self._unavailable:
            return None
        if embedder is None:
            if find_spec("sentence_transformers") is None:
                return None
            raise MeaningCheckError("The similarity model failed to load, so the meaning check cannot run.")
        a = embedder.encode(source, normalize_embeddings=True)
        b = embedder.encode(result, normalize_embeddings=True)
        kept = self._entailed(source, result, a @ b.T)
        supported = self._entailed(result, source, b @ a.T)
        return MeaningReport(
            kept=round(sum(kept) / len(kept), 3),
            supported=round(sum(supported) / len(supported), 3),
            dropped_or_changed=[s for s, ok in zip(source, kept, strict=True) if not ok],
            unsupported=[s for s, ok in zip(result, supported, strict=True) if not ok],
        )

    def _entailed(self, claims: list[str], evidence: list[str], closeness: Any) -> list[bool]:
        nearest = [sorted(range(len(evidence)), key=lambda j, r=row: -r[j]) for row in closeness]
        several = [" ".join(evidence[j] for j in sorted(order[:EVIDENCE_SENTENCES])) for order in nearest]
        scores = self._scores([evidence[order[0]] for order in nearest] + several, claims + claims)
        return [max(one, more) >= MIN_ENTAILMENT for one, more in zip(scores, scores[len(claims) :], strict=False)]

    def _scores(self, premises: list[str], hypotheses: list[str]) -> list[float]:
        import torch

        entailment = {str(v).lower(): int(k) for k, v in self._model.config.id2label.items()}["entailment"]
        out: list[float] = []
        for i in range(0, len(premises), 16):
            batch = self._tokenizer(
                premises[i : i + 16], hypotheses[i : i + 16],
                truncation=True, max_length=384, padding=True, return_tensors="pt",
            ).to(self._device)  # fmt: skip
            with torch.no_grad():
                out += self._model(**batch).logits.float().softmax(-1)[:, entailment].tolist()
        return out
