from __future__ import annotations

import logging
import math
from typing import Any, Literal

from worker.core.language import TOKEN_RE, Lang

logger = logging.getLogger(__name__)


def _ngrams(tokens: list[str], n: int = 3) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return [tuple(tokens)] if tokens else []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _char_ngrams(text: str) -> set[str]:
    joined = " ".join(TOKEN_RE.findall(text.lower()))
    return {joined[i : i + 4] for i in range(len(joined) - 3)}


class SimilarityGuard:
    """Computes semantic similarity and surface lexical overlap between original and rewritten text.

    - semantic_similarity: sentence-transformers cosine similarity (meaning preservation)
    - lexical_overlap: 3-gram containment ratio (surface phrasing / copy-paste overlap)
    """

    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        multilingual_model_id: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    ) -> None:
        self.model_id = model_id
        self.multilingual_model_id = multilingual_model_id
        self._models: dict[str, Any] = {}
        self._fallback_mode: bool = False

    @property
    def method(self) -> Literal["embedding", "lexical"]:
        return "lexical" if self._fallback_mode else "embedding"

    def load(self, lang: Lang = "en") -> None:
        model_id = self.model_id if lang == "en" else self.multilingual_model_id
        if model_id in self._models or self._fallback_mode:
            return
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading similarity model %s", model_id)
            self._models[model_id] = SentenceTransformer(model_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("sentence-transformers unavailable (%s); using character n-gram fallback", exc)
            self._fallback_mode = True

    def embedder(self, lang: Lang = "en") -> Any:
        """The sentence embedding model for a language, or None when it is not installed."""
        self.load(lang)
        return self._models.get(self.model_id if lang == "en" else self.multilingual_model_id)

    def similarity(self, original: str, rewritten: str, lang: Lang = "en") -> float:
        if not original.strip() or not rewritten.strip():
            return 0.0
        model = self.embedder(lang)
        if model is not None:
            embs = model.encode([original, rewritten], normalize_embeddings=True)
            score = float((embs[0] * embs[1]).sum())
            return round(max(0.0, min(1.0, score)), 4)
        return round(self._lexical_cosine(original, rewritten, lang), 4)

    @staticmethod
    def lexical_overlap(
        original: str, rewritten: str, n: int | None = None, lang: Lang = "en"
    ) -> tuple[float, list[str]]:
        """Return (overlap_ratio, repeated_phrases) using word 3-grams, or character 5-grams for Chinese."""
        n = n or (5 if lang == "zh" else 3)
        orig_tokens = TOKEN_RE.findall(original.lower())
        rew_tokens = TOKEN_RE.findall(rewritten.lower())
        if not orig_tokens or not rew_tokens:
            return 0.0, []
        orig_ngrams = set(_ngrams(orig_tokens, n=n))
        rew_ngrams = _ngrams(rew_tokens, n=n)
        if not rew_ngrams:
            return 0.0, []
        shared = [ng for ng in rew_ngrams if ng in orig_ngrams]
        ratio = len(shared) / len(rew_ngrams)
        unique_phrases = list(dict.fromkeys(("" if lang == "zh" else " ").join(ng) for ng in shared))[:8]
        return round(ratio, 4), unique_phrases

    @staticmethod
    def _lexical_cosine(a: str, b: str, lang: Lang = "en") -> float:
        """Overlap of character n-grams, rescaled so the default `min_similarity` of 0.75 means "same text".

        On SlopBench 2026, a raw score of 0.40 kept 93% of real English rewrites and rejected 99% of
        other texts from the same genre. Four characters are a longer unit in Korean and Chinese, so
        those use 0.25: there, 42 rewrites scored 0.38 or more and unrelated texts 0.19 or less.
        It catches off-topic output, not subtle changes of meaning.
        """
        grams_a, grams_b = _char_ngrams(a), _char_ngrams(b)
        raw = len(grams_a & grams_b) / max(math.sqrt(len(grams_a) * len(grams_b)), 1.0)
        same = 0.25 if lang in ("ko", "zh") else 0.40
        return raw / same * 0.75 if raw < same else 0.75 + (raw - same) / (1 - same) * 0.25
