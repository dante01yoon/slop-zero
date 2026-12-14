from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any

logger = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[a-z0-9]+")


def _ngrams(tokens: list[str], n: int = 3) -> list[tuple[str, ...]]:
    if len(tokens) < n:
        return [tuple(tokens)] if tokens else []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


class SimilarityGuard:
    """Computes semantic similarity and surface lexical overlap between original and rewritten text.

    - semantic_similarity: sentence-transformers cosine similarity (meaning preservation)
    - lexical_overlap: 3-gram containment ratio (surface phrasing / copy-paste overlap)
    """

    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_id = model_id
        self._model: Any = None
        self._fallback_mode: bool = False

    def load(self) -> None:
        if self._model is not None or self._fallback_mode:
            return
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading similarity model %s", self.model_id)
            self._model = SentenceTransformer(self.model_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("sentence-transformers unavailable (%s); using lexical cosine fallback", exc)
            self._fallback_mode = True

    def similarity(self, original: str, rewritten: str) -> float:
        if not original.strip() or not rewritten.strip():
            return 0.0
        self.load()
        if self._model is not None:
            embs = self._model.encode([original, rewritten], normalize_embeddings=True)
            score = float((embs[0] * embs[1]).sum())
            return round(max(0.0, min(1.0, score)), 4)
        return round(self._lexical_cosine(original, rewritten), 4)

    @staticmethod
    def lexical_overlap(original: str, rewritten: str, n: int = 3) -> tuple[float, list[str]]:
        """Return (overlap_ratio, repeated_phrases) using word n-grams."""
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
        unique_phrases = list(dict.fromkeys(" ".join(ng) for ng in shared))[:8]
        return round(ratio, 4), unique_phrases

    @staticmethod
    def _lexical_cosine(a: str, b: str) -> float:
        va = Counter(TOKEN_RE.findall(a.lower()))
        vb = Counter(TOKEN_RE.findall(b.lower()))
        if not va or not vb:
            return 0.0
        dot = sum(va[k] * vb[k] for k in va.keys() & vb.keys())
        na = math.sqrt(sum(v * v for v in va.values()))
        nb = math.sqrt(sum(v * v for v in vb.values()))
        return dot / max(na * nb, 1e-9)
