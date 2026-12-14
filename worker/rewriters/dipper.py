from __future__ import annotations

import asyncio
import logging
from typing import Any

from worker.detectors.hf_classifiers import _pick_device
from worker.rewriters.base import BaseRewriter

logger = logging.getLogger(__name__)


class DipperParaphraserRewriter(BaseRewriter):
    """DIPPER (Discourse Paraphraser) backend for strong lexical & order perturbation.

    Uses `kalpeshk2011/dipper-paraphraser-xxl` (or any T5 seq2seq paraphraser) with
    explicit lexical diversity (0..100) and clause-order diversity (0..100) controls.
    """

    name = "dipper"

    def __init__(
        self,
        model_id: str = "kalpeshk2011/dipper-paraphraser-xxl",
        lex_diversity: int = 60,
        order_diversity: int = 60,
    ) -> None:
        self.model_id = model_id
        self.lex_diversity = lex_diversity
        self.order_diversity = order_diversity
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import T5ForConditionalGeneration, T5Tokenizer

        self._device = _pick_device()
        logger.info("Loading DIPPER paraphraser %s on %s", self.model_id, self._device)
        self._tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl")
        dtype = torch.bfloat16 if self._device == "cuda" else torch.float32
        self._model = T5ForConditionalGeneration.from_pretrained(self.model_id, torch_dtype=dtype)
        self._model.to(self._device)
        self._model.eval()

    def _generate_sync(self, text: str, lex: int, order: int) -> str:
        import torch

        self.load()
        lex_code = int(100 - max(0, min(100, lex)))
        order_code = int(100 - max(0, min(100, order)))
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        outputs: list[str] = []
        prefix = ""

        for para in paragraphs:
            prompt = f"lexical = {lex_code}, order = {order_code} {prefix} <sent> {para} </sent>"
            inputs = self._tokenizer([prompt], return_tensors="pt", truncation=True, max_length=1024).to(self._device)
            with torch.no_grad():
                out_ids = self._model.generate(
                    **inputs,
                    do_sample=True,
                    top_p=0.85,
                    top_k=None,
                    max_new_tokens=512,
                )
            decoded = self._tokenizer.batch_decode(out_ids, skip_special_tokens=True)[0].strip()
            outputs.append(decoded)
            prefix = decoded[-300:]

        return "\n\n".join(outputs)

    async def rewrite(
        self,
        *,
        text: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.85,
        top_p: float = 0.92,
        extra: dict[str, Any] | None = None,
    ) -> str:
        _ = (system_prompt, user_prompt, temperature, top_p)
        lex = int((extra or {}).get("lex_diversity", self.lex_diversity))
        order = int((extra or {}).get("order_diversity", self.order_diversity))
        return await asyncio.to_thread(self._generate_sync, text, lex, order)
