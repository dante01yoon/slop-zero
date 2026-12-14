from __future__ import annotations

from worker.config import WorkerSettings
from worker.rewriters.base import BaseRewriter
from worker.rewriters.dipper import DipperParaphraserRewriter
from worker.rewriters.openai_llm import OpenAILLMRewriter


def build_rewriters(cfg: WorkerSettings) -> dict[str, BaseRewriter]:
    """Build the registry of user-selectable rewriter backends.

    Backends:
    - `llm`: standard Ollama / vLLM chat model
    - `high_entropy_llm`: high-temperature + frequency/presence penalty sampling
    - `dipper`: DIPPER discourse paraphraser (lexical + clause-order diversity)
    - `lora`: user-trained Humanizer QLoRA/DPO model served via Ollama / vLLM
    """
    rewriters: dict[str, BaseRewriter] = {
        "llm": OpenAILLMRewriter(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
            api_key=cfg.ollama_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
            high_entropy=False,
        ),
        "high_entropy_llm": OpenAILLMRewriter(
            base_url=cfg.ollama_base_url,
            model=cfg.ollama_model,
            api_key=cfg.ollama_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
            high_entropy=True,
        ),
        "dipper": DipperParaphraserRewriter(model_id=cfg.dipper_model),
        "lora": OpenAILLMRewriter(
            base_url=cfg.ollama_base_url,
            model=cfg.lora_model or cfg.ollama_model,
            api_key=cfg.ollama_api_key,
            timeout_seconds=cfg.llm_timeout_seconds,
            high_entropy=False,
        ),
    }
    return rewriters
