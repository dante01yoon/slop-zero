from __future__ import annotations

from worker.config import WorkerSettings
from worker.core.llm import LLMClient
from worker.rewriters.base import BaseRewriter
from worker.rewriters.dipper import DipperParaphraserRewriter
from worker.rewriters.openai_llm import OpenAILLMRewriter


def build_llm_client(cfg: WorkerSettings, model: str = "") -> LLMClient:
    return LLMClient(
        base_url=cfg.ollama_base_url,
        model=model or cfg.ollama_model,
        api_key=cfg.ollama_api_key,
        timeout_seconds=cfg.llm_timeout_seconds,
        context_tokens=cfg.llm_context_tokens or None,
        keep_alive=cfg.llm_keep_alive,
    )


def build_rewriters(cfg: WorkerSettings) -> dict[str, BaseRewriter]:
    """Build the registry of user-selectable rewriter backends.

    Backends:
    - `llm`: standard Ollama / vLLM chat model
    - `high_entropy_llm`: high-temperature sampling with a min_p floor (English only; others fall back to `llm`)
    - `dipper`: DIPPER discourse paraphraser (lexical + clause-order diversity)
    - `lora`: user-trained Humanizer QLoRA/DPO model served via Ollama / vLLM
    """
    client = build_llm_client(cfg)
    return {
        "llm": OpenAILLMRewriter(client),
        "high_entropy_llm": OpenAILLMRewriter(client, high_entropy=True),
        "dipper": DipperParaphraserRewriter(model_id=cfg.dipper_model),
        "lora": OpenAILLMRewriter(build_llm_client(cfg, model=cfg.lora_model)),
    }
