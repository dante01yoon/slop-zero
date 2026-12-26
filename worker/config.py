from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class WorkerSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    slop_zero_api_key: str = ""
    ollama_base_url: str = "http://ollama:11434/v1"
    ollama_model: str = "gemma3:12b"
    ollama_api_key: str = "ollama"
    llm_timeout_seconds: float = 120.0
    # Above 0, limits the context an Ollama server allocates; 0 leaves the server default
    llm_context_tokens: int = 0
    llm_keep_alive: str = "0"

    # Pluggable rewriter backends: llm | high_entropy_llm | dipper | lora
    default_rewriter: str = "high_entropy_llm"
    dipper_model: str = "kalpeshk2011/dipper-paraphraser-xxl"
    lora_model: str = ""

    # Comma-separated list of detector names to load
    enabled_detectors: str = "slop_heuristics,vanguard,aigc_detector_zh,fast_detectgpt"
    perplexity_model: str = "openai-community/gpt2-medium"
    similarity_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Used for ko/zh/es only, and loaded on the first request in one of those languages
    fast_detectgpt_multilingual_model: str = "Qwen/Qwen2.5-1.5B"
    similarity_multilingual_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Rejects rewrites that drop, change, or add claims. Empty disables it
    meaning_model: str = "MoritzLaurer/bge-m3-zeroshot-v2.0"

    # Default evaluation & humanization thresholds
    default_target_avg_pct: float = 25.0
    default_target_max_pct: float = 35.0
    default_min_similarity: float = 0.82
    max_concurrent_jobs: int = 2

    # Idle auto-shutdown watchdog (0 disables)
    idle_shutdown_minutes: int = 10
    idle_shutdown_trigger_file: str = "/var/run/slop-zero/shutdown.trigger"

    @property
    def enabled_detector_list(self) -> list[str]:
        return [d.strip() for d in self.enabled_detectors.split(",") if d.strip()]


settings = WorkerSettings()
