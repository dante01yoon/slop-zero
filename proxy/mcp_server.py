from __future__ import annotations

from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from proxy.client import WorkerProxyClient

LangOption = Literal["auto", "en", "ko", "zh", "es"]

mcp = FastMCP(
    "slop-zero",
    instructions=(
        "AI-slop evaluator & humanizer for English, Korean, Chinese, and Spanish. "
        "With no cloud worker configured it runs locally: scoring and edit suggestions need nothing else, and "
        "rewriting calls the OpenAI-compatible endpoint in LLM_BASE_URL (Ollama on this machine by default). "
        "With a GCP or AWS worker, calls wake the GPU VM if it is stopped (~60s cold start); "
        "call stop_worker() when finished to stop billing, or let it shut down after the idle timeout. "
        "Scores are writing-quality signals, never proof of who wrote a text."
    ),
)

_client = WorkerProxyClient()


@mcp.tool()
async def evaluate_ai_slop(
    text: str,
    target_avg_pct: float = 25.0,
    target_max_pct: float = 35.0,
    auto_wake: bool = True,
    lang: LangOption = "auto",
) -> dict[str, Any]:
    """Evaluate en/ko/zh/es text across multiple independent AI detectors and return per-detector AI % and pass/fail."""
    return await _client.post_json(
        "/v1/evaluate",
        {
            "text": text,
            "lang": lang,
            "target_avg_pct": target_avg_pct,
            "target_max_pct": target_max_pct,
        },
        auto_wake=auto_wake,
    )


@mcp.tool()
async def humanize_text(
    text: str,
    mode: Literal["natural", "academic", "casual", "concise"] = "natural",
    intensity: Literal["light", "balanced", "aggressive"] = "balanced",
    rewriter: Literal["llm", "high_entropy_llm", "dipper", "lora"] = "high_entropy_llm",
    candidates: int = 1,
    restructure: bool = False,
    preserve_terms: list[str] | None = None,
    target_detectors: list[Literal["vanguard", "desklib_deberta", "roberta_detector"]] | None = None,
    max_iterations: int = 3,
    target_avg_pct: float = 25.0,
    target_max_pct: float = 35.0,
    min_similarity: float = 0.75,
    max_similarity: float = 1.0,
    max_lexical_overlap: float = 1.0,
    auto_wake: bool = True,
    lang: LangOption = "auto",
) -> dict[str, Any]:
    """Rewrite en/ko/zh/es text to remove AI slop and reduce surface overlap while keeping core facts.

    Pick rewriter='high_entropy_llm' (default), 'dipper' (English only), 'lora' (user-trained QLoRA/DPO), or 'llm'.
    Set candidates=2..4 for Best-of-N perplexity/detector selection, and restructure=True for
    2-stage Deconstruct -> Rebuild.
    target_detectors (English only) adds detectors the rewrite tries to satisfy. Their scores come back in
    `targets` and never change `passed`, because they flag human text more often than the default set.
    """
    return await _client.post_json(
        "/v1/humanize",
        {
            "text": text,
            "lang": lang,
            "mode": mode,
            "intensity": intensity,
            "rewriter": rewriter,
            "candidates": candidates,
            "restructure": restructure,
            "preserve_terms": preserve_terms or [],
            "target_detectors": target_detectors or [],
            "max_iterations": max_iterations,
            "target_avg_pct": target_avg_pct,
            "target_max_pct": target_max_pct,
            "min_similarity": min_similarity,
            "max_similarity": max_similarity,
            "max_lexical_overlap": max_lexical_overlap,
        },
        auto_wake=auto_wake,
    )


@mcp.tool()
async def suggest_deslop_edits(
    text: str, auto_wake: bool = True, lang: LangOption = "auto"
) -> dict[str, Any]:
    """Return concrete low-slop word/phrase replacements and structural rewrite suggestions."""
    return await _client.post_json("/v1/suggest-edits", {"text": text, "lang": lang}, auto_wake=auto_wake)


@mcp.tool()
async def rewrite_segment(
    segment: str,
    context: str = "",
    mode: Literal["natural", "academic", "casual", "concise"] = "natural",
    issues: list[str] | None = None,
    preserve_terms: list[str] | None = None,
    auto_wake: bool = True,
    lang: LangOption = "auto",
) -> dict[str, Any]:
    """Rewrite a single flagged paragraph/segment with surrounding context and specific detector feedback."""
    return await _client.post_json(
        "/v1/rewrite-segment",
        {
            "segment": segment,
            "lang": lang,
            "context": context,
            "mode": mode,
            "issues": issues or [],
            "preserve_terms": preserve_terms or [],
        },
        auto_wake=auto_wake,
    )


@mcp.tool()
async def worker_status() -> dict[str, Any]:
    """Check the worker status (local, GCP, AWS, or HTTP), loaded detectors, and remaining idle time before auto-shutdown."""
    return await _client.status()


@mcp.tool()
async def wake_worker() -> dict[str, Any]:
    """Start the cloud GPU VM in advance and wait until the worker /health endpoint is ready."""
    return await _client.wake()


@mcp.tool()
async def stop_worker() -> dict[str, Any]:
    """Stop the cloud GPU VM immediately to stop GPU billing. Does nothing in local mode."""
    return await _client.stop()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
