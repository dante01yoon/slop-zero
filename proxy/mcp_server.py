from __future__ import annotations

from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from proxy.client import WorkerProxyClient

mcp = FastMCP(
    "slop-zero",
    instructions=(
        "On-demand GCP Spot GPU AI-slop evaluator & English humanizer. "
        "Calling evaluate_ai_slop or humanize_text automatically wakes the remote Spot GPU VM "
        "if it is stopped (taking ~60s on cold start, 1-3s when warm). "
        "Call stop_worker() when finished to stop billing immediately, or let it auto-shutdown after idle timeout."
    ),
)

_client = WorkerProxyClient()


@mcp.tool()
async def evaluate_ai_slop(
    text: str,
    target_avg_pct: float = 25.0,
    target_max_pct: float = 35.0,
    auto_wake: bool = True,
) -> dict[str, Any]:
    """Evaluate English text across multiple independent AI detectors and return per-detector AI % and pass/fail."""
    return await _client.post_json(
        "/v1/evaluate",
        {
            "text": text,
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
    preserve_terms: list[str] | None = None,
    max_iterations: int = 3,
    target_avg_pct: float = 25.0,
    target_max_pct: float = 35.0,
    min_similarity: float = 0.82,
    auto_wake: bool = True,
) -> dict[str, Any]:
    """Rewrite English text to remove AI slop while preserving meaning, returning Before/After detector % reports."""
    return await _client.post_json(
        "/v1/humanize",
        {
            "text": text,
            "mode": mode,
            "intensity": intensity,
            "preserve_terms": preserve_terms or [],
            "max_iterations": max_iterations,
            "target_avg_pct": target_avg_pct,
            "target_max_pct": target_max_pct,
            "min_similarity": min_similarity,
        },
        auto_wake=auto_wake,
    )


@mcp.tool()
async def rewrite_segment(
    segment: str,
    context: str = "",
    mode: Literal["natural", "academic", "casual", "concise"] = "natural",
    issues: list[str] | None = None,
    preserve_terms: list[str] | None = None,
    auto_wake: bool = True,
) -> dict[str, Any]:
    """Rewrite a single flagged paragraph/segment with surrounding context and specific detector feedback."""
    return await _client.post_json(
        "/v1/rewrite-segment",
        {
            "segment": segment,
            "context": context,
            "mode": mode,
            "issues": issues or [],
            "preserve_terms": preserve_terms or [],
        },
        auto_wake=auto_wake,
    )


@mcp.tool()
async def worker_status() -> dict[str, Any]:
    """Check the GCP Spot GPU VM status, loaded detectors, and remaining idle time before auto-shutdown."""
    return await _client.status()


@mcp.tool()
async def wake_worker() -> dict[str, Any]:
    """Start the GCP Spot GPU VM in advance and wait until the worker /health endpoint is ready."""
    return await _client.wake()


@mcp.tool()
async def stop_worker() -> dict[str, Any]:
    """Stop the GCP Spot GPU VM immediately to stop GPU billing."""
    return await _client.stop()


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
