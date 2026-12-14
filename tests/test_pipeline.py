from __future__ import annotations

from pathlib import Path

from worker.core.pipeline import HumanizeRequest, HumanizerPipeline, RewriteSegmentRequest
from worker.core.similarity import SimilarityGuard
from worker.detectors.ensemble import DetectorEnsemble
from worker.detectors.slop_heuristics import SlopHeuristicsDetector
from worker.watchdog import IdleWatchdog


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        self.prompts.append(user_prompt)
        return self.responses.pop(0)


async def test_pipeline_iterates_with_feedback_and_passes() -> None:
    slop_input = (
        "In today's fast-paced digital world, cloud tools play a pivotal role in transforming "
        "how engineering teams ship software. It's worth noting that modern automation not only "
        "boosts productivity, but also fosters seamless collaboration across multifaceted teams. "
        "In conclusion, leveraging cutting-edge workflows unlocks the full potential of developers."
    )
    clean_rewrite = (
        "Cloud tools change how engineering teams ship software. Modern automation boosts "
        "productivity and helps teams collaborate without friction. Good workflows matter. "
        "When teams cut manual steps, developers spend more time shipping features that count."
    )
    llm = FakeLLM([clean_rewrite])
    ensemble = DetectorEnsemble([SlopHeuristicsDetector()])
    sim = SimilarityGuard()
    sim._fallback_mode = True  # avoid loading HF model in unit tests

    pipeline = HumanizerPipeline(llm=llm, ensemble=ensemble, similarity=sim)
    resp = await pipeline.humanize(
        HumanizeRequest(
            text=slop_input,
            mode="natural",
            intensity="balanced",
            preserve_terms=["software"],
            max_iterations=3,
            min_similarity=0.35,
        )
    )

    assert resp.before.passed is False
    assert resp.after.passed is True
    assert resp.passed is True
    assert resp.iterations_used == 1
    assert resp.after.avg_ai_pct < resp.before.avg_ai_pct
    assert "Detector feedback to address" in llm.prompts[0]


async def test_rewrite_segment_preserves_locked_url() -> None:
    llm = FakeLLM(["Read the setup guide at __LOCK_0__ before running deploys."])
    ensemble = DetectorEnsemble([SlopHeuristicsDetector()])
    sim = SimilarityGuard()
    sim._fallback_mode = True

    pipeline = HumanizerPipeline(llm=llm, ensemble=ensemble, similarity=sim)
    resp = await pipeline.rewrite_segment(
        RewriteSegmentRequest(
            segment="It's worth noting that you should delve into https://example.com/setup before deploys.",
            mode="concise",
        )
    )
    assert "https://example.com/setup" in resp.text
    assert resp.after.avg_ai_pct < resp.before.avg_ai_pct


def test_watchdog_writes_trigger_file(tmp_path: Path) -> None:
    trigger = tmp_path / "shutdown.trigger"
    wd = IdleWatchdog(idle_minutes=5, trigger_file=str(trigger))
    assert wd.seconds_until_shutdown is not None
    wd.trigger_shutdown("test_reason")
    assert trigger.exists()
    assert trigger.read_text(encoding="utf-8").strip() == "test_reason"
