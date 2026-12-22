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
    assert "Detector & de-slop instructions" in llm.prompts[0]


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


async def test_pipeline_pushes_lower_similarity_and_overlap() -> None:
    original = (
        "Cloud tools change how engineering teams ship software every week. "
        "Modern automation boosts productivity and helps teams collaborate without friction. "
        "When teams cut manual steps, developers spend more time shipping features that matter."
    )
    # 1st LLM call = outline extraction (because intensity="aggressive")
    outline = "- Cloud tools speed up weekly releases\n- Automation reduces manual friction\n- Engineers focus on product"
    # Attempt 1 copies too many 3-grams; Attempt 2 rewrites boldly with fresh wording
    too_close = (
        "Cloud tools change how engineering teams ship software every single week. "
        "Modern automation boosts productivity and helps teams collaborate without friction."
    )
    fresh_rewrite = (
        "Small dev shops ship faster once they stop running manual release checklists. "
        "Automated pipelines free up hours each sprint, letting engineers focus on real product work "
        "instead of fighting flaky build scripts."
    )
    llm = FakeLLM([outline, too_close, fresh_rewrite])
    ensemble = DetectorEnsemble([SlopHeuristicsDetector()])
    sim = SimilarityGuard()
    sim._fallback_mode = True

    pipeline = HumanizerPipeline(llm=llm, ensemble=ensemble, similarity=sim)
    resp = await pipeline.humanize(
        HumanizeRequest(
            text=original,
            mode="natural",
            intensity="aggressive",
            max_iterations=3,
            min_similarity=0.05,
            max_similarity=0.70,
            max_lexical_overlap=0.15,
        )
    )

    assert resp.iterations_used == 2
    assert resp.within_similarity_band is True
    assert resp.lexical_overlap <= 0.15
    assert "Factual bullet outline to expand into fresh prose" in llm.prompts[1]
    assert "Surface 3-gram overlap is too high" in llm.prompts[2]
    assert "Avoid reusing:" in llm.prompts[2]


def test_deslop_plan_suggests_low_slop_replacements_and_structure() -> None:
    from worker.core.deslop import build_deslop_plan

    text = (
        "First, in today's fast-paced digital world, teams delve into complex systems.\n\n"
        "Second, this plays a pivotal role in bolstering seamless delivery—without slowing down—across teams."
    )
    plan = build_deslop_plan(text)
    matched = {s.matched for s in plan.suggestions}
    assert "in today's ... world" in matched
    assert "plays a crucial/pivotal role in" in matched
    assert "delve" in matched
    assert "seamless" in matched
    assert any("First / Second / Finally" in issue for issue in plan.structural_issues)
    assert any("em-dashes" in issue for issue in plan.structural_issues)


async def test_pipeline_best_of_n_and_custom_rewriter_backend() -> None:
    from worker.rewriters.base import BaseRewriter

    class CustomRewriter(BaseRewriter):
        name = "dipper"

        def __init__(self) -> None:
            self.calls = 0

        async def rewrite(self, *, text: str, system_prompt: str, user_prompt: str, **kwargs) -> str:
            self.calls += 1
            if self.calls == 1:
                return "In today's modern world, teams delve into caching."
            return "Small teams inspect caching directly to fix slow queries fast."

    custom = CustomRewriter()
    ensemble = DetectorEnsemble([SlopHeuristicsDetector()])
    sim = SimilarityGuard()
    sim._fallback_mode = True
    pipeline = HumanizerPipeline(
        llm=FakeLLM([]),  # type: ignore[arg-type]
        ensemble=ensemble,
        similarity=sim,
        rewriters={"dipper": custom},
    )
    resp = await pipeline.humanize(
        HumanizeRequest(
            text="In today's fast-paced digital world, teams delve into caching to bolster performance.",
            rewriter="dipper",
            candidates=2,
            max_iterations=1,
            min_similarity=0.1,
            max_lexical_overlap=0.5,
        )
    )
    assert custom.calls == 2
    assert "inspect caching directly" in resp.text
    assert resp.after.avg_ai_pct < resp.before.avg_ai_pct


def _pipeline(llm: FakeLLM) -> HumanizerPipeline:
    sim = SimilarityGuard()
    sim._fallback_mode = True
    return HumanizerPipeline(
        llm=llm, ensemble=DetectorEnsemble([SlopHeuristicsDetector()]), similarity=sim
    )


async def test_dropped_url_is_reported_and_fails() -> None:
    url = "https://a.com/guide"
    dropped = "Read the guide before deploys. Check logs carefully."
    resp = await _pipeline(FakeLLM([dropped, dropped])).humanize(
        HumanizeRequest(
            text=f"In today's modern world, read {url} before you delve into deploys and check logs.",
            min_similarity=0.1,
            max_lexical_overlap=1.0,
            max_iterations=2,
        )
    )
    assert resp.passed is False
    assert url in resp.text


async def test_best_of_n_prefers_candidate_that_keeps_url() -> None:
    url = "https://a.com/guide"
    resp = await _pipeline(
        FakeLLM(["Read the guide. Check logs.", "Read __LOCK_0__ first. Read the logs next."])
    ).humanize(
        HumanizeRequest(
            text=f"In today's modern world, read {url} and delve into pivotal, seamless logs.",
            min_similarity=0.1,
            max_lexical_overlap=1.0,
            candidates=2,
            max_iterations=1,
        )
    )
    assert resp.text == f"Read {url} first. Read the logs next."


async def test_reordered_urls_keep_their_identity_across_iterations() -> None:
    llm = FakeLLM(
        [
            "Report at __LOCK_1__ first, delve into seamless pivotal tapestry, then install from __LOCK_0__ now.",
            "Report at __LOCK_1__ first, then install from __LOCK_0__ now.",
        ]
    )
    resp = await _pipeline(llm).humanize(
        HumanizeRequest(
            text=(
                "Install from https://a.com/install and delve into reports at https://b.com/bugs "
                "to foster seamless pivotal work."
            ),
            min_similarity=0.05,
            max_lexical_overlap=1.0,
            max_iterations=2,
        )
    )
    assert "Report at __LOCK_1__ first" in llm.prompts[1]
    assert resp.text == "Report at https://b.com/bugs first, then install from https://a.com/install now."


async def test_rewrite_worse_than_original_is_discarded() -> None:
    clean = (
        "Our deploy script broke twice on Friday because the staging database ran out of disk space. "
        "I trimmed old logs and bumped the volume to 80 GB. Nothing fancy. Monday stayed quiet."
    )
    worse = clean.replace("Nothing fancy.", "It was a pivotal, seamless, holistic fix.")
    resp = await _pipeline(FakeLLM([worse])).humanize(
        HumanizeRequest(text=clean, max_iterations=1, max_lexical_overlap=0.99, max_similarity=0.98)
    )
    assert resp.text == clean
    assert resp.after.avg_ai_pct == resp.before.avg_ai_pct


async def test_rewrite_segment_reports_missing_url_and_terms() -> None:
    resp = await _pipeline(FakeLLM(["Read the guide."])).rewrite_segment(
        RewriteSegmentRequest(
            segment="Delve into https://a.com/guide with FastAPI.", preserve_terms=["FastAPI"]
        )
    )
    assert resp.missing_terms == ["FastAPI", "https://a.com/guide"]
