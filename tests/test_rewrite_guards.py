from __future__ import annotations

import pytest

from worker.core.language import foreign_characters
from worker.core.meaning import MeaningReport
from worker.core.pipeline import HumanizeRequest, HumanizerPipeline
from worker.core.similarity import SimilarityGuard
from worker.detectors.base import BaseDetector, DetectorResult
from worker.detectors.ensemble import DetectorEnsemble
from worker.detectors.slop_heuristics import SlopHeuristicsDetector

SOURCE = "Teams delve into caching to foster seamless speed."
FIRST = "Teams use caching to go faster."
SECOND = "Teams turn to caching because it makes things faster."


class FakeLLM:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def complete(self, system_prompt: str, user_prompt: str, **_: object) -> str:
        self.prompts.append(user_prompt)
        return self.replies.pop(0)


class Scripted(BaseDetector):
    """Returns a fixed logit per text and passes below 0."""

    def __init__(self, name: str, logits: dict[str, float]) -> None:
        self.name = name
        self.logits = logits

    def score(self, text: str, threshold_pct: float = 35.0, lang: str = "en") -> DetectorResult:
        logit = self.logits[text]
        pct = 100.0 if logit > 0 else 0.0
        feedback = [] if logit < 0 else [f"{self.name} flagged it"]
        return DetectorResult(name=self.name, ai_pct=pct, passed=logit < 0, feedback=feedback, logit=logit)


class ScriptedMeaning:
    def __init__(self, rejected: str) -> None:
        self.rejected = rejected

    def check(self, original: str, rewritten: str, lang: str) -> MeaningReport:
        if rewritten == self.rejected:
            return MeaningReport(kept=0.5, supported=1.0, dropped_or_changed=["Teams foster speed."])
        return MeaningReport(kept=1.0, supported=1.0)


def _pipeline(llm: FakeLLM, *detectors: BaseDetector, meaning: ScriptedMeaning | None = None) -> HumanizerPipeline:
    similarity = SimilarityGuard()
    similarity._fallback_mode = True
    ensemble = DetectorEnsemble(list(detectors) or [SlopHeuristicsDetector()])
    return HumanizerPipeline(llm=llm, ensemble=ensemble, similarity=similarity, meaning=meaning)  # type: ignore[arg-type]


async def test_saturated_scores_are_ranked_by_logit() -> None:
    detector = Scripted("vanguard", {SOURCE: 17.0, FIRST: 3.0, SECOND: 12.0})

    res = await _pipeline(FakeLLM(SECOND, FIRST), detector).humanize(
        HumanizeRequest(text=SOURCE, candidates=2, max_iterations=1, min_similarity=0.0)
    )

    assert res.text == FIRST
    assert "logit" not in res.model_dump()["after"]["detectors"]["vanguard"]


async def test_rewrite_that_loses_a_claim_is_rejected_and_named_in_the_next_prompt() -> None:
    llm = FakeLLM(FIRST, SECOND)

    res = await _pipeline(llm, meaning=ScriptedMeaning(rejected=FIRST)).humanize(
        HumanizeRequest(text=SOURCE, min_similarity=0.0)
    )

    assert res.text == SECOND
    assert "keep it: Teams foster speed." in llm.prompts[1]
    assert res.meaning is not None and res.meaning.kept == 1.0


async def test_text_that_already_passes_is_returned_without_calling_the_model() -> None:
    res = await _pipeline(FakeLLM()).humanize(HumanizeRequest(text=FIRST))
    assert (res.text, res.passed, res.iterations_used) == (FIRST, True, 0)


async def test_korean_rewrite_keeps_its_script_and_number_spacing() -> None:
    source = "급변하는 디지털 시대에 1946년 문을 연 학교의 공격적인 투자가 중요한 역할을 합니다."
    mixed = "1946 년 문을 연 학교의襲擊적인 투자가 학교를 키웁니다."
    clean = "1946 년 문을 연 학교는 공격적인 투자로 커졌습니다."
    llm = FakeLLM(mixed, clean)

    res = await _pipeline(llm).humanize(HumanizeRequest(text=source, min_similarity=0.0, target_max_pct=99, target_avg_pct=20))

    assert res.text == clean.replace("1946 년", "1946년")
    assert "襲 擊" in llm.prompts[1]


@pytest.mark.parametrize(
    ("lang", "source", "rewritten", "found"),
    [
        ("ko", "견우성(牽牛星)", "견우성(牽牛星)이다", []),
        ("ko", "표준", "標準", ["標", "準"]),
        ("zh", "标准", "標準", []),
        ("en", "standard", "standard 标", ["标"]),
    ],
)
def test_foreign_characters(lang: str, source: str, rewritten: str, found: list[str]) -> None:
    assert foreign_characters(source, rewritten, lang) == found  # type: ignore[arg-type]
