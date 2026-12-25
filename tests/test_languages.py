import pytest
from pydantic import ValidationError

from worker.core.deslop import build_deslop_plan
from worker.core.highlights import build_ui_highlights, find_slop_spans
from worker.core.language import count_words, detect_language, split_sentences
from worker.core.locking import lock_segments
from worker.core.pipeline import HumanizeRequest, HumanizerPipeline
from worker.core.similarity import SimilarityGuard
from worker.detectors.base import BaseDetector
from worker.detectors.ensemble import DetectorEnsemble
from worker.detectors.slop_heuristics import SlopHeuristicsDetector

SLOP = {
    "ko": (
        "급변하는 디지털 시대에 클라우드는 핵심적인 역할을 합니다. 또한 다양한 측면에서 협업을 지원합니다. "
        "팀이 원활하게 소통하는 것이 매우 중요합니다. 결론적으로 자동화는 잠재력을 극대화합니다."
    ),
    "zh": (
        "在当今数字化时代，云计算扮演着至关重要的角色。值得注意的是，自动化能够赋能团队协作。"
        "此外，它还能释放团队的潜力。综上所述，我们应当全方位推进数字化转型。"
    ),
    "es": (
        "En el mundo actual, la nube juega un papel crucial en los equipos. Cabe destacar que la "
        "automatización permite fomentar la colaboración. En conclusión, es una solución innovadora "
        "para aprovechar todo el potencial de los equipos."
    ),
}
HUMAN = {
    "ko": (
        "금요일에 배포 스크립트가 두 번 멈췄다. 스테이징 DB 디스크가 꽉 찼기 때문이다. 오래된 로그를 지우고 "
        "볼륨을 80GB로 늘렸다. 별건 아니다. 다음 주에는 야간 백업을 오브젝트 스토리지로 옮기려고 한다."
    ),
    "zh": (
        "周五部署脚本挂了两次，因为测试库的磁盘满了。我删了旧日志，把磁盘扩到80GB。没什么特别的。"
        "下周打算把每晚的备份挪到对象存储，这样本地磁盘就不会再被塞满了。"
    ),
    "es": (
        "El script de despliegue falló dos veces el viernes porque la base de pruebas se quedó sin disco. "
        "Borré los registros viejos y subí el volumen a 80 GB. Nada del otro mundo. La semana que viene "
        "paso las copias nocturnas a otro almacenamiento."
    ),
}


class FakeLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    async def complete(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.responses.pop(0)


def _pipeline(llm: FakeLLM) -> HumanizerPipeline:
    similarity = SimilarityGuard()
    similarity._fallback_mode = True
    return HumanizerPipeline(llm, DetectorEnsemble([SlopHeuristicsDetector()]), similarity)


@pytest.mark.parametrize("lang", SLOP)
def test_detects_language_and_separates_slop_from_human(lang: str) -> None:
    assert detect_language(SLOP[lang]) == detect_language(HUMAN[lang]) == lang
    detector = SlopHeuristicsDetector()
    slop = detector.score(SLOP[lang], lang=lang)
    human = detector.score(HUMAN[lang], lang=lang)
    assert not slop.passed
    assert human.passed
    assert human.details["matched_phrases"] == human.details["matched_words"] == []


@pytest.mark.parametrize("lang", SLOP)
def test_spans_plan_and_diff_use_the_text_language(lang: str) -> None:
    text = SLOP[lang]
    spans = find_slop_spans(text, lang)
    assert len(spans) >= 4
    assert all(text[sp.start : sp.end] == sp.text and sp.suggestion for sp in spans)
    assert len(build_deslop_plan(text, lang).suggestions) >= 4
    highlights = build_ui_highlights(text, HUMAN[lang], lang)
    assert "".join(seg.text for seg in highlights.as_is_diff) == text
    assert highlights.slop_spans_after == 0


def test_detection_ignores_code_and_falls_back_to_english() -> None:
    assert detect_language("```python\nfor item in the_list_of_items: print(item)\n```\n실행해 보세요") == "ko"
    assert detect_language("The deploy broke, so we rolled it back.") == "en"
    assert detect_language("東京でデプロイが止まった") == "en"
    assert detect_language("12345 !!") == "en"


def test_chinese_is_split_and_counted_without_spaces() -> None:
    assert split_sentences("磁盘满了。我删了日志！好了吗？", "zh") == ["磁盘满了。", "我删了日志！", "好了吗？"]
    assert count_words("一二三四五六七八", "zh") == 5


@pytest.mark.parametrize("lang", SLOP)
def test_overlap_catches_copied_text(lang: str) -> None:
    assert SimilarityGuard.lexical_overlap(SLOP[lang], SLOP[lang], lang=lang)[0] == 1.0
    assert SimilarityGuard.lexical_overlap(SLOP[lang], HUMAN[lang], lang=lang)[0] == 0.0


@pytest.mark.parametrize("text", ["https://a.com/docs를 보세요", "请看https://a.com/docs。然后部署"])
def test_url_lock_stops_at_cjk_text(text: str) -> None:
    assert list(lock_segments(text).tokens.values()) == ["https://a.com/docs"]


async def test_translated_rewrite_is_rejected() -> None:
    llm = FakeLLM(["Our deploy script broke twice on Friday because the disk was full.", HUMAN["ko"]])
    resp = await _pipeline(llm).humanize(
        HumanizeRequest(text=SLOP["ko"], min_similarity=0.0, max_iterations=2)
    )
    assert resp.lang == "ko"
    assert resp.text == HUMAN["ko"]
    assert "Write in Korean only" in llm.calls[0][0]
    assert "not in Korean" in llm.calls[1][1]


def test_dipper_rejects_non_english() -> None:
    with pytest.raises(ValidationError, match="only supports English"):
        HumanizeRequest(text=SLOP["ko"], rewriter="dipper")
    assert HumanizeRequest(text="Plain English text.", rewriter="dipper").rewriter == "dipper"


def test_uncovered_language_does_not_pass_by_default() -> None:
    class EnglishOnly(BaseDetector):
        name = "english_only"

        def score(self, text, threshold_pct=35.0, lang="en"):
            raise AssertionError("must not score Korean")

    report = DetectorEnsemble([EnglishOnly()]).evaluate(SLOP["ko"])
    assert list(report.detectors) == ["slop_heuristics"]
    assert not report.passed


@pytest.mark.parametrize(
    ("lang", "original", "rewrite", "unrelated"),
    [
        (
            "zh",
            "人工智能在软件开发中扮演着至关重要的角色。现代开发工具不仅能够提升生产效率，而且能够促进团队之间的高效协作。",
            "人工智能已深度介入软件开发。现代开发工具能提升产出速度，也让团队协作更顺畅。",
            "今天下午我们在河边散步，看到很多人在放风筝，孩子们跑来跑去，非常热闹。",
        ),
        (
            "ko",
            "최신 개발 도구는 생산성을 높여줄 뿐만 아니라, 팀원 간의 원활한 협업을 가능하게 합니다.",
            "최신 도구는 생산성을 높이고 팀원 간 협업도 원활하게 한다.",
            "어제는 강가를 걸으며 연을 날리는 아이들을 한참 구경했다.",
        ),
    ],
)
def test_character_similarity_separates_rewrites_from_other_texts(
    lang: str, original: str, rewrite: str, unrelated: str
) -> None:
    guard = SimilarityGuard()
    guard._fallback_mode = True
    assert guard.similarity(original, rewrite, lang) >= 0.75
    assert guard.similarity(original, unrelated, lang) < 0.4
