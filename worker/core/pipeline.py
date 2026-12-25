from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from worker.core.deslop import build_deslop_plan
from worker.core.highlights import UIHighlights, build_ui_highlights
from worker.core.language import LOCALES, Lang, LangOption, detect_language
from worker.core.llm import LLMClient
from worker.core.locking import lock_segments
from worker.core.similarity import SimilarityGuard
from worker.detectors.ensemble import DetectorEnsemble, EnsembleReport
from worker.rewriters.base import BaseRewriter

ModeType = Literal["natural", "academic", "casual", "concise"]
IntensityType = Literal["light", "balanced", "aggressive"]
RewriterType = Literal["llm", "high_entropy_llm", "dipper", "lora"]

MODE_GUIDES: dict[ModeType, str] = {
    "natural": (
        "Write like a thoughtful human editor: clear, grounded, active voice, concrete verbs, "
        "natural transitions, and varied sentence lengths."
    ),
    "academic": (
        "Write like a domain researcher: precise, measured, and direct. Preserve citations, data, "
        "and technical terminology without bloated filler or dramatic clichés."
    ),
    "casual": (
        "Write like a smart practitioner explaining things to a colleague: conversational, direct, "
        "uses contractions naturally, short punchy sentences mixed with longer explanations."
    ),
    "concise": (
        "Cut every unnecessary hedge, meta-commentary, and throat-clearing sentence. Keep all facts "
        "and logic intact in tight, crisp prose."
    ),
}

INTENSITY_PARAMS: dict[IntensityType, tuple[float, str]] = {
    "light": (0.65, "Keep paragraph structure close to the original while removing robotic phrasing."),
    "balanced": (0.85, "Restructure sentences freely and vary rhythm while preserving every fact."),
    "aggressive": (
        1.0,
        (
            "Rebuild sentence architecture from scratch, vary clause order and sentence lengths boldly, "
            "while preserving 100% of the factual meaning."
        ),
    ),
}

SYSTEM_PROMPT = """You are an expert English editor who eliminates AI-generated slop and robotic cadence.

Rules:
1. Preserve every fact, number, citation, and placeholder token like __LOCK_0__ verbatim.
2. NEVER use AI cliché words or phrases: delve, tapestry, testament, underscore, pivotal, realm,
   multifaceted, seamless, meticulous, paramount, bolster, foster, navigate the complexities,
   in today's fast-paced world, it's worth noting, not only ... but also, in conclusion,
   unlock the potential, serves as a reminder.
3. Avoid excessive em-dashes (—) and repetitive 3-item lists.
4. Vary sentence length deliberately (burstiness): follow a longer analytical sentence with a crisp,
   short one.
5. Output ONLY the rewritten English text. No preamble, no quotes, no explanation."""


OUTLINE_SYSTEM_PROMPT = """You extract only the raw factual points, numbers, examples, and placeholder tokens (__LOCK_0__) from an English passage.
Strip away all rhetoric, transitions, clichés, and original sentence structures.
Output 4-10 terse, plain bullet points. No intro, no outro."""

REBUILD_FROM_OUTLINE_GUIDE = (
    "Write fresh, grounded English prose strictly from these factual bullets. "
    "Do NOT imitate the original paragraph cadence or list openers (no First/Second/Finally). "
    "Invert clause order, use plain active verbs, and mix short punchy sentences (5-10 words) with longer ones."
)


def _localize(prompt: str, lang: Lang) -> str:
    return prompt if lang == "en" else prompt.replace("English", LOCALES[lang].name)


def _system_prompt(lang: Lang) -> str:
    if lang == "en":
        return SYSTEM_PROMPT
    locale = LOCALES[lang]
    cliches = ", ".join(rule.label for rule in locale.rules)
    return f"""You are an expert {locale.name} editor who eliminates AI-generated slop and robotic cadence.

Rules:
1. Write in {locale.name} only. Never translate, even though these instructions are in English.
2. Preserve every fact, number, citation, and placeholder token like __LOCK_0__ verbatim.
3. NEVER use these AI clichés: {cliches}.
4. {locale.style}
5. Vary sentence length deliberately: follow a longer sentence with a crisp, short one.
6. Output ONLY the rewritten {locale.name} text. No preamble, no quotes, no explanation."""


class HumanizeRequest(BaseModel):
    text: str = Field(min_length=1)
    lang: LangOption = Field(default="auto", description="Text language: auto | en | ko | zh | es")
    mode: ModeType = "natural"
    intensity: IntensityType = "balanced"
    rewriter: RewriterType = Field(
        default="high_entropy_llm",
        description="Rewriter backend: llm | high_entropy_llm | dipper | lora",
    )
    candidates: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Best-of-N candidates per iteration (higher = better perplexity/detector pass rate)",
    )
    restructure: bool = Field(
        default=False,
        description="Use 2-stage Deconstruct (extract factual bullets) -> Rebuild to break sentence skeletons and lower similarity",
    )
    preserve_terms: list[str] = Field(default_factory=list)
    max_iterations: int = Field(default=3, ge=1, le=5)
    target_avg_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    target_max_pct: float = Field(default=35.0, ge=0.0, le=100.0)
    min_similarity: float = Field(default=0.75, ge=0.0, le=1.0)
    max_similarity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Upper bound on semantic similarity (e.g. 0.80 pushes stronger structural divergence)",
    )
    max_lexical_overlap: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
        description="Upper bound on 3-gram surface wording overlap with the original text",
    )

    @model_validator(mode="after")
    def _dipper_is_english_only(self) -> HumanizeRequest:
        if self.rewriter == "dipper" and self.resolved_lang != "en":
            raise ValueError("rewriter 'dipper' only supports English; use 'llm' or 'high_entropy_llm'")
        return self

    @property
    def resolved_lang(self) -> Lang:
        return detect_language(self.text) if self.lang == "auto" else self.lang


class HumanizeResponse(BaseModel):
    text: str
    lang: Lang
    passed: bool
    iterations_used: int
    semantic_similarity: float
    similarity_method: Literal["embedding", "lexical"] = Field(
        description="lexical = character n-gram overlap, used when no embedding model is installed"
    )
    lexical_overlap: float
    within_similarity_band: bool
    missing_terms: list[str]
    before: EnsembleReport
    after: EnsembleReport
    highlights: UIHighlights


class RewriteSegmentRequest(BaseModel):
    segment: str = Field(min_length=1)
    lang: LangOption = "auto"
    context: str = ""
    mode: ModeType = "natural"
    issues: list[str] = Field(default_factory=list)
    preserve_terms: list[str] = Field(default_factory=list)


class RewriteSegmentResponse(BaseModel):
    text: str
    semantic_similarity: float
    similarity_method: Literal["embedding", "lexical"]
    missing_terms: list[str]
    before: EnsembleReport
    after: EnsembleReport
    highlights: UIHighlights


class HumanizerPipeline:
    def __init__(
        self,
        llm: LLMClient,
        ensemble: DetectorEnsemble,
        similarity: SimilarityGuard,
        rewriters: dict[str, BaseRewriter] | None = None,
    ) -> None:
        self.llm = llm
        self.ensemble = ensemble
        self.similarity = similarity
        self.rewriters = rewriters or {}

    async def _generate_candidate(
        self,
        *,
        backend_name: str,
        raw_text: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
    ) -> str:
        backend = self.rewriters.get(backend_name)
        if backend is not None:
            return await backend.rewrite(
                text=raw_text,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            )
        return await self.llm.complete(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
        )

    async def humanize(self, req: HumanizeRequest) -> HumanizeResponse:
        lang = req.resolved_lang
        before_report = self.ensemble.evaluate(
            req.text,
            target_avg_pct=req.target_avg_pct,
            target_max_pct=req.target_max_pct,
            lang=lang,
        )

        # Already clean AND caller did not request divergence below original wording
        if before_report.passed and req.max_similarity >= 0.99 and req.max_lexical_overlap >= 0.99:
            return HumanizeResponse(
                text=req.text,
                lang=lang,
                passed=True,
                iterations_used=0,
                semantic_similarity=1.0,
                similarity_method=self.similarity.method,
                lexical_overlap=1.0,
                within_similarity_band=True,
                missing_terms=[],
                before=before_report,
                after=before_report,
                highlights=build_ui_highlights(req.text, req.text, lang),
            )

        locked = lock_segments(req.text, req.preserve_terms)
        deslop_plan = build_deslop_plan(req.text, lang)
        base_temp, intensity_guide = INTENSITY_PARAMS[req.intensity]
        mode_guide = MODE_GUIDES[req.mode]

        best_text = req.text
        best_report = before_report
        best_sim = 1.0
        best_overlap = 1.0
        best_in_band = False
        best_missing: list[str] = []

        # Optional 2-stage structural deconstruct -> rebuild (enabled explicitly or on aggressive mode)
        use_two_stage = req.restructure or req.intensity == "aggressive"
        outline_bullets: str | None = None
        if use_two_stage:
            outline_bullets = await self.llm.complete(
                system_prompt=_localize(OUTLINE_SYSTEM_PROMPT, lang),
                user_prompt=f"Extract factual bullet points:\n\n{locked.text}",
                temperature=0.3,
                top_p=0.9,
            )

        current_text = locked.text
        current_feedback = list(dict.fromkeys([*before_report.feedback, *deslop_plan.prompt_instructions]))
        if req.max_similarity < 0.99 or req.max_lexical_overlap < 0.99:
            current_feedback.append(
                f"Rephrase boldly with fresh wording and restructured sentences "
                f"(target semantic similarity {req.min_similarity:.2f}-{req.max_similarity:.2f}, "
                f"3-gram lexical overlap <= {req.max_lexical_overlap:.2f})."
            )
        iterations_used = 0

        for step in range(1, req.max_iterations + 1):
            iterations_used = step
            temp = min(1.15, base_temp + 0.08 * (step - 1))
            if step == 1 and outline_bullets:
                user_prompt = self._build_prompt(
                    text=outline_bullets,
                    mode_guide=f"{mode_guide}\n{_localize(REBUILD_FROM_OUTLINE_GUIDE, lang)}",
                    intensity_guide=intensity_guide,
                    preserve_terms=req.preserve_terms,
                    feedback=current_feedback,
                    attempt=step,
                    source_label="Factual bullet outline to expand into fresh prose",
                )
            else:
                user_prompt = self._build_prompt(
                    text=current_text,
                    mode_guide=mode_guide,
                    intensity_guide=intensity_guide,
                    preserve_terms=req.preserve_terms,
                    feedback=current_feedback,
                    attempt=step,
                )
            # Best-of-N candidate sampling per iteration
            step_best: tuple[str, str, float, float, list[str], list[str], EnsembleReport] | None = None
            for cand_idx in range(req.candidates):
                cand_temp = min(1.30, temp + 0.06 * cand_idx)
                raw_candidate = await self._generate_candidate(
                    backend_name=req.rewriter,
                    raw_text=current_text,
                    system_prompt=_system_prompt(lang),
                    user_prompt=user_prompt,
                    temperature=cand_temp,
                )
                restored_c = locked.restore(raw_candidate)
                sim_c = self.similarity.similarity(req.text, restored_c, lang)
                overlap_c, repeated_c = self.similarity.lexical_overlap(req.text, restored_c, lang=lang)
                missing_c = locked.verify_preserved(restored_c, req.preserve_terms)
                report_c = self.ensemble.evaluate(
                    restored_c,
                    target_avg_pct=req.target_avg_pct,
                    target_max_pct=req.target_max_pct,
                    lang=lang,
                )
                if step_best is None or (bool(missing_c), report_c.avg_ai_pct) < (
                    bool(step_best[5]),
                    step_best[6].avg_ai_pct,
                ):
                    step_best = (raw_candidate, restored_c, sim_c, overlap_c, repeated_c, missing_c, report_c)

            assert step_best is not None
            raw, restored, sim, overlap, repeated_phrases, missing, cand_report = step_best

            # A translated rewrite still scores high on the multilingual similarity model
            translated = lang != "en" and detect_language(restored) != lang
            meaning_ok = sim >= req.min_similarity and not missing and not translated
            divergence_ok = sim <= req.max_similarity and overlap <= req.max_lexical_overlap
            in_band = meaning_ok and divergence_ok

            # Prefer candidates inside the similarity/overlap band, then lower AI %
            is_better = (
                (in_band and not best_in_band)
                or (in_band == best_in_band and cand_report.avg_ai_pct < best_report.avg_ai_pct)
                or (best_text == req.text and meaning_ok)
            )
            improves_original = cand_report.passed or cand_report.avg_ai_pct < before_report.avg_ai_pct
            if meaning_ok and improves_original and is_better:
                best_text = restored
                best_report = cand_report
                best_sim = sim
                best_overlap = overlap
                best_in_band = in_band
                best_missing = missing

            if in_band and cand_report.passed:
                break

            # Feed specific detector, meaning, & divergence failures into the next iteration
            next_feedback = list(cand_report.feedback)
            if translated:
                next_feedback.append(f"Previous rewrite was not in {LOCALES[lang].name}; write in {LOCALES[lang].name} only.")
                current_text = locked.text
            elif sim < req.min_similarity:
                next_feedback.append(
                    f"Previous rewrite drifted too far from original meaning (similarity={sim:.2f} < {req.min_similarity:.2f}); stay closer to the original facts."
                )
                current_text = locked.text
            else:
                if sim > req.max_similarity:
                    next_feedback.append(
                        f"Previous rewrite is still too similar to the original (similarity={sim:.2f} > {req.max_similarity:.2f}); "
                        "reorganize paragraph order, invert clause structures, and reframe examples from a fresh angle."
                    )
                if overlap > req.max_lexical_overlap:
                    phrase_hint = f" Avoid reusing: {', '.join(repeated_phrases[:5])}." if repeated_phrases else ""
                    next_feedback.append(
                        f"Surface 3-gram overlap is too high ({overlap:.2f} > {req.max_lexical_overlap:.2f}); "
                        f"replace phrasing from scratch instead of swapping synonyms.{phrase_hint}"
                    )
                # Keep the original placeholder numbering; re-locking would renumber reordered URLs
                current_text = locked.text if missing else raw
            if missing:
                placeholders = {original: token for token, original in locked.tokens.items()}
                required = ", ".join(placeholders.get(term, term) for term in missing)
                next_feedback.append(f"You MUST include these exact terms: {required}")
            current_feedback = next_feedback

        return HumanizeResponse(
            text=best_text,
            lang=lang,
            passed=best_report.passed and best_in_band and not best_missing,
            iterations_used=iterations_used,
            semantic_similarity=best_sim,
            similarity_method=self.similarity.method,
            lexical_overlap=best_overlap,
            within_similarity_band=best_in_band,
            missing_terms=best_missing,
            before=before_report,
            after=best_report,
            highlights=build_ui_highlights(req.text, best_text, lang),
        )

    async def rewrite_segment(self, req: RewriteSegmentRequest) -> RewriteSegmentResponse:
        lang = detect_language(req.segment) if req.lang == "auto" else req.lang
        before_report = self.ensemble.evaluate(req.segment, lang=lang)
        locked = lock_segments(req.segment, req.preserve_terms)
        issues = req.issues or before_report.feedback
        user_prompt = (
            f"Style: {MODE_GUIDES[req.mode]}\n"
            + (f"Surrounding context (do not output context, only rewrite the target segment):\n{req.context}\n\n" if req.context else "")
            + (f"Required exact terms: {', '.join(req.preserve_terms)}\n" if req.preserve_terms else "")
            + ("Specific detector issues to fix:\n- " + "\n- ".join(issues) + "\n\n" if issues else "")
            + f"Target segment to rewrite:\n{locked.text}"
        )
        raw = await self.llm.complete(system_prompt=_system_prompt(lang), user_prompt=user_prompt, temperature=0.85)
        restored = locked.restore(raw)
        sim = self.similarity.similarity(req.segment, restored, lang)
        after_report = self.ensemble.evaluate(restored, lang=lang)
        return RewriteSegmentResponse(
            text=restored,
            semantic_similarity=sim,
            similarity_method=self.similarity.method,
            missing_terms=locked.verify_preserved(restored, req.preserve_terms),
            before=before_report,
            after=after_report,
            highlights=build_ui_highlights(req.segment, restored, lang),
        )

    @staticmethod
    def _build_prompt(
        text: str,
        mode_guide: str,
        intensity_guide: str,
        preserve_terms: list[str],
        feedback: list[str],
        attempt: int,
        source_label: str = "Text to rewrite",
    ) -> str:
        parts = [
            f"Style goal: {mode_guide}",
            f"Rewrite intensity: {intensity_guide}",
        ]
        if preserve_terms:
            parts.append(f"Keep these exact terms unchanged: {', '.join(preserve_terms)}")
        if feedback:
            bullet_list = "\n".join(f"- {item}" for item in feedback)
            parts.append(f"Detector & de-slop instructions (attempt #{attempt}):\n{bullet_list}")
        parts.append(f"{source_label}:\n{text}")
        return "\n\n".join(parts)
