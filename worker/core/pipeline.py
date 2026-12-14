from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from worker.core.llm import LLMClient
from worker.core.locking import lock_segments
from worker.core.similarity import SimilarityGuard
from worker.detectors.ensemble import DetectorEnsemble, EnsembleReport

ModeType = Literal["natural", "academic", "casual", "concise"]
IntensityType = Literal["light", "balanced", "aggressive"]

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


class HumanizeRequest(BaseModel):
    text: str = Field(min_length=1)
    mode: ModeType = "natural"
    intensity: IntensityType = "balanced"
    preserve_terms: list[str] = Field(default_factory=list)
    max_iterations: int = Field(default=3, ge=1, le=5)
    target_avg_pct: float = Field(default=25.0, ge=0.0, le=100.0)
    target_max_pct: float = Field(default=35.0, ge=0.0, le=100.0)
    min_similarity: float = Field(default=0.82, ge=0.0, le=1.0)


class HumanizeResponse(BaseModel):
    text: str
    passed: bool
    iterations_used: int
    semantic_similarity: float
    missing_terms: list[str]
    before: EnsembleReport
    after: EnsembleReport


class RewriteSegmentRequest(BaseModel):
    segment: str = Field(min_length=1)
    context: str = ""
    mode: ModeType = "natural"
    issues: list[str] = Field(default_factory=list)
    preserve_terms: list[str] = Field(default_factory=list)


class RewriteSegmentResponse(BaseModel):
    text: str
    semantic_similarity: float
    before: EnsembleReport
    after: EnsembleReport


class HumanizerPipeline:
    def __init__(
        self,
        llm: LLMClient,
        ensemble: DetectorEnsemble,
        similarity: SimilarityGuard,
    ) -> None:
        self.llm = llm
        self.ensemble = ensemble
        self.similarity = similarity

    async def humanize(self, req: HumanizeRequest) -> HumanizeResponse:
        before_report = self.ensemble.evaluate(
            req.text,
            target_avg_pct=req.target_avg_pct,
            target_max_pct=req.target_max_pct,
        )

        # Already clean: return immediately without wasting LLM tokens
        if before_report.passed:
            return HumanizeResponse(
                text=req.text,
                passed=True,
                iterations_used=0,
                semantic_similarity=1.0,
                missing_terms=[],
                before=before_report,
                after=before_report,
            )

        locked = lock_segments(req.text, req.preserve_terms)
        base_temp, intensity_guide = INTENSITY_PARAMS[req.intensity]
        mode_guide = MODE_GUIDES[req.mode]

        best_text = req.text
        best_report = before_report
        best_sim = 1.0
        best_missing: list[str] = []

        current_text = locked.text
        current_feedback = list(before_report.feedback)
        iterations_used = 0

        for step in range(1, req.max_iterations + 1):
            iterations_used = step
            temp = min(1.15, base_temp + 0.08 * (step - 1))
            user_prompt = self._build_prompt(
                text=current_text,
                mode_guide=mode_guide,
                intensity_guide=intensity_guide,
                preserve_terms=req.preserve_terms,
                feedback=current_feedback,
                attempt=step,
            )
            raw_candidate = await self.llm.complete(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=temp,
            )
            restored = locked.restore(raw_candidate)
            sim = self.similarity.similarity(req.text, restored)
            missing = locked.verify_preserved(restored, req.preserve_terms)
            cand_report = self.ensemble.evaluate(
                restored,
                target_avg_pct=req.target_avg_pct,
                target_max_pct=req.target_max_pct,
            )

            # Accept candidate as new best if it preserves meaning & improves AI score
            meaning_ok = sim >= req.min_similarity and not missing
            is_better = cand_report.avg_ai_pct < best_report.avg_ai_pct
            if meaning_ok and (is_better or best_text == req.text):
                best_text = restored
                best_report = cand_report
                best_sim = sim
                best_missing = missing

            if meaning_ok and cand_report.passed:
                break

            # Feed specific detector & guard failures into the next iteration
            next_feedback = list(cand_report.feedback)
            if sim < req.min_similarity:
                next_feedback.append(
                    f"Previous rewrite drifted too far from original meaning (similarity={sim:.2f}); stay closer to the original facts."
                )
                current_text = locked.text
            else:
                current_text = lock_segments(restored, req.preserve_terms).text
            if missing:
                next_feedback.append(f"You MUST include these exact terms: {', '.join(missing)}")
            current_feedback = next_feedback

        return HumanizeResponse(
            text=best_text,
            passed=best_report.passed and best_sim >= req.min_similarity and not best_missing,
            iterations_used=iterations_used,
            semantic_similarity=best_sim,
            missing_terms=best_missing,
            before=before_report,
            after=best_report,
        )

    async def rewrite_segment(self, req: RewriteSegmentRequest) -> RewriteSegmentResponse:
        before_report = self.ensemble.evaluate(req.segment)
        locked = lock_segments(req.segment, req.preserve_terms)
        issues = req.issues or before_report.feedback
        user_prompt = (
            f"Style: {MODE_GUIDES[req.mode]}\n"
            + (f"Surrounding context (do not output context, only rewrite the target segment):\n{req.context}\n\n" if req.context else "")
            + (f"Required exact terms: {', '.join(req.preserve_terms)}\n" if req.preserve_terms else "")
            + ("Specific detector issues to fix:\n- " + "\n- ".join(issues) + "\n\n" if issues else "")
            + f"Target segment to rewrite:\n{locked.text}"
        )
        raw = await self.llm.complete(system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt, temperature=0.85)
        restored = locked.restore(raw)
        sim = self.similarity.similarity(req.segment, restored)
        after_report = self.ensemble.evaluate(restored)
        return RewriteSegmentResponse(
            text=restored,
            semantic_similarity=sim,
            before=before_report,
            after=after_report,
        )

    @staticmethod
    def _build_prompt(
        text: str,
        mode_guide: str,
        intensity_guide: str,
        preserve_terms: list[str],
        feedback: list[str],
        attempt: int,
    ) -> str:
        parts = [
            f"Style goal: {mode_guide}",
            f"Rewrite intensity: {intensity_guide}",
        ]
        if preserve_terms:
            parts.append(f"Keep these exact terms unchanged: {', '.join(preserve_terms)}")
        if feedback:
            bullet_list = "\n".join(f"- {item}" for item in feedback)
            parts.append(f"Detector feedback to address (attempt #{attempt}):\n{bullet_list}")
        parts.append(f"Text to rewrite:\n{text}")
        return "\n\n".join(parts)
