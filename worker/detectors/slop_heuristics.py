from __future__ import annotations

import math
import re
from collections import Counter

from worker.core.deslop import EM_DASH_LANGS
from worker.core.language import LOCALES, Lang, count_words, split_sentences, words_of
from worker.detectors.base import BaseDetector, DetectorResult

# High-signal English AI slop single words (lowercase)
SLOP_WORDS: dict[str, float] = {
    "delve": 3.0,
    "delves": 3.0,
    "delving": 3.0,
    "tapestry": 3.0,
    "testament": 2.5,
    "underscore": 2.0,
    "underscores": 2.0,
    "underscoring": 2.0,
    "pivotal": 2.0,
    "realm": 2.0,
    "nuanced": 1.8,
    "multifaceted": 2.5,
    "intricate": 1.8,
    "beacon": 2.5,
    "landscape": 1.5,
    "leverage": 1.5,
    "leveraging": 1.5,
    "foster": 1.8,
    "fostering": 1.8,
    "bolster": 1.8,
    "spearhead": 2.0,
    "paramount": 2.2,
    "meticulous": 1.8,
    "meticulously": 2.0,
    "seamless": 1.8,
    "seamlessly": 2.2,
    "transformative": 2.0,
    "game-changer": 2.2,
    "ever-evolving": 2.5,
    "cutting-edge": 1.8,
    "holistic": 2.0,
    "synergy": 2.0,
    "embark": 2.0,
    "elevate": 1.8,
    "vibrant": 1.5,
    "bustling": 1.8,
    "moreover": 1.4,
    "furthermore": 1.4,
    "consequently": 1.3,
    "additionally": 1.3,
    "crucial": 1.2,
    "vital": 1.2,
    "indispensable": 2.0,
    "unprecedented": 1.5,
    "commendable": 2.0,
}

# High-signal English AI slop phrases (regex, weight, human-readable label)
SLOP_PHRASES: list[tuple[str, float, str]] = [
    (r"\bin today'?s (?:fast-paced|digital|modern|ever-evolving) world\b", 4.0, "in today's ... world"),
    (r"\bit(?:'s| is) (?:worth noting|important to note|essential to remember) that\b", 3.5, "it's worth/important noting that"),
    (r"\bnot only\b.{3,80}\bbut also\b", 2.5, "not only ... but also"),
    (r"\bin conclusion\b", 2.5, "in conclusion"),
    (r"\bto sum up\b|\bin summary\b", 2.0, "in summary / to sum up"),
    (r"\bplays a (?:crucial|vital|pivotal|key) role\b", 3.0, "plays a crucial/pivotal role"),
    (r"\ba testament to\b", 3.0, "a testament to"),
    (r"\bserves as a (?:reminder|beacon|catalyst|testament)\b", 3.0, "serves as a ..."),
    (r"\bnavigat(?:e|ing) the (?:complexities|landscape|intricacies)\b", 3.5, "navigating the complexities/landscape"),
    (r"\bunlock(?:ing)? the (?:full )?potential\b", 3.0, "unlock the potential"),
    (r"\bpav(?:e|ing) the way for\b", 2.5, "paving the way for"),
    (r"\b(?:on the other hand|that being said|with that in mind)\b", 1.5, "filler transition"),
    (r"\bwhether you(?:'re| are) .{3,50} or .{3,50}\b", 2.5, "whether you're X or Y"),
    (r"\bfrom .{2,35} to .{2,35}, .{2,35} offers\b", 2.5, "from X to Y, Z offers"),
    (r"\bdive (?:deep )?into\b", 2.5, "dive into"),
    (r"\blet'?s explore\b", 2.5, "let's explore"),
    (r"\bin the realm of\b", 3.0, "in the realm of"),
    (r"\bstands out as\b", 2.0, "stands out as"),
]


class SlopHeuristicsDetector(BaseDetector):
    """Fast, deterministic AI-slop & stylometry detector."""

    name = "slop_heuristics"
    languages = frozenset({"en", "ko", "zh", "es"})

    def score(self, text: str, threshold_pct: float = 35.0, lang: Lang = "en") -> DetectorResult:
        word_count = max(count_words(text, lang), 1)
        sentences = split_sentences(text, lang)
        sent_count = max(len(sentences), 1)

        # 1. Slop lexicon density
        matched_words: list[str] = []
        matched_phrases: list[str] = []
        word_penalty = 0.0
        phrase_penalty = 0.0
        if lang == "en":
            for w in (w.lower() for w in words_of(text, lang)):
                if w in SLOP_WORDS:
                    word_penalty += SLOP_WORDS[w]
                    if w not in matched_words:
                        matched_words.append(w)

            # 2. Slop phrase matches
            lower_text = text.lower()
            for pattern, weight, label in SLOP_PHRASES:
                hits = re.findall(pattern, lower_text)
                if hits:
                    phrase_penalty += weight * len(hits)
                    matched_phrases.append(f"{label} (x{len(hits)})")
        else:
            for rule in LOCALES[lang].rules:
                count = len(rule.pattern.findall(text))
                if count and rule.kind == "word":
                    word_penalty += rule.weight * count
                    matched_words.append(rule.label)
                elif count:
                    phrase_penalty += rule.weight * count
                    matched_phrases.append(f"{rule.label} (x{count})")

        # Normalize lexicon+phrase density per 100 words
        slop_density = ((word_penalty + phrase_penalty) / word_count) * 100.0
        lexicon_score = min(100.0, slop_density * 14.0)

        # 3. Em-dash / en-dash overuse (classic LLM tic)
        em_dashes = text.count("—") + text.count(" -- ")
        em_dash_per_100 = (em_dashes / word_count) * 100.0
        em_dash_score = min(100.0, max(0.0, (em_dash_per_100 - 0.8) * 30.0)) if lang in EM_DASH_LANGS else 0.0

        # 4. Burstiness (sentence length coefficient of variation)
        sent_lengths = [count_words(s, lang) for s in sentences]
        if len(sent_lengths) >= 3:
            mean_len = sum(sent_lengths) / len(sent_lengths)
            variance = sum((x - mean_len) ** 2 for x in sent_lengths) / len(sent_lengths)
            std_len = math.sqrt(variance)
            cv = std_len / max(mean_len, 1.0)
            # Human prose typically has CV >= 0.45; uniform AI prose often sits around 0.15-0.35
            burstiness_score = max(0.0, min(100.0, (0.50 - cv) / 0.35 * 100.0))
        else:
            cv = 0.5
            burstiness_score = 20.0

        # 5. Repeated sentence openers
        openers = ["".join(tokens[: 2 if lang == "zh" else 1]).lower() for s in sentences if (tokens := words_of(s, lang))]
        opener_counts = Counter(openers)
        repeated_openers = sum(c - 1 for c in opener_counts.values() if c >= 2)
        opener_ratio = repeated_openers / sent_count
        opener_score = min(100.0, max(0.0, (opener_ratio - 0.15) * 200.0))

        # Weighted aggregate (0..100%)
        ai_pct = round(
            min(
                100.0,
                max(
                    0.0,
                    0.50 * lexicon_score
                    + 0.25 * burstiness_score
                    + 0.15 * em_dash_score
                    + 0.10 * opener_score,
                ),
            ),
            2,
        )

        feedback: list[str] = []
        if matched_words:
            feedback.append(f"Remove AI-cliche words: {', '.join(matched_words[:10])}")
        if matched_phrases:
            feedback.append(f"Rewrite AI-cliche phrases: {', '.join(matched_phrases[:6])}")
        if em_dash_score >= 25.0:
            feedback.append(f"Reduce em-dashes ({em_dashes} found); use commas, periods, or parentheses instead.")
        if len(sent_lengths) >= 3 and cv < 0.38:
            feedback.append(
                f"Sentence lengths are too uniform (CV={cv:.2f}); mix crisp short sentences (4-8 words) with longer ones."
            )
        if opener_score >= 30.0:
            feedback.append("Vary sentence openings; avoid repeating the same starting words.")

        return DetectorResult(
            name=self.name,
            ai_pct=ai_pct,
            passed=ai_pct < threshold_pct,
            details={
                "word_count": word_count,
                "sentence_count": len(sentences),
                "burstiness_cv": round(cv, 3),
                "em_dash_count": em_dashes,
                "matched_words": matched_words,
                "matched_phrases": matched_phrases,
                "subscores": {
                    "lexicon": round(lexicon_score, 1),
                    "burstiness": round(burstiness_score, 1),
                    "em_dash": round(em_dash_score, 1),
                    "openers": round(opener_score, 1),
                },
            },
            feedback=feedback,
        )
