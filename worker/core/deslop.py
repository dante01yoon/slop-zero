from __future__ import annotations

import re

from pydantic import BaseModel, Field

from worker.core.language import LOCALES, Lang, count_words, split_sentences

WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")

# Concrete AI-slop -> low-slop plain-English replacement hints
PHRASE_REPLACEMENTS: list[tuple[str, str, str]] = [
    (
        r"\bin today'?s (?:(?:fast-paced|digital|modern|ever-evolving)\s+)+world,?\s*",
        "in today's ... world",
        "drop this filler opener completely and start with the concrete subject",
    ),
    (
        r"\bit(?:'s| is) (?:worth noting|important to note|essential to remember) that\s*",
        "it's worth/important noting that",
        "delete the hedge and state the fact directly",
    ),
    (
        r"\bplays a (?:crucial|vital|pivotal|key) role in\b",
        "plays a crucial/pivotal role in",
        "replace with 'drives', 'shapes', or 'matters most for'",
    ),
    (
        r"\bserves as a (?:testament|beacon|reminder|catalyst) (?:to|for|of)\b",
        "serves as a testament/beacon to",
        "replace with 'shows', 'proves', or 'points to'",
    ),
    (
        r"\bnavigat(?:e|ing) the (?:complexities|landscape|intricacies) of\b",
        "navigating the complexities of",
        "replace with 'handling', 'dealing with', or 'working through'",
    ),
    (
        r"\bunlock(?:ing)? the (?:full )?potential of\b",
        "unlock the potential of",
        "replace with 'get more out of' or state the concrete outcome",
    ),
    (
        r"\bpav(?:e|ing) the way for\b",
        "paving the way for",
        "replace with 'makes room for', 'enables', or 'leads to'",
    ),
    (
        r"\bin conclusion,?\s*|\bin summary,?\s*|\bto sum up,?\s*",
        "in conclusion / in summary",
        "drop the textbook sign-off and end with a concrete takeaway",
    ),
    (
        r"\bdive (?:deep )?into\b",
        "dive into",
        "replace with 'look at', 'break down', or 'walk through'",
    ),
    (
        r"\bnot only\b.{3,80}\bbut also\b",
        "not only ... but also",
        "split into two direct clauses or use simple 'and'",
    ),
]

WORD_REPLACEMENTS: dict[str, str] = {
    "delve": "dig / look",
    "delves": "digs / looks",
    "delving": "digging / looking",
    "tapestry": "mix / blend",
    "testament": "proof / sign",
    "underscore": "highlight / show",
    "underscores": "highlights / shows",
    "pivotal": "central / decisive",
    "realm": "area / field",
    "landscape": "market / space / field",
    "multifaceted": "layered / varied",
    "intricate": "detailed / tangled",
    "seamless": "smooth / clean",
    "seamlessly": "smoothly / cleanly",
    "meticulous": "careful / thorough",
    "meticulously": "carefully",
    "paramount": "top / main",
    "bolster": "back up / strengthen",
    "foster": "encourage / build",
    "fostering": "building / supporting",
    "leverage": "use",
    "leveraging": "using",
    "ever-evolving": "fast-changing / shifting",
    "cutting-edge": "new / modern",
    "holistic": "full / end-to-end",
    "moreover": "also / on top of that",
    "furthermore": "also / beyond that",
    "consequently": "so / as a result",
    "additionally": "also / plus",
    "crucial": "key / essential",
    "vital": "needed / key",
}

ENUM_OPENER_RE = re.compile(r"^\s*(?:first|second|third|finally|lastly|moreover|furthermore)[,:]\s+", re.IGNORECASE)


# Dashes are ordinary punctuation in Chinese (——) and Spanish (—inciso—)
EM_DASH_LANGS = frozenset({"en", "ko"})


def enum_opener_re(lang: Lang) -> re.Pattern[str]:
    return ENUM_OPENER_RE if lang == "en" else LOCALES[lang].enum_opener


class SlopSuggestion(BaseModel):
    kind: str  # phrase | word | structure
    matched: str
    suggestion: str


class DeslopPlan(BaseModel):
    suggestions: list[SlopSuggestion] = Field(default_factory=list)
    structural_issues: list[str] = Field(default_factory=list)
    prompt_instructions: list[str] = Field(default_factory=list)


def build_deslop_plan(text: str, lang: Lang = "en") -> DeslopPlan:
    """Analyze text and produce concrete low-slop word & sentence-structure rewrite suggestions."""
    suggestions: list[SlopSuggestion] = []
    structural_issues: list[str] = []
    lower_text = text.lower()

    if lang == "en":
        # 1. Phrase-level replacements
        for pattern, label, replacement in PHRASE_REPLACEMENTS:
            if re.search(pattern, lower_text):
                suggestions.append(SlopSuggestion(kind="phrase", matched=label, suggestion=replacement))

        # 2. Word-level replacements
        seen_words: set[str] = set()
        for token in WORD_RE.findall(lower_text):
            if token in WORD_REPLACEMENTS and token not in seen_words:
                seen_words.add(token)
                suggestions.append(
                    SlopSuggestion(kind="word", matched=token, suggestion=f"use '{WORD_REPLACEMENTS[token]}'")
                )
    else:
        for rule in LOCALES[lang].rules:
            if match := rule.pattern.search(text):
                suggestions.append(
                    SlopSuggestion(kind=rule.kind, matched=match.group(0), suggestion=rule.hint)
                )

    # 3. Structural diagnostics
    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    enum_paragraphs = [p for p in paragraphs if enum_opener_re(lang).match(p)]
    if len(enum_paragraphs) >= 2:
        structural_issues.append(
            "Symmetrical list-style paragraph openers detected (First / Second / Finally style); "
            "merge or reorder ideas and lead each paragraph with a concrete claim instead."
        )

    em_dashes = text.count("—") + text.count(" -- ")
    if em_dashes >= 2 and lang in EM_DASH_LANGS:
        structural_issues.append(
            f"Found {em_dashes} em-dashes; break side-clauses into short standalone sentences or parentheses."
        )

    sentences = split_sentences(text, lang)
    long_runs = [s for s in sentences if count_words(s, lang) >= 28]
    if len(long_runs) >= 2:
        structural_issues.append(
            f"Found {len(long_runs)} long sentences (28+ words); split at least half into crisp 8-14 word sentences."
        )

    prompt_instructions: list[str] = []
    for s in suggestions[:12]:
        prompt_instructions.append(f"Replace '{s.matched}' -> {s.suggestion}")
    prompt_instructions.extend(structural_issues)

    return DeslopPlan(
        suggestions=suggestions,
        structural_issues=structural_issues,
        prompt_instructions=prompt_instructions,
    )
