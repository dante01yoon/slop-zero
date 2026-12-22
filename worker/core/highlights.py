from __future__ import annotations

import difflib
import re
from typing import Literal

from pydantic import BaseModel, Field

from worker.core.deslop import (
    EM_DASH_LANGS,
    PHRASE_REPLACEMENTS,
    WORD_RE,
    WORD_REPLACEMENTS,
    enum_opener_re,
)
from worker.core.language import HAN, LOCALES, Lang

SpanKind = Literal["phrase", "word", "em_dash", "enum_opener"]
Severity = Literal["high", "medium"]
DiffOp = Literal["equal", "replace", "delete", "insert"]


class SlopSpan(BaseModel):
    """Exact character-offset span in text for red UI highlighting & hover tooltips."""

    start: int
    end: int
    text: str
    kind: SpanKind
    severity: Severity = "high"
    reason: str
    suggestion: str = ""


class DiffSegment(BaseModel):
    """Word-preserving diff segment with exact character offsets for As-Is / To-Be UI rendering."""

    op: DiffOp
    start: int
    end: int
    text: str


class UIHighlights(BaseModel):
    """Frontend-ready metadata for As-Is red slop highlights and To-Be replacement highlights."""

    as_is_slop_spans: list[SlopSpan] = Field(default_factory=list)
    to_be_slop_spans: list[SlopSpan] = Field(default_factory=list)
    as_is_diff: list[DiffSegment] = Field(default_factory=list)
    to_be_diff: list[DiffSegment] = Field(default_factory=list)
    slop_spans_before: int = 0
    slop_spans_after: int = 0
    changed_ratio: float = 0.0


def find_slop_spans(text: str, lang: Lang = "en") -> list[SlopSpan]:
    """Locate exact [start, end] character spans of AI-slop phrases, words, em-dashes, and enum openers."""
    spans: list[SlopSpan] = []

    # 1. Phrase-level matches (highest priority)
    phrases = (
        PHRASE_REPLACEMENTS
        if lang == "en"
        else [(r.pattern.pattern, r.label, r.hint) for r in LOCALES[lang].rules if r.kind == "phrase"]
    )
    for pattern, label, suggestion in phrases:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            spans.append(
                SlopSpan(
                    start=match.start(),
                    end=match.end(),
                    text=match.group(0),
                    kind="phrase",
                    severity="high",
                    reason=f"AI cliché phrase: {label}",
                    suggestion=suggestion,
                )
            )

    # 2. Word-level matches (skip words already covered by a phrase span)
    if lang == "en":
        word_hits = [
            (match, f"use '{WORD_REPLACEMENTS[match.group(0).lower()]}'")
            for match in WORD_RE.finditer(text)
            if match.group(0).lower() in WORD_REPLACEMENTS
        ]
    else:
        word_hits = [
            (match, rule.hint)
            for rule in LOCALES[lang].rules
            if rule.kind == "word"
            for match in rule.pattern.finditer(text)
        ]
    for match, suggestion in word_hits:
        s, e = match.start(), match.end()
        if any(p.start <= s and e <= p.end for p in spans):
            continue
        spans.append(
            SlopSpan(
                start=s,
                end=e,
                text=match.group(0),
                kind="word",
                severity="medium",
                reason=f"AI-overused word: '{match.group(0).lower()}'",
                suggestion=suggestion,
            )
        )

    # 3. Em-dash spans
    for match in re.finditer(r"—| -- ", text) if lang in EM_DASH_LANGS else ():
        spans.append(
            SlopSpan(
                start=match.start(),
                end=match.end(),
                text=match.group(0),
                kind="em_dash",
                severity="medium",
                reason="Frequent LLM em-dash punctuation",
                suggestion="split into a short sentence or use a comma/parentheses",
            )
        )

    # 4. Textbook enumeration paragraph openers (First, / Second, / Finally,)
    enum_opener = enum_opener_re(lang)
    offset = 0
    for line in text.splitlines(keepends=True):
        m = enum_opener.match(line)
        if m:
            spans.append(
                SlopSpan(
                    start=offset + m.start(),
                    end=offset + m.end(),
                    text=m.group(0),
                    kind="enum_opener",
                    severity="medium",
                    reason="Symmetrical list-style paragraph opener",
                    suggestion="lead with the concrete claim instead of First/Second/Finally",
                )
            )
        offset += len(line)

    spans.sort(key=lambda sp: (sp.start, -(sp.end - sp.start)))
    return spans


# Chinese has no spaces, so it is diffed per character
_TOKEN_CHUNK_RE = re.compile(rf"[{HAN}]|[^\s{HAN}]+|\s+")


def compute_diff_segments(as_is: str, to_be: str) -> tuple[list[DiffSegment], list[DiffSegment], float]:
    """Compute exact character-offset diff segments for As-Is and To-Be UI highlighting."""
    a_chunks = [(m.group(0), m.start(), m.end()) for m in _TOKEN_CHUNK_RE.finditer(as_is)]
    b_chunks = [(m.group(0), m.start(), m.end()) for m in _TOKEN_CHUNK_RE.finditer(to_be)]

    a_tokens = [c[0] for c in a_chunks]
    b_tokens = [c[0] for c in b_chunks]

    matcher = difflib.SequenceMatcher(None, a_tokens, b_tokens, autojunk=False)
    as_is_segs: list[DiffSegment] = []
    to_be_segs: list[DiffSegment] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if i1 < i2:
            a_start = a_chunks[i1][1]
            a_end = a_chunks[i2 - 1][2]
            op_a: DiffOp = "equal" if tag == "equal" else ("delete" if tag == "delete" else "replace")
            as_is_segs.append(DiffSegment(op=op_a, start=a_start, end=a_end, text=as_is[a_start:a_end]))
        if j1 < j2:
            b_start = b_chunks[j1][1]
            b_end = b_chunks[j2 - 1][2]
            op_b: DiffOp = "equal" if tag == "equal" else ("insert" if tag == "insert" else "replace")
            to_be_segs.append(DiffSegment(op=op_b, start=b_start, end=b_end, text=to_be[b_start:b_end]))

    changed_ratio = round(1.0 - matcher.ratio(), 4)
    return as_is_segs, to_be_segs, changed_ratio


def build_ui_highlights(as_is: str, to_be: str, lang: Lang = "en") -> UIHighlights:
    """Build complete UI/UX highlight payload for As-Is and To-Be side-by-side rendering."""
    as_is_spans = find_slop_spans(as_is, lang)
    to_be_spans = find_slop_spans(to_be, lang)
    as_is_diff, to_be_diff, changed_ratio = compute_diff_segments(as_is, to_be)
    return UIHighlights(
        as_is_slop_spans=as_is_spans,
        to_be_slop_spans=to_be_spans,
        as_is_diff=as_is_diff,
        to_be_diff=to_be_diff,
        slop_spans_before=len(as_is_spans),
        slop_spans_after=len(to_be_spans),
        changed_ratio=changed_ratio,
    )
