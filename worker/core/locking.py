from __future__ import annotations

import re
from dataclasses import dataclass

FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
# Korean and Chinese text often follows a URL without a space
URL_RE = re.compile(r"https?://[^\s)\]>\"'\u3000-\u9fff\uac00-\ud7a3\uff00-\uffef]+")


@dataclass
class LockedText:
    text: str
    tokens: dict[str, str]

    def restore(self, rewritten: str) -> str:
        result = rewritten
        # Restore in reverse insertion order to handle nested replacements safely
        for placeholder, original in reversed(list(self.tokens.items())):
            result = result.replace(placeholder, original)
        return result

    def verify_preserved(self, rewritten: str, preserve_terms: list[str]) -> list[str]:
        missing: list[str] = []
        lower_rewritten = rewritten.lower()
        for term in preserve_terms:
            if term and term.lower() not in lower_rewritten:
                missing.append(term)
        return missing


def lock_segments(text: str, preserve_terms: list[str] | None = None) -> LockedText:
    """Protect code blocks, inline code, URLs, and optional exact terms from alteration."""
    tokens: dict[str, str] = {}
    counter = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal counter
        placeholder = f"__LOCK_{counter}__"
        tokens[placeholder] = match.group(0)
        counter += 1
        return placeholder

    working = FENCED_CODE_RE.sub(_replace, text)
    working = INLINE_CODE_RE.sub(_replace, working)
    working = URL_RE.sub(_replace, working)

    # Note: preserve_terms are kept visible in prose (so the LLM keeps grammar natural)
    # and verified post-rewrite; only code/URLs are replaced with opaque placeholders.
    _ = preserve_terms
    return LockedText(text=working, tokens=tokens)
