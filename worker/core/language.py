from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from worker.core.locking import FENCED_CODE_RE, INLINE_CODE_RE, URL_RE

Lang = Literal["en", "ko", "zh", "es"]
LangOption = Literal["auto", "en", "ko", "zh", "es"]

HAN = r"\u3400-\u4dbf\u4e00-\u9fff"
# One token per Chinese character, one per word in every other script
TOKEN_RE = re.compile(rf"[{HAN}]|[^\W_{HAN}]+")
_HAN_RE = re.compile(rf"[{HAN}]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7a3]")
_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_EN_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_ES_KO_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_ZH_SENTENCE_RE = re.compile(r"(?<=[。！？!?])\s*")
_ZH_CHARS_PER_WORD = 1.6

# Kept in sync with ES_WORDS / EN_WORDS in rust/src/slop.rs
_ES_WORDS = frozenset(
    {
        "el", "la", "los", "las", "un", "una", "y", "del", "con", "por", "es", "está", "son", "más",
        "pero", "muy", "lo", "su", "sus", "al", "como", "que", "se", "para", "nos", "este", "esta",
        "fue", "hay",
    }
)
_EN_WORDS = frozenset(
    {
        "the", "and", "of", "to", "in", "is", "that", "it", "for", "on", "with", "as", "are", "was",
        "be", "this", "we", "you", "at", "by", "from", "or", "have", "not", "our",
    }
)


@dataclass(frozen=True)
class SlopRule:
    kind: Literal["phrase", "word"]
    pattern: re.Pattern[str]
    weight: float
    label: str
    hint: str


@dataclass(frozen=True)
class Locale:
    name: str
    style: str
    enum_opener: re.Pattern[str]
    rules: tuple[SlopRule, ...]


def _load_locales() -> dict[str, Locale]:
    # Shared with the Rust binary (rust/src/slop.rs), so patterns must stay lookaround-free
    raw = json.loads(Path(__file__).with_name("locales.json").read_text(encoding="utf-8"))
    return {
        lang: Locale(
            name=loc["name"],
            style=loc["style"],
            enum_opener=re.compile(loc["enum_opener"], re.IGNORECASE),
            rules=tuple(
                SlopRule(**{**rule, "pattern": re.compile(rule["pattern"], re.IGNORECASE)})
                for rule in loc["rules"]
            ),
        )
        for lang, loc in raw.items()
    }


# English keeps its own tables in deslop.py and slop_heuristics.py
LOCALES = _load_locales()


def detect_language(text: str) -> Lang:
    """Pick the supported language of `text`, falling back to English for anything else."""
    for pattern in (FENCED_CODE_RE, INLINE_CODE_RE, URL_RE):
        text = pattern.sub(" ", text)
    letters = sum(ch.isalpha() for ch in text)
    if not letters:
        return "en"
    if len(_HANGUL_RE.findall(text)) / letters >= 0.2:
        return "ko"
    if len(_HAN_RE.findall(text)) / letters >= 0.2 and not _KANA_RE.search(text):
        return "zh"
    words = TOKEN_RE.findall(text.lower())
    spanish = sum(w in _ES_WORDS for w in words) + len(re.findall(r"[ñ¿¡]", text.lower()))
    return "es" if spanish >= 2 and spanish > sum(w in _EN_WORDS for w in words) else "en"


_SCRIPTS: dict[str, str] = {"zh": HAN, "ko": r"\uac00-\ud7a3"}
_CJK_RE = re.compile(rf"[{HAN}\uac00-\ud7a3\u3040-\u30ff]")


def foreign_characters(source: str, rewritten: str, lang: Lang) -> list[str]:
    """CJK characters outside the text's own script that the source does not have."""
    own = re.compile(f"[{_SCRIPTS[lang]}]") if lang in _SCRIPTS else None
    new = dict.fromkeys(c for c in _CJK_RE.findall(rewritten) if c not in source)
    return [c for c in new if not (own and own.match(c))]


def words_of(text: str, lang: Lang) -> list[str]:
    return (_ASCII_WORD_RE if lang == "en" else TOKEN_RE).findall(text)


def count_words(text: str, lang: Lang) -> int:
    """Word count, with Chinese characters converted to an approximate word count."""
    count = len(words_of(text, lang))
    return round(count / _ZH_CHARS_PER_WORD) if lang == "zh" else count


def split_sentences(text: str, lang: Lang = "en") -> list[str]:
    cleaned = re.sub(r"\s+", " ", text.strip())
    splitter = {"en": _EN_SENTENCE_RE, "zh": _ZH_SENTENCE_RE}.get(lang, _ES_KO_SENTENCE_RE)
    return [p.strip() for p in splitter.split(cleaned) if p.strip()]
