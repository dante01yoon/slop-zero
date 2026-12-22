use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

const HAN: &str = r"\u{3400}-\u{4dbf}\u{4e00}-\u{9fff}";
const ZH_CHARS_PER_WORD: f64 = 1.6;

#[derive(Deserialize)]
struct Rule {
    kind: String,
    pattern: String,
    label: String,
    hint: String,
}

#[derive(Deserialize)]
struct Locale {
    rules: Vec<Rule>,
}

// Same file the Python worker loads, so both engines flag the same ko/zh/es phrases
static LOCALES: LazyLock<HashMap<String, Locale>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../worker/core/locales.json"))
        .expect("valid locales.json")
});

// One token per Chinese character, one per word in every other script
static TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(r"[{HAN}]|[\p{{Alphabetic}}\p{{N}}&&[^{HAN}]]+")).unwrap()
});

const ES_WORDS: &[&str] = &[
    "el", "la", "los", "las", "un", "una", "y", "del", "con", "por", "es", "está", "son", "más",
    "pero", "muy", "lo", "su", "sus", "al", "como", "que", "se", "para", "nos", "este", "esta",
    "fue", "hay",
];
const EN_WORDS: &[&str] = &[
    "the", "and", "of", "to", "in", "is", "that", "it", "for", "on", "with", "as", "are", "was",
    "be", "this", "we", "you", "at", "by", "from", "or", "have", "not", "our",
];

fn tokens(text: &str) -> Vec<String> {
    let lower = text.to_lowercase();
    TOKEN_RE
        .find_iter(&lower)
        .map(|m| m.as_str().to_string())
        .collect()
}

/// Mirrors `detect_language` in worker/core/language.py.
pub fn detect_language(text: &str) -> &'static str {
    let skip = Regex::new(r"```[\s\S]*?```|`[^`\n]+`|https?://[!-~]+").unwrap();
    let text = skip.replace_all(text, " ");
    let share = |lo: char, hi: char| text.chars().filter(|c| (lo..=hi).contains(c)).count() as f64;
    let letters = text.chars().filter(|c| c.is_alphabetic()).count() as f64;
    if letters == 0.0 {
        return "en";
    }
    if share('\u{ac00}', '\u{d7a3}') / letters >= 0.2 {
        return "ko";
    }
    let han = share('\u{3400}', '\u{4dbf}') + share('\u{4e00}', '\u{9fff}');
    if han / letters >= 0.2 && share('\u{3040}', '\u{30ff}') == 0.0 {
        return "zh";
    }
    let words = tokens(&text);
    let hits = |list: &[&str]| words.iter().filter(|w| list.contains(&w.as_str())).count();
    let spanish = hits(ES_WORDS)
        + text
            .to_lowercase()
            .chars()
            .filter(|c| "ñ¿¡".contains(*c))
            .count();
    if spanish >= 2 && spanish > hits(EN_WORDS) {
        "es"
    } else {
        "en"
    }
}

/// Offsets are counted in characters, matching the Python worker, not in UTF-8 bytes.
fn char_offsets(text: &str) -> impl Fn(usize) -> usize {
    let starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    move |byte| starts.partition_point(|&s| s < byte)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlopSpan {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub kind: String,
    pub severity: String,
    pub reason: String,
    pub suggestion: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiffSegment {
    pub op: String, // equal | replace | delete | insert
    pub start: usize,
    pub end: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UIHighlights {
    pub as_is_slop_spans: Vec<SlopSpan>,
    pub to_be_slop_spans: Vec<SlopSpan>,
    pub as_is_diff: Vec<DiffSegment>,
    pub to_be_diff: Vec<DiffSegment>,
    pub slop_spans_before: usize,
    pub slop_spans_after: usize,
    pub lexical_overlap: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalAnalysis {
    pub lang: String,
    pub word_count: usize,
    pub ai_slop_pct: f64,
    pub passed: bool,
    pub slop_spans: Vec<SlopSpan>,
}

const PHRASE_RULES: &[(&str, &str, &str)] = &[
    (
        r"(?i)\bin today'?s (?:(?:fast-paced|digital|modern|ever-evolving)\s+)+world,?\s*",
        "in today's ... world",
        "drop this filler opener and lead with the concrete subject",
    ),
    (
        r"(?i)\bit(?:'s| is) (?:worth noting|important to note|essential to remember) that\s*",
        "it's worth/important noting that",
        "delete the hedge and state the fact directly",
    ),
    (
        r"(?i)\bplays a (?:crucial|vital|pivotal|key) role in\b",
        "plays a crucial/pivotal role in",
        "replace with 'drives', 'shapes', or 'matters most for'",
    ),
    (
        r"(?i)\bserves as a (?:testament|beacon|reminder|catalyst) (?:to|for|of)\b",
        "serves as a testament/beacon to",
        "replace with 'shows', 'proves', or 'points to'",
    ),
    (
        r"(?i)\bnavigat(?:e|ing) the (?:complexities|landscape|intricacies) of\b",
        "navigating the complexities of",
        "replace with 'handling' or 'working through'",
    ),
    (
        r"(?i)\bunlock(?:ing)? the (?:full )?potential of\b",
        "unlock the potential of",
        "replace with 'get more out of' or state the concrete outcome",
    ),
    (
        r"(?i)\bin conclusion,?\s*|\bin summary,?\s*|\bto sum up,?\s*",
        "in conclusion / in summary",
        "drop the textbook sign-off and end with a concrete takeaway",
    ),
    (
        r"(?i)\bnot only\b.{3,80}\bbut also\b",
        "not only ... but also",
        "split into two direct clauses or use simple 'and'",
    ),
];

const WORD_RULES: &[(&str, &str)] = &[
    ("delve", "dig / look"),
    ("delves", "digs / looks"),
    ("tapestry", "mix / blend"),
    ("testament", "proof / sign"),
    ("underscore", "highlight / show"),
    ("pivotal", "central / decisive"),
    ("realm", "area / field"),
    ("landscape", "market / space"),
    ("multifaceted", "layered / varied"),
    ("seamless", "smooth / clean"),
    ("seamlessly", "smoothly / cleanly"),
    ("meticulous", "careful / thorough"),
    ("paramount", "top / main"),
    ("bolster", "back up / strengthen"),
    ("foster", "encourage / build"),
    ("leverage", "use"),
    ("leveraging", "using"),
    ("holistic", "full / end-to-end"),
    ("moreover", "also / on top of that"),
    ("furthermore", "also / beyond that"),
    ("consequently", "so / as a result"),
];

pub fn find_slop_spans(text: &str) -> Vec<SlopSpan> {
    let mut spans = match detect_language(text) {
        "en" => english_spans(text),
        lang => locale_spans(text, lang),
    };
    let to_char = char_offsets(text);
    for span in &mut spans {
        span.start = to_char(span.start);
        span.end = to_char(span.end);
    }
    spans.sort_by_key(|s| (s.start, std::cmp::Reverse(s.end - s.start)));
    spans
}

fn locale_spans(text: &str, lang: &str) -> Vec<SlopSpan> {
    let mut spans: Vec<SlopSpan> = Vec::new();
    // locales.json lists phrases before words, so a word inside a flagged phrase is skipped
    for rule in &LOCALES[lang].rules {
        let re = Regex::new(&format!("(?i){}", rule.pattern)).expect("valid locale pattern");
        for m in re.find_iter(text) {
            let is_phrase = rule.kind == "phrase";
            if !is_phrase
                && spans
                    .iter()
                    .any(|p| p.start <= m.start() && m.end() <= p.end)
            {
                continue;
            }
            spans.push(SlopSpan {
                start: m.start(),
                end: m.end(),
                text: m.as_str().to_string(),
                kind: rule.kind.clone(),
                severity: if is_phrase { "high" } else { "medium" }.to_string(),
                reason: if is_phrase {
                    format!("AI cliché phrase: {}", rule.label)
                } else {
                    format!("AI-overused word: '{}'", m.as_str().to_lowercase())
                },
                suggestion: rule.hint.clone(),
            });
        }
    }
    if lang == "ko" {
        push_em_dashes(text, &mut spans);
    }
    spans
}

fn english_spans(text: &str) -> Vec<SlopSpan> {
    let mut spans = Vec::new();

    for (pat, label, suggestion) in PHRASE_RULES {
        if let Ok(re) = Regex::new(pat) {
            for m in re.find_iter(text) {
                spans.push(SlopSpan {
                    start: m.start(),
                    end: m.end(),
                    text: m.as_str().to_string(),
                    kind: "phrase".to_string(),
                    severity: "high".to_string(),
                    reason: format!("AI cliché phrase: {label}"),
                    suggestion: suggestion.to_string(),
                });
            }
        }
    }

    let word_re = Regex::new(r"[A-Za-z][A-Za-z'-]*").unwrap();
    for m in word_re.find_iter(text) {
        let lower = m.as_str().to_lowercase();
        if let Some((_, repl)) = WORD_RULES.iter().find(|(w, _)| *w == lower) {
            let (s, e) = (m.start(), m.end());
            if spans.iter().any(|p| p.start <= s && e <= p.end) {
                continue;
            }
            spans.push(SlopSpan {
                start: s,
                end: e,
                text: m.as_str().to_string(),
                kind: "word".to_string(),
                severity: "medium".to_string(),
                reason: format!("AI-overused word: '{lower}'"),
                suggestion: format!("use '{repl}'"),
            });
        }
    }

    push_em_dashes(text, &mut spans);
    spans
}

fn push_em_dashes(text: &str, spans: &mut Vec<SlopSpan>) {
    let dash_re = Regex::new(r"—| -- ").unwrap();
    for m in dash_re.find_iter(text) {
        spans.push(SlopSpan {
            start: m.start(),
            end: m.end(),
            text: m.as_str().to_string(),
            kind: "em_dash".to_string(),
            severity: "medium".to_string(),
            reason: "Frequent LLM em-dash punctuation".to_string(),
            suggestion: "split into a short sentence or use commas/parentheses".to_string(),
        });
    }
}

/// Word 3-gram overlap, or character 5-gram overlap for Chinese.
pub fn lexical_overlap(as_is: &str, to_be: &str) -> f64 {
    let n = if detect_language(as_is) == "zh" { 5 } else { 3 };
    let (a, b) = (tokens(as_is), tokens(to_be));
    if a.len() < n || b.len() < n {
        return 0.0;
    }
    let orig: HashSet<String> = a.windows(n).map(|w| w.join(" ")).collect();
    let total = b.len() - n + 1;
    let shared = b.windows(n).filter(|w| orig.contains(&w.join(" "))).count();
    ((shared as f64 / total as f64) * 10000.0).round() / 10000.0
}

pub fn analyze_local(text: &str) -> LocalAnalysis {
    let lang = detect_language(text);
    let word_count = match lang {
        "en" => Regex::new(r"[A-Za-z][A-Za-z'-]*")
            .unwrap()
            .find_iter(text)
            .count(),
        "zh" => (tokens(text).len() as f64 / ZH_CHARS_PER_WORD).round_ties_even() as usize,
        _ => tokens(text).len(),
    }
    .max(1);
    let spans = find_slop_spans(text);
    let penalty: f64 = spans
        .iter()
        .map(|s| if s.kind == "phrase" { 3.5 } else { 1.8 })
        .sum();
    let pct = ((penalty / word_count as f64) * 100.0 * 14.0).clamp(0.0, 100.0);
    let ai_slop_pct = (pct * 100.0).round() / 100.0;
    LocalAnalysis {
        lang: lang.to_string(),
        word_count,
        ai_slop_pct,
        passed: ai_slop_pct < 35.0,
        slop_spans: spans,
    }
}

pub fn build_highlights(as_is: &str, to_be: &str) -> UIHighlights {
    let as_is_slop_spans = find_slop_spans(as_is);
    let to_be_slop_spans = find_slop_spans(to_be);
    let tok_re = Regex::new(&format!(r"[{HAN}]|[\S&&[^{HAN}]]+|\s+")).unwrap();
    let (as_is_char, to_be_char) = (char_offsets(as_is), char_offsets(to_be));

    let orig_words: HashSet<String> = tokens(as_is).into_iter().collect();
    let new_words: HashSet<String> = tokens(to_be).into_iter().collect();

    let as_is_diff = tok_re
        .find_iter(as_is)
        .map(|m| {
            let token = m.as_str();
            let norm = token
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            let op = if norm.is_empty() || new_words.contains(&norm) {
                "equal"
            } else {
                "replace"
            };
            DiffSegment {
                op: op.to_string(),
                start: as_is_char(m.start()),
                end: as_is_char(m.end()),
                text: token.to_string(),
            }
        })
        .collect();

    let to_be_diff = tok_re
        .find_iter(to_be)
        .map(|m| {
            let token = m.as_str();
            let norm = token
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            let op = if norm.is_empty() || orig_words.contains(&norm) {
                "equal"
            } else {
                "insert"
            };
            DiffSegment {
                op: op.to_string(),
                start: to_be_char(m.start()),
                end: to_be_char(m.end()),
                text: token.to_string(),
            }
        })
        .collect();

    UIHighlights {
        slop_spans_before: as_is_slop_spans.len(),
        slop_spans_after: to_be_slop_spans.len(),
        as_is_slop_spans,
        to_be_slop_spans,
        as_is_diff,
        to_be_diff,
        lexical_overlap: lexical_overlap(as_is, to_be),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_slop_and_computes_offsets() {
        let s = "In today's fast-paced digital world, teams delve into caching—and bolster speed.";
        let spans = find_slop_spans(s);
        assert!(spans.len() >= 3);
        for sp in &spans {
            let by_char: String = s.chars().skip(sp.start).take(sp.end - sp.start).collect();
            assert_eq!(by_char, sp.text);
        }
    }

    #[test]
    fn flags_slop_in_each_language_with_char_offsets() {
        for (lang, s, flagged) in [
            (
                "ko",
                "급변하는 디지털 시대에 소통하는 것이 매우 중요합니다.",
                "것이 매우 중요합니다",
            ),
            (
                "zh",
                "值得注意的是，缓存扮演着至关重要的角色。",
                "扮演着至关重要的角色",
            ),
            (
                "es",
                "Cabe destacar que la caché juega un papel crucial.",
                "juega un papel crucial",
            ),
        ] {
            let analysis = analyze_local(s);
            assert_eq!(analysis.lang, lang);
            assert!(!analysis.passed);
            assert!(
                analysis.slop_spans.iter().any(|sp| sp.text == flagged),
                "{lang}"
            );
            for sp in &analysis.slop_spans {
                let by_char: String = s.chars().skip(sp.start).take(sp.end - sp.start).collect();
                assert_eq!(by_char, sp.text);
            }
        }
    }

    #[test]
    fn overlap_is_measured_outside_ascii() {
        let ko = "배포 스크립트가 금요일에 두 번 멈췄다";
        assert_eq!(lexical_overlap(ko, ko), 1.0);
        assert_eq!(
            lexical_overlap("部署脚本周五坏了两次", "部署脚本周五坏了两次"),
            1.0
        );
    }

    #[test]
    fn highlights_reconstruct_strings() {
        let a = "In today's modern world, teams delve into caching.";
        let b = "Small teams inspect caching directly.";
        let hl = build_highlights(a, b);
        let ra: String = hl.as_is_diff.iter().map(|d| d.text.as_str()).collect();
        let rb: String = hl.to_be_diff.iter().map(|d| d.text.as_str()).collect();
        assert_eq!(ra, a);
        assert_eq!(rb, b);
        assert_eq!(hl.slop_spans_after, 0);
        assert!(hl.lexical_overlap < 0.2);
    }
}
