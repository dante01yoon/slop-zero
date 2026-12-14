use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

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

    spans.sort_by_key(|s| (s.start, std::cmp::Reverse(s.end - s.start)));
    spans
}

pub fn lexical_overlap_3gram(as_is: &str, to_be: &str) -> f64 {
    let tok_re = Regex::new(r"[a-z0-9]+").unwrap();
    let a: Vec<String> = tok_re
        .find_iter(&as_is.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect();
    let b: Vec<String> = tok_re
        .find_iter(&to_be.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect();
    if a.len() < 3 || b.len() < 3 {
        return 0.0;
    }
    let orig: HashSet<String> = a.windows(3).map(|w| w.join(" ")).collect();
    let total = b.len() - 2;
    let shared = b
        .windows(3)
        .filter(|w| orig.contains(&w.join(" ")))
        .count();
    ((shared as f64 / total as f64) * 10000.0).round() / 10000.0
}

pub fn analyze_local(text: &str) -> LocalAnalysis {
    let word_re = Regex::new(r"[A-Za-z][A-Za-z'-]*").unwrap();
    let word_count = word_re.find_iter(text).count().max(1);
    let spans = find_slop_spans(text);
    let penalty: f64 = spans
        .iter()
        .map(|s| if s.kind == "phrase" { 3.5 } else { 1.8 })
        .sum();
    let pct = ((penalty / word_count as f64) * 100.0 * 14.0).clamp(0.0, 100.0);
    let ai_slop_pct = (pct * 100.0).round() / 100.0;
    LocalAnalysis {
        word_count,
        ai_slop_pct,
        passed: ai_slop_pct < 35.0,
        slop_spans: spans,
    }
}

pub fn build_highlights(as_is: &str, to_be: &str) -> UIHighlights {
    let as_is_slop_spans = find_slop_spans(as_is);
    let to_be_slop_spans = find_slop_spans(to_be);
    let tok_re = Regex::new(r"\S+|\s+").unwrap();

    let orig_words: HashSet<String> = Regex::new(r"[a-z0-9]+")
        .unwrap()
        .find_iter(&as_is.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect();
    let new_words: HashSet<String> = Regex::new(r"[a-z0-9]+")
        .unwrap()
        .find_iter(&to_be.to_lowercase())
        .map(|m| m.as_str().to_string())
        .collect();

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
                start: m.start(),
                end: m.end(),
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
                start: m.start(),
                end: m.end(),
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
        lexical_overlap: lexical_overlap_3gram(as_is, to_be),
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
            assert_eq!(&s[sp.start..sp.end], sp.text);
        }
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
