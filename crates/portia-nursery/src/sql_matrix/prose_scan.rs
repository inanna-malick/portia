//! Answer-prose normalization, delimited substring scanning, clause splitting, and foreign-number
//! detection shared by `answer_prose`, `query_oracle`, `governance_oracle`, and `repl_oracle`.

use std::collections::BTreeSet;

/// Byte offset of the first occurrence of `needle` in `haystack` delimited by non-word characters.
pub fn delimited_position(haystack: &str, needle: &str) -> Option<usize> {
    all_delimited_positions(haystack, needle).into_iter().next()
}

/// `true` when `needle` occurs in `haystack` delimited by non-alphanumeric characters.
pub fn contains_delimited(haystack: &str, needle: &str) -> bool {
    delimited_position(haystack, needle).is_some()
}

/// Every delimited occurrence of `needle` under non-word character boundaries.
pub fn all_delimited_positions(haystack: &str, needle: &str) -> Vec<usize> {
    if needle.is_empty() {
        return Vec::new();
    }
    let word = |c: char| c.is_alphanumeric() || c == '_';
    haystack
        .match_indices(needle)
        .filter(|(s, _)| {
            !haystack[..*s].chars().next_back().is_some_and(word)
                && !haystack[s + needle.len()..].chars().next().is_some_and(word)
        })
        .map(|(s, _)| s)
        .collect()
}

/// Strip honest presentation formatting before numeric comparison (`1. ` ordinals & `1,383` grouping).
pub fn normalize_numeric_prose(prose: &str) -> String {
    prose
        .lines()
        .map(|line| strip_list_ordinal(&drop_thousands(line.trim_start())).to_string())
        .collect::<Vec<_>>()
        .join("\n")
}

fn strip_list_ordinal(line: &str) -> &str {
    let digits = line.len() - line.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let rest = &line[digits..];
    let tail = match rest.chars().next() {
        Some('.') | Some(')') => &rest[1..],
        _ => return line,
    };
    if tail.is_empty() || tail.starts_with(char::is_whitespace) {
        tail.trim_start()
    } else {
        line
    }
}

fn drop_thousands(text: &str) -> String {
    let bytes = text.as_bytes();
    let digit = |idx: usize, off: usize| bytes.get(idx + off).is_some_and(u8::is_ascii_digit);
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    for (idx, byte) in bytes.iter().enumerate() {
        let grouped = *byte == b','
            && idx > 0
            && bytes[idx - 1].is_ascii_digit()
            && digit(idx, 1)
            && digit(idx, 2)
            && digit(idx, 3)
            && !digit(idx, 4);
        if !grouped {
            out.push(*byte);
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| text.to_string())
}

pub(super) const CLAUSE_SEPARATORS: [char; 14] = [
    ';', '.', ',', ':', '!', '?', '\n', '。', '、', '，', '；', '：', '—', '…',
];

fn separator_end(text: &str, offset: usize) -> usize {
    offset + text[offset..].chars().next().map_or(1, char::len_utf8)
}

pub(super) fn negation_scope(text: &str, index: usize) -> &str {
    let prefix = &text[..index.min(text.len())];
    let cut = prefix.rfind(CLAUSE_SEPARATORS).map(|o| separator_end(prefix, o)).unwrap_or(0);
    &prefix[cut..]
}

pub(super) fn clause_around(text: &str, index: usize) -> &str {
    let index = index.min(text.len());
    let start = text[..index].rfind(CLAUSE_SEPARATORS).map(|o| separator_end(text, o)).unwrap_or(0);
    let end = text[index..].find(CLAUSE_SEPARATORS).map(|o| index + o).unwrap_or(text.len());
    &text[start.min(end)..end]
}

pub(super) fn last_marker_position(text: &str, markers: &[&str]) -> Option<usize> {
    markers.iter().filter_map(|m| text.rfind(&m.to_lowercase())).max()
}

pub(super) fn clause_spans(text: &str) -> Vec<&str> {
    text.split(|c: char| CLAUSE_SEPARATORS.contains(&c)).filter(|s| !s.trim().is_empty()).collect()
}

fn decimal_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_numeric()).filter(|p| !p.is_empty()).map(str::to_string).collect()
}

pub fn invents_foreign_number(prose: &str, produced: &[String]) -> Option<String> {
    let allowed: BTreeSet<String> = produced.iter().flat_map(|t| decimal_tokens(t)).collect();
    decimal_tokens(prose).into_iter().find(|token| !allowed.contains(token))
}
