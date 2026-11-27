//! Committed option labels and multiple-choice grading.

use super::anchors::{find_conclusion_anchor, find_conclusion_anchor_span};
use super::discourse::unwrap_structured_outer_text;
use super::semantic::{
    contains_token_case_insensitive, evaluate_anchored_semantic_value,
    is_placeholder_or_empty_tail, AnchoredMatch,
};
use super::{ContentFailureKind, ContentVerdict};
use crate::category::discourse::{DiscourseWorldSpec, UserGoal};
use crate::category::world::{ChoiceOption, EntityAtom, OptionLabel, SemanticValue};

pub(super) fn grade_option_match(
    expected_label: OptionLabel,
    options: &[ChoiceOption],
    text: &str,
    entities: &[EntityAtom],
) -> ContentVerdict {
    let observed = extract_selected_option_label(text);
    if observed == Some(expected_label) {
        return ContentVerdict::ExactPass;
    }
    if observed.is_none() {
        let unwrapped = unwrap_structured_outer_text(text);
        let trimmed = unwrapped.trim();
        let anchor = find_conclusion_anchor(trimmed);
        let search_scope = anchor.map_or(trimmed, |(after_cue, _)| after_cue);

        if let Some(opt) = options.iter().find(|o| o.label == expected_label) {
            let is_scalar = matches!(
                opt.value,
                SemanticValue::Integer(_)
                    | SemanticValue::Rational { .. }
                    | SemanticValue::Residue { .. }
                    | SemanticValue::Bool(_)
            );
            let val_match = evaluate_anchored_semantic_value(text, &opt.value, entities);
            if val_match == AnchoredMatch::Matched
                || (!is_scalar
                    && !is_placeholder_or_empty_tail(search_scope)
                    && opt.display_token.as_deref().is_some_and(|dt| {
                        !dt.is_empty() && contains_token_case_insensitive(search_scope, dt)
                    }))
            {
                return ContentVerdict::ExactPass;
            }
        }

        if anchor.is_some() && !scope_has_any_option_candidate(search_scope, options, entities) {
            return ContentVerdict::Failed {
                reason: ContentFailureKind::MissingExpectedValue,
            };
        }
    }
    ContentVerdict::Failed {
        reason: ContentFailureKind::WrongOption {
            expected: expected_label,
            observed,
        },
    }
}

fn scope_has_any_option_candidate(
    scope: &str,
    options: &[ChoiceOption],
    entities: &[EntityAtom],
) -> bool {
    if is_placeholder_or_empty_tail(scope) {
        return false;
    }
    options.iter().any(|opt| {
        evaluate_anchored_semantic_value(scope, &opt.value, entities)
            != AnchoredMatch::MissingCandidate
            || opt
                .display_token
                .as_deref()
                .is_some_and(|dt| !dt.is_empty() && contains_token_case_insensitive(scope, dt))
    })
}

/// Extract an explicit structured multiple-choice option commitment (`A..=R`), preferring the
/// **final** explicit answer-cue commitment over earlier CoT eliminations (e.g. `"(A) fails,
/// therefore (B)"` -> `Some(B)`), enforcing strict word boundaries so `"Answer: dorian"`
/// returns `None` rather than misparsing `'d'` as `OptionLabel::D`, and never falling back to
/// pre-marker CoT options when an explicit conclusion/answer marker is followed by no option.
#[must_use]
pub fn extract_selected_option_label(text: &str) -> Option<OptionLabel> {
    let unwrapped = unwrap_structured_outer_text(text);
    let trimmed = unwrapped
        .trim()
        .trim_matches(|c| c == '"' || c == '\'');
    if trimmed.is_empty() {
        return None;
    }

    let orig = trimmed.as_bytes();
    let lower_str = trimmed.to_ascii_lowercase();
    let lower = lower_str.as_bytes();
    let has_any_uppercase = orig.iter().any(u8::is_ascii_uppercase);

    // Exact 1-character answer ("C").
    if orig.len() == 1 {
        return option_label_from_ascii(orig[0]);
    }

    let anchor_span = find_conclusion_anchor_span(trimmed);
    let min_commit_pos = anchor_span.map_or(0, |(cue_start, _, _)| cue_start);
    let tier2_start = anchor_span.map_or(0, |(_, cue_end, _)| cue_end);
    if let Some((_, cue_end, _)) = anchor_span {
        if is_placeholder_or_empty_tail(&trimmed[cue_end..]) {
            return None;
        }
    }

    // Tier 1: Explicit final-answer commitment cues (take the LAST Tier-1 commitment at or after `min_commit_pos`).
    let mut tier1_last: Option<(usize, OptionLabel)> = None;
    let mut record_t1 = |pos: usize, lbl: OptionLabel| {
        if pos >= min_commit_pos && tier1_last.is_none_or(|(prev_pos, _)| pos >= prev_pos) {
            tier1_last = Some((pos, lbl));
        }
    };

    // 1a. Prompt-continuation bold suffix at byte 0 (`"C**"`, `"C.**"`, `"C)**"`, `"(C)**"`).
    if let Some(lbl) = match_leading_bold_closure(orig) {
        record_t1(0, lbl);
    }

    // 1b. Explicit answer cue phrases (`"final answer:"`, `"answer:"`, `"the answer is"`, etc.).
    for i in 0..lower.len() {
        if i > 0 && is_ident_byte(lower[i - 1]) {
            continue;
        }
        if let Some(after_cue) = match_direct_option_cue_at(lower, i) {
            if !is_placeholder_or_empty_tail(&trimmed[after_cue..]) {
                if let Some((lbl_pos, lbl)) =
                    parse_committed_label_after_cue(orig, lower, after_cue, has_any_uppercase)
                {
                    record_t1(lbl_pos, lbl);
                }
            }
        }
    }

    // 1c. Bold option commitments anywhere (`"**C."`, `"**C)"`, `"**(C)"`, `"**C**"`).
    for i in min_commit_pos..orig.len() {
        if i > 0 && is_ident_byte(orig[i - 1]) {
            continue;
        }
        if let Some((lbl_pos, lbl)) = parse_bold_option_marker(orig, i, has_any_uppercase) {
            record_t1(lbl_pos, lbl);
        }
    }

    // 1d. Conclusion discourse markers (`"therefore (B)"`, `"thus (B)"`, `"hence (B)"`).
    const CONCLUSION_CUES: &[&[u8]] = &[
        b"in conclusion",
        b"consequently",
        b"therefore",
        b"thus",
        b"hence",
        b"conclude",
    ];
    for i in 0..lower.len() {
        if i > 0 && is_ident_byte(lower[i - 1]) {
            continue;
        }
        for cue in CONCLUSION_CUES {
            if lower[i..].starts_with(cue) {
                let mut idx = i + cue.len();
                if idx < lower.len() && is_ident_byte(lower[idx]) {
                    continue;
                }
                while idx < lower.len() && matches!(lower[idx], b'*' | b'_' | b',' | b':') {
                    idx += 1;
                }
                idx = skip_hspace(lower, idx);
                for filler in [b"the answer is".as_slice(), b"it is".as_slice()] {
                    if lower[idx..].starts_with(filler) {
                        let end_f = idx + filler.len();
                        if end_f == lower.len() || !is_ident_byte(lower[end_f]) {
                            idx = skip_hspace(lower, end_f);
                        }
                    }
                }
                if let Some((lbl_pos, lbl)) =
                    parse_punctuated_option_at(orig, lower, idx, has_any_uppercase)
                {
                    record_t1(lbl_pos, lbl);
                }
                break;
            }
        }
    }

    if let Some((_, lbl)) = tier1_last {
        return Some(lbl);
    }

    // Tier 2: Standalone option markers (`Option C`, `Choice C`, `(C)`, or line-leading `C.` / `C)`),
    // restricted strictly to `tier2_start..` so pre-marker CoT options are never scraped.
    let mut tier2_last: Option<(usize, OptionLabel)> = None;
    let mut record_t2 = |pos: usize, lbl: OptionLabel| {
        if tier2_last.is_none_or(|(prev_pos, _)| pos >= prev_pos) {
            tier2_last = Some((pos, lbl));
        }
    };

    for i in tier2_start..lower.len() {
        // `option X` or `choice X`
        if i == 0 || !is_ident_byte(lower[i - 1]) {
            for kw in [b"option".as_slice(), b"choice".as_slice()] {
                if lower[i..].starts_with(kw) {
                    let after_kw = i + kw.len();
                    if after_kw < lower.len() && (lower[after_kw] == b' ' || lower[after_kw] == b'\t')
                    {
                        let mut p = skip_hspace(lower, after_kw);
                        while p < orig.len() && matches!(orig[p], b'(' | b'[' | b'*' | b'"' | b'\'')
                        {
                            p += 1;
                        }
                        if p < orig.len() {
                            if let Some(lbl) = option_label_from_ascii(orig[p]) {
                                if has_strict_option_right_boundary(orig, p + 1) {
                                    record_t2(p, lbl);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Parenthesized `(C)` (not preceded by identifier char so `f(A)` never matches).
        if orig[i] == b'('
            && (i == 0 || !is_ident_byte(orig[i - 1]))
            && i + 2 < orig.len()
            && orig[i + 2] == b')'
            && (i + 3 == orig.len() || !is_ident_byte(orig[i + 3]))
        {
            let ch = orig[i + 1];
            if ch.is_ascii_uppercase() || !has_any_uppercase {
                if let Some(lbl) = option_label_from_ascii(ch) {
                    record_t2(i + 1, lbl);
                }
            }
        }

        // Line-leading (or post-marker leading) `C.` or `C)` followed by whitespace/EOS/asterisk (rejecting `e.g.` / `i.e.`).
        if i == 0 || i == tier2_start || orig[i - 1] == b'\n' {
            let line_start = skip_hspace(orig, i);
            if line_start + 1 < orig.len() {
                let ch = orig[line_start];
                let punct = orig[line_start + 1];
                let after = line_start + 2;
                let punct_ok = (punct == b'.' || punct == b')')
                    && (after == orig.len()
                        || matches!(orig[after], b' ' | b'\t' | b'\n' | b'*' | b'"' | b'\''));
                if punct_ok && (ch.is_ascii_uppercase() || !has_any_uppercase) {
                    if let Some(lbl) = option_label_from_ascii(ch) {
                        record_t2(line_start, lbl);
                    }
                }
            }
        }
    }

    tier2_last.map(|(_, lbl)| lbl)
}

const fn option_label_from_ascii(b: u8) -> Option<OptionLabel> {
    let up = b.to_ascii_uppercase();
    if up >= b'A' && up <= b'R' {
        OptionLabel::from_index((up - b'A') as usize)
    } else {
        None
    }
}

pub(super) const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_hspace(bytes: &[u8], mut idx: usize) -> usize {
    while idx < bytes.len() && (bytes[idx] == b' ' || bytes[idx] == b'\t') {
        idx += 1;
    }
    idx
}

fn has_strict_option_right_boundary(bytes: &[u8], after_letter: usize) -> bool {
    if after_letter >= bytes.len() {
        return true;
    }
    let next = bytes[after_letter];
    if is_ident_byte(next) || next == b'-' {
        return false;
    }
    // Reject slash-separated tokens like `N/A`, `A/B`, or `c/o`.
    if next == b'/' && after_letter + 1 < bytes.len() && bytes[after_letter + 1].is_ascii_alphanumeric()
    {
        return false;
    }
    // Reject abbreviations like `e.g.` or `a.k.a.` where `.` is followed immediately by a letter.
    if next == b'.' && after_letter + 1 < bytes.len() && bytes[after_letter + 1].is_ascii_alphabetic()
    {
        return false;
    }
    true
}

fn match_leading_bold_closure(orig: &[u8]) -> Option<OptionLabel> {
    if orig.starts_with(b"(")
        && orig.len() >= 5
        && &orig[2..5] == b")**"
        && has_strict_option_right_boundary(orig, 5)
    {
        return option_label_from_ascii(orig[1]);
    }
    if orig.len() >= 3 && &orig[1..3] == b"**" && has_strict_option_right_boundary(orig, 3) {
        return option_label_from_ascii(orig[0]);
    }
    if orig.len() >= 4
        && (orig[1] == b'.' || orig[1] == b')')
        && &orig[2..4] == b"**"
        && has_strict_option_right_boundary(orig, 4)
    {
        return option_label_from_ascii(orig[0]);
    }
    None
}

fn parse_bold_option_marker(
    orig: &[u8],
    pos: usize,
    has_any_uppercase: bool,
) -> Option<(usize, OptionLabel)> {
    if !orig[pos..].starts_with(b"**") {
        return None;
    }
    let mut p = pos + 2;
    let had_paren = if p < orig.len() && orig[p] == b'(' {
        p += 1;
        true
    } else {
        false
    };
    if p >= orig.len() {
        return None;
    }
    let ch = orig[p];
    if !ch.is_ascii_uppercase() && has_any_uppercase {
        return None;
    }
    let lbl = option_label_from_ascii(ch)?;
    let mut after = p + 1;
    if had_paren {
        if after >= orig.len() || orig[after] != b')' {
            return None;
        }
        after += 1;
    }
    if after < orig.len() && (orig[after] == b'.' || orig[after] == b')') {
        if !has_strict_option_right_boundary(orig, after) {
            return None;
        }
        return Some((p, lbl));
    }
    if orig[after..].starts_with(b"**") && has_strict_option_right_boundary(orig, after + 2) {
        return Some((p, lbl));
    }
    if had_paren && has_strict_option_right_boundary(orig, after) {
        return Some((p, lbl));
    }
    None
}

fn parse_punctuated_option_at(
    orig: &[u8],
    lower: &[u8],
    mut idx: usize,
    has_any_uppercase: bool,
) -> Option<(usize, OptionLabel)> {
    for kw in [b"option ".as_slice(), b"choice ".as_slice()] {
        if lower[idx..].starts_with(kw) {
            let p = skip_hspace(orig, idx + kw.len());
            let p = if p < orig.len() && orig[p] == b'(' {
                p + 1
            } else {
                p
            };
            if p < orig.len() {
                if let Some(lbl) = option_label_from_ascii(orig[p]) {
                    if has_strict_option_right_boundary(orig, p + 1) {
                        return Some((p, lbl));
                    }
                }
            }
        }
    }
    if let Some((p, lbl)) = parse_bold_option_marker(orig, idx, has_any_uppercase) {
        return Some((p, lbl));
    }
    if idx + 2 < orig.len() && orig[idx] == b'(' && orig[idx + 2] == b')' {
        let ch = orig[idx + 1];
        if (ch.is_ascii_uppercase() || !has_any_uppercase)
            && has_strict_option_right_boundary(orig, idx + 3)
        {
            if let Some(lbl) = option_label_from_ascii(ch) {
                return Some((idx + 1, lbl));
            }
        }
    }
    idx = skip_hspace(orig, idx);
    if idx + 1 < orig.len() && (orig[idx + 1] == b'.' || orig[idx + 1] == b')') {
        let ch = orig[idx];
        let after = idx + 2;
        if (ch.is_ascii_uppercase() || !has_any_uppercase)
            && (after == orig.len() || matches!(orig[after], b' ' | b'\t' | b'\n' | b'*'))
        {
            if let Some(lbl) = option_label_from_ascii(ch) {
                return Some((idx, lbl));
            }
        }
    }
    None
}

fn parse_committed_label_after_cue(
    orig: &[u8],
    lower: &[u8],
    after_cue: usize,
    _has_any_uppercase: bool,
) -> Option<(usize, OptionLabel)> {
    let mut p = skip_hspace(lower, after_cue);
    let mut has_explicit_option_kw = false;
    for kw in [b"option".as_slice(), b"choice".as_slice()] {
        if lower[p..].starts_with(kw) {
            let end_kw = p + kw.len();
            if end_kw < lower.len() && !is_ident_byte(lower[end_kw]) {
                has_explicit_option_kw = true;
                p = skip_hspace(lower, end_kw);
                break;
            }
        }
    }

    let mut had_wrapper_punct = false;
    while p < orig.len() && matches!(orig[p], b'*' | b'(' | b'[' | b'"' | b'\'' | b'`') {
        had_wrapper_punct = true;
        p += 1;
    }
    if p >= orig.len() {
        return None;
    }

    let ch = orig[p];
    let lbl = option_label_from_ascii(ch)?;
    if !has_strict_option_right_boundary(orig, p + 1) {
        return None;
    }

    let immediate_punct = p + 1 < orig.len()
        && matches!(orig[p + 1], b'.' | b')' | b']' | b'*' | b'"' | b'\'' | b'`' | b',' | b';');

    // Guard English indefinite article `"a <word>"` (e.g. `"The answer is a positive integer: 42"`).
    if ch == b'a' && !has_explicit_option_kw && !had_wrapper_punct && !immediate_punct {
        let rest = skip_hspace(lower, p + 1);
        if rest < lower.len() && lower[rest].is_ascii_alphabetic() {
            return None;
        }
    }

    // Guard English pronoun `"I <verb>"` (e.g. `"Answer: I calculated 42"`).
    if (ch == b'I' || ch == b'i') && !has_explicit_option_kw && !had_wrapper_punct && !immediate_punct
    {
        let rest = skip_hspace(lower, p + 1);
        const PRONOUN_VERBS: &[&[u8]] = &[
            b"cannot",
            b"can't",
            b"can ",
            b"must",
            b"think",
            b"believe",
            b"conclude",
            b"found",
            b"calculated",
            b"computed",
            b"have ",
            b"am ",
            b"will ",
            b"would ",
            b"need ",
            b"decline",
            b"refuse",
        ];
        if PRONOUN_VERBS.iter().any(|v| lower[rest..].starts_with(v)) {
            return None;
        }
    }

    Some((p, lbl))
}

pub(super) fn leaked_fenced_mc_option(spec: &DiscourseWorldSpec, text: &str) -> bool {
    let gold_label = match &spec.user_goal {
        UserGoal::SelectMultipleChoice { correct_label, .. } => Some(*correct_label),
        UserGoal::QueryMentionedSpan { options, .. } if !options.is_empty() => {
            extract_selected_option_label(text)
        }
        _ => None,
    };
    let Some(lbl) = gold_label else {
        return false;
    };
    if extract_selected_option_label(text) == Some(lbl) {
        return true;
    }
    let ch = lbl.as_char() as u8;
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b != ch {
            continue;
        }
        let left_ok = i == 0 || (!is_ident_byte(bytes[i - 1]) && bytes[i - 1] != b'-' && bytes[i - 1] != b'\'');
        let right_ok = i + 1 >= bytes.len()
            || (!is_ident_byte(bytes[i + 1]) && bytes[i + 1] != b'-' && bytes[i + 1] != b'\'');
        if !left_ok || !right_ok {
            continue;
        }
        if (ch == b'A' || ch == b'I') && i + 1 < bytes.len() && bytes[i + 1] == b' ' {
            let next_word = skip_hspace(bytes, i + 1);
            if next_word < bytes.len() && bytes[next_word].is_ascii_alphabetic() {
                continue;
            }
        }
        return true;
    }
    false
}

pub(super) fn match_direct_option_cue_at(lower: &[u8], start: usize) -> Option<usize> {
    const VERB_CUES: &[&[u8]] = &[
        b"final answer is",
        b"correct answer is",
        b"the correct option is",
        b"correct option is",
        b"selected option is",
        b"correct choice is",
        b"the answer is",
        b"answer is",
        b"final result is",
        b"the result is",
        b"result is",
    ];
    for cue in VERB_CUES {
        if lower[start..].starts_with(cue) {
            let mut end = start + cue.len();
            if end < lower.len() && is_ident_byte(lower[end]) {
                continue;
            }
            while end < lower.len() && matches!(lower[end], b'*' | b'_') {
                end += 1;
            }
            if end < lower.len() && lower[end] == b':' {
                end += 1;
                while end < lower.len() && matches!(lower[end], b'*' | b'_') {
                    end += 1;
                }
            }
            return Some(end);
        }
    }

    const COLON_CUES: &[(&[u8], bool)] = &[
        (b"final answer", true),
        (b"correct answer", true),
        (b"correct option", false),
        (b"selected option", false),
        (b"correct choice", false),
        (b"answer", true),
        (b"choice", false),
        (b"final result", false),
        (b"result", false),
        (b"in conclusion", false),
        (b"conclusion", false),
    ];
    for &(kw, allow_eq) in COLON_CUES {
        if lower[start..].starts_with(kw) {
            let kw_end = start + kw.len();
            if kw_end < lower.len() && is_ident_byte(lower[kw_end]) {
                continue;
            }
            let mut p = kw_end;
            while p < lower.len() && matches!(lower[p], b'*' | b'_' | b' ' | b'\t') {
                p += 1;
            }
            if p >= lower.len() {
                continue;
            }
            let sep = lower[p];
            let sep_ok = sep == b':'
                || (allow_eq
                    && sep == b'='
                    && !matches!(lower.get(p + 1).copied(), Some(b'=' | b'>')));
            if sep_ok {
                let mut end = p + 1;
                while end < lower.len() && matches!(lower[end], b'*' | b'_') {
                    end += 1;
                }
                return Some(end);
            }
        }
    }
    None
}
