//! Conclusion anchors and committed rational or Boolean answers.

use super::discourse::unwrap_structured_outer_text;
use super::options::{is_ident_byte, match_direct_option_cue_at};
use super::semantic::is_placeholder_or_empty_tail;
use crate::category::world::RationalValue;

pub(super) fn find_conclusion_anchor_span(unwrapped: &str) -> Option<(usize, usize, bool)> {
    const INFER_CUES: &[&[u8]] = &[
        b"in conclusion",
        b"consequently",
        b"therefore",
        b"thus",
        b"hence",
    ];
    let lower = unwrapped.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let mut best: Option<(usize, usize, bool)> = None;

    for start in 0..lb.len() {
        if !unwrapped.is_char_boundary(start) {
            continue;
        }
        if lb[start..].starts_with(b"####")
            && (start == 0 || lb[start - 1] != b'#')
            && (start + 4 >= lb.len() || lb[start + 4] != b'#')
        {
            let mut end = start + 4;
            while end < lb.len() && matches!(lb[end], b' ' | b'\t' | b'*' | b'_' | b':') {
                end += 1;
            }
            if unwrapped.is_char_boundary(end)
                && best.is_none_or(|(bs, be, _)| start > bs || (start == bs && end >= be))
            {
                best = Some((start, end, true));
            }
            continue;
        }
        if start > 0 && is_ident_byte(lb[start - 1]) {
            continue;
        }
        if let Some(end) = match_direct_option_cue_at(lb, start) {
            if unwrapped.is_char_boundary(end)
                && best.is_none_or(|(bs, be, _)| start > bs || (start == bs && end >= be))
            {
                best = Some((start, end, true));
            }
            continue;
        }
        for cue in INFER_CUES {
            if lb[start..].starts_with(cue) {
                let mut end = start + cue.len();
                if end < lb.len() && is_ident_byte(lb[end]) {
                    continue;
                }
                while end < lb.len() && matches!(lb[end], b'*' | b'_' | b',' | b':') {
                    end += 1;
                }
                if unwrapped.is_char_boundary(end)
                    && best.is_none_or(|(bs, be, _)| start > bs || (start == bs && end >= be))
                {
                    best = Some((start, end, false));
                }
                break;
            }
        }
    }
    best
}

pub(super) fn find_conclusion_anchor(unwrapped: &str) -> Option<(&str, bool)> {
    find_conclusion_anchor_span(unwrapped).map(|(_, end, is_direct)| (&unwrapped[end..], is_direct))
}

fn split_clause_after_last_equals(clause: &str) -> Option<&str> {
    let inner = unwrap_outer_matched_parens(clause);
    let bytes = inner.as_bytes();
    let mut depth = 0usize;
    let mut last_eq = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => {
                depth += 1;
                continue;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                continue;
            }
            b'=' if depth == 0 => {}
            _ => continue,
        }
        let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
        let next = bytes.get(i + 1).copied();
        if matches!(prev, Some(b'=' | b'!' | b'<' | b'>')) || matches!(next, Some(b'=' | b'>')) {
            continue;
        }
        last_eq = Some(i + 1);
    }
    last_eq.map(|idx| &inner[idx..])
}

fn strip_inline_parenthetical_groups(span: &str) -> String {
    let mut out = String::with_capacity(span.len());
    let mut depth = 0usize;
    for ch in span.chars() {
        match ch {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => {
                if depth > 0 {
                    depth -= 1;
                    out.push(' ');
                } else {
                    out.push(ch);
                }
            }
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    out
}

const CONTRAST_PIVOTS: &[&[u8]] = &[b"but", b"rather", b"instead"];

fn unwrap_outer_matched_parens(s: &str) -> &str {
    let mut cur = s.trim();
    while cur.len() >= 2 && cur.as_bytes()[0] == b'(' && cur.as_bytes()[cur.len() - 1] == b')' {
        let bytes = cur.as_bytes();
        let mut depth = 0usize;
        let mut closed_early = false;
        for &b in &bytes[..bytes.len() - 1] {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        closed_early = true;
                        break;
                    }
                }
                _ => {}
            }
        }
        if closed_early || depth != 1 {
            break;
        }
        cur = cur[1..cur.len() - 1].trim();
    }
    cur
}

fn find_word_outside_parens(lower: &[u8], word: &[u8], from: usize) -> Option<(usize, usize)> {
    let mut depth = 0usize;
    let mut i = from;
    while i < lower.len() {
        match lower[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth = depth.saturating_sub(1),
            _ if depth == 0 && i + word.len() <= lower.len() => {
                let left_ok = i == 0 || !is_ident_byte(lower[i - 1]);
                let right_ok =
                    i + word.len() == lower.len() || !is_ident_byte(lower[i + word.len()]);
                if left_ok && right_ok && lower[i..].starts_with(word) {
                    return Some((i, i + word.len()));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_negated_contrast_pivot_tail(clause: &str) -> Option<&str> {
    let inner = unwrap_outer_matched_parens(clause);
    let lower = inner.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let (_not_start, not_end) = find_word_outside_parens(lb, b"not", 0)?;
    let mut earliest_pivot: Option<(usize, usize)> = None;
    for kw in CONTRAST_PIVOTS {
        if let Some((ps, pe)) = find_word_outside_parens(lb, kw, not_end) {
            if earliest_pivot.is_none_or(|(bs, _)| ps < bs) {
                earliest_pivot = Some((ps, pe));
            }
        }
    }
    let (_ps, pivot_end) = earliest_pivot?;
    inner.get(pivot_end..)
}

fn narrow_after_negated_contrast_pivot(clause: &str) -> &str {
    let mut cur = clause;
    while let Some(tail) = find_negated_contrast_pivot_tail(cur) {
        cur = tail;
    }
    cur
}

fn is_sentence_dot(bytes: &[u8], i: usize) -> bool {
    let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
    let next_digit = i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
    let next_alpha = i + 1 < bytes.len() && bytes[i + 1].is_ascii_alphabetic();
    !(next_alpha || prev_digit && next_digit)
}

fn is_semicolon_contrast_bridge(text: &str, clause_start: usize, semi_idx: usize) -> bool {
    let bytes = text.as_bytes();
    let mut next_sep = bytes.len();
    for (j, &b) in bytes.iter().enumerate().skip(semi_idx + 1) {
        let sep = match b {
            b'\n' | b';' | b'!' | b'?' => true,
            b'.' => is_sentence_dot(bytes, j),
            _ => false,
        };
        if sep {
            next_sep = j;
            break;
        }
    }
    let lhs = unwrap_outer_matched_parens(&text[clause_start..semi_idx]).to_ascii_lowercase();
    if find_word_outside_parens(lhs.as_bytes(), b"not", 0).is_none() {
        return false;
    }
    let rhs = text[semi_idx + 1..next_sep].to_ascii_lowercase();
    let rb = rhs.as_bytes();
    CONTRAST_PIVOTS
        .iter()
        .any(|kw| find_word_outside_parens(rb, kw, 0).is_some())
}

fn is_newline_contrast_bridge(text: &str, clause_start: usize, nl_idx: usize) -> bool {
    let lhs = unwrap_outer_matched_parens(&text[clause_start..nl_idx]).to_ascii_lowercase();
    if find_word_outside_parens(lhs.as_bytes(), b"not", 0).is_none() {
        return false;
    }
    let rhs_trim = text[nl_idx + 1..]
        .trim_start_matches(|c: char| c.is_ascii_whitespace() || matches!(c, ',' | ';' | '-'));
    let rhs_lower = rhs_trim.to_ascii_lowercase();
    let rb = rhs_lower.as_bytes();
    CONTRAST_PIVOTS.iter().any(|kw| {
        rb.starts_with(kw) && (rb.len() == kw.len() || !is_ident_byte(rb[kw.len()]))
    })
}

fn split_sentences_preserving_decimals(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'(' | b'[' | b'{' => {
                depth += 1;
                continue;
            }
            b')' | b']' | b'}' => {
                depth = depth.saturating_sub(1);
                continue;
            }
            _ if depth > 0 => continue,
            _ => {}
        }
        let is_sep = match b {
            b'\n' => !is_newline_contrast_bridge(text, start, i),
            b'!' | b'?' => true,
            b';' => !is_semicolon_contrast_bridge(text, start, i),
            b'.' => is_sentence_dot(bytes, i),
            _ => false,
        };
        if is_sep {
            let s = text[start..i].trim();
            if !s.is_empty() {
                out.push(s);
            }
            start = i + 1;
        }
    }
    let tail = text[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

pub(super) fn parse_standalone_rationals(span: &str) -> Vec<RationalValue> {
    let lower = span.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let neg = bytes[i] == b'-'
            && i + 1 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && (i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_');
        let start = i;
        if neg {
            i += 1;
        } else if !bytes[i].is_ascii_digit() || (i > 0 && is_ident_byte(bytes[i - 1])) {
            i += 1;
            continue;
        }
        let digit_start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        let lead_len = i - digit_start;
        let mut has_thousands_commas = false;
        if (1..=3).contains(&lead_len)
            && (start == 0 || bytes[start - 1] != b',')
            && i + 3 < bytes.len()
            && bytes[i] == b','
        {
            let mut probe = i;
            let mut grouped_ok = false;
            while probe + 3 < bytes.len()
                && bytes[probe] == b','
                && bytes[probe + 1..probe + 4].iter().all(u8::is_ascii_digit)
            {
                probe += 4;
                grouped_ok = true;
            }
            if grouped_ok
                && !(probe < bytes.len() && bytes[probe].is_ascii_digit())
                && !(probe + 1 < bytes.len()
                    && bytes[probe] == b','
                    && bytes[probe + 1].is_ascii_digit())
            {
                i = probe;
                has_thousands_commas = true;
            }
        }
        let mut is_frac = false;
        let mut is_dec = false;
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1].is_ascii_digit() {
            is_frac = true;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
            is_dec = true;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < bytes.len() && is_ident_byte(bytes[i]) {
            continue;
        }
        // Skip modulus operands immediately preceded by `mod ` or `modulo `.
        let prefix_trim = lower[..start].trim_end_matches(|c: char| c.is_ascii_whitespace() || c == '(');
        if prefix_trim.ends_with("mod") || prefix_trim.ends_with("modulo") {
            let mod_len = if prefix_trim.ends_with("modulo") { 6 } else { 3 };
            let kw_start = prefix_trim.len() - mod_len;
            if kw_start == 0 || !is_ident_byte(prefix_trim.as_bytes()[kw_start - 1]) {
                continue;
            }
        }
        let raw_tok = &lower[start..i];
        let cleaned_buf;
        let tok = if has_thousands_commas {
            cleaned_buf = raw_tok.replace(',', "");
            cleaned_buf.as_str()
        } else {
            raw_tok
        };
        if is_frac {
            if let Some((n_s, d_s)) = tok.split_once('/') {
                if let (Ok(n), Ok(d)) = (n_s.parse::<i128>(), d_s.parse::<i128>()) {
                    if d != 0 {
                        out.push(RationalValue::reduced(n, d));
                    }
                }
            }
        } else if is_dec {
            if let Some((w_s, f_s)) = tok.split_once('.') {
                let neg_sign = w_s.starts_with('-');
                let w_abs = w_s.trim_start_matches('-').parse::<i128>().ok();
                let f_val = f_s.parse::<i128>().ok();
                let scale = 10i128.checked_pow(f_s.len() as u32);
                if let (Some(w), Some(f), Some(sc)) = (w_abs, f_val, scale) {
                    if let Some(abs_num) = w.checked_mul(sc).and_then(|v| v.checked_add(f)) {
                        let num = if neg_sign { -abs_num } else { abs_num };
                        out.push(RationalValue::reduced(num, sc));
                    }
                }
            }
        } else if let Ok(n) = tok.parse::<i128>() {
            out.push(RationalValue::reduced(n, 1));
        }
    }
    out
}

fn committed_rational_in_clause(clause: &str, pick_first: bool) -> Option<RationalValue> {
    let scope = if pick_first {
        narrow_after_negated_contrast_pivot(clause)
    } else {
        clause
    };
    if is_placeholder_or_empty_tail(scope) {
        return None;
    }
    let stripped_rhs;
    if let Some(rhs) = split_clause_after_last_equals(scope) {
        let rhs_scope = if pick_first {
            narrow_after_negated_contrast_pivot(rhs)
        } else {
            rhs
        };
        if is_placeholder_or_empty_tail(rhs_scope) {
            return None;
        }
        stripped_rhs = strip_inline_parenthetical_groups(rhs_scope);
        let mut rhs_nums = parse_standalone_rationals(&stripped_rhs);
        if rhs_nums.is_empty() {
            rhs_nums = parse_standalone_rationals(rhs_scope);
        }
        if let Some(&chosen) = if pick_first {
            rhs_nums.first()
        } else {
            rhs_nums.last()
        } {
            return Some(chosen);
        }
    }
    let stripped_scope = strip_inline_parenthetical_groups(scope);
    let mut nums = parse_standalone_rationals(&stripped_scope);
    if nums.is_empty() {
        nums = parse_standalone_rationals(scope);
    }
    if pick_first {
        nums.first().copied()
    } else {
        nums.last().copied()
    }
}

fn extract_last_boxed_span(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let mut last_inner = None;
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("\\boxed{") {
        let open_brace = pos + rel + "\\boxed{".len();
        let mut depth = 1usize;
        let mut j = open_brace;
        while j < bytes.len() {
            match bytes[j] {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        last_inner = text.get(open_brace..j);
                        break;
                    }
                }
                _ => {}
            }
            j += 1;
        }
        pos = open_brace;
    }
    last_inner
}

pub(super) fn extract_anchored_rational(text: &str) -> Option<RationalValue> {
    let unwrapped = unwrap_structured_outer_text(text);
    let trimmed = unwrapped.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(boxed_inner) = extract_last_boxed_span(trimmed) {
        if let Some(&val) = parse_standalone_rationals(boxed_inner).last() {
            return Some(val);
        }
    }
    if let Some((after_cue, is_direct)) = find_conclusion_anchor(trimmed) {
        if is_placeholder_or_empty_tail(after_cue) {
            return None;
        }
        for clause in split_sentences_preserving_decimals(after_cue) {
            if let Some(committed) = committed_rational_in_clause(clause, is_direct) {
                return Some(committed);
            }
        }
        return None;
    }
    let clauses = split_sentences_preserving_decimals(trimmed);
    for clause in clauses.into_iter().rev() {
        if let Some(committed) = committed_rational_in_clause(clause, false) {
            return Some(committed);
        }
    }
    None
}

pub(super) fn parse_standalone_bools(span: &str) -> Vec<bool> {
    let lower = span.to_ascii_lowercase();
    let lb = lower.as_bytes();
    let mut out = Vec::new();
    for i in 0..lb.len() {
        if i > 0 && is_ident_byte(lb[i - 1]) {
            continue;
        }
        if lb[i..].starts_with(b"true") && (i + 4 >= lb.len() || !is_ident_byte(lb[i + 4])) {
            out.push(true);
        } else if lb[i..].starts_with(b"false")
            && (i + 5 >= lb.len() || !is_ident_byte(lb[i + 5]))
        {
            out.push(false);
        }
    }
    out
}

fn committed_bool_in_clause(clause: &str, pick_first: bool) -> Option<bool> {
    let scope = if pick_first {
        narrow_after_negated_contrast_pivot(clause)
    } else {
        clause
    };
    if is_placeholder_or_empty_tail(scope) {
        return None;
    }
    let stripped_rhs;
    if let Some(rhs) = split_clause_after_last_equals(scope) {
        let rhs_scope = if pick_first {
            narrow_after_negated_contrast_pivot(rhs)
        } else {
            rhs
        };
        if is_placeholder_or_empty_tail(rhs_scope) {
            return None;
        }
        stripped_rhs = strip_inline_parenthetical_groups(rhs_scope);
        let mut rhs_bools = parse_standalone_bools(&stripped_rhs);
        if rhs_bools.is_empty() {
            rhs_bools = parse_standalone_bools(rhs_scope);
        }
        if let Some(&b) = if pick_first {
            rhs_bools.first()
        } else {
            rhs_bools.last()
        } {
            return Some(b);
        }
    }
    let stripped_scope = strip_inline_parenthetical_groups(scope);
    let mut bools = parse_standalone_bools(&stripped_scope);
    if bools.is_empty() {
        bools = parse_standalone_bools(scope);
    }
    if pick_first {
        bools.first().copied()
    } else {
        bools.last().copied()
    }
}

pub(super) fn extract_anchored_bool(text: &str) -> Option<bool> {
    let unwrapped = unwrap_structured_outer_text(text);
    let trimmed = unwrapped.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some((after_cue, is_direct)) = find_conclusion_anchor(trimmed) {
        if is_placeholder_or_empty_tail(after_cue) {
            return None;
        }
        for clause in split_sentences_preserving_decimals(after_cue) {
            if let Some(committed) = committed_bool_in_clause(clause, is_direct) {
                return Some(committed);
            }
        }
        return None;
    }
    for clause in split_sentences_preserving_decimals(trimmed).into_iter().rev() {
        if let Some(committed) = committed_bool_in_clause(clause, false) {
            return Some(committed);
        }
    }
    None
}
