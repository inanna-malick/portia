use super::*;

fn find_next_answer_marker(s: &str) -> Option<usize> {
    match (s.find("The answer is"), s.find("the answer is")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Match `run27_integ.py:49-50` & `eval_integ.py:40-41`:
/// `m = re.findall(r'[Tt]he answer is\s*(.*?)(?:\.\s*$|\.\n|\n|$)', text.split('\n\nQ:')[0]); return m[-1].strip() if m else ''`
fn extract_bbh_answer_before_next_q(before_next_q: &str) -> String {
    const MARKER_LEN: usize = "the answer is".len();
    let mut cursor = 0usize;
    let mut last_match: Option<&str> = None;

    while cursor <= before_next_q.len() {
        let Some(rel_pos) = find_next_answer_marker(&before_next_q[cursor..]) else {
            break;
        };
        let after_marker_idx = cursor + rel_pos + MARKER_LEN;
        let after_marker = &before_next_q[after_marker_idx..];
        let trimmed_ws = after_marker.trim_start();
        let ws_len = after_marker.len() - trimmed_ws.len();
        let rest_start = after_marker_idx + ws_len;
        let rest = &before_next_q[rest_start..];

        let mut matched_end_in_rest = rest.len();
        let mut next_cursor = before_next_q.len() + 1;
        let mut k = 0usize;
        while k < rest.len() {
            let tail = &rest[k..];
            if let Some(after_dot) = tail.strip_prefix('.') {
                if after_dot.chars().all(char::is_whitespace) {
                    matched_end_in_rest = k;
                    next_cursor = before_next_q.len() + 1;
                    break;
                }
                if after_dot.starts_with('\n') {
                    matched_end_in_rest = k;
                    next_cursor = rest_start + k + 2;
                    break;
                }
            }
            if tail.starts_with('\n') {
                matched_end_in_rest = k;
                next_cursor = rest_start + k + 1;
                break;
            }
            let ch = tail.chars().next().expect("non-empty rest tail");
            k += ch.len_utf8();
        }
        last_match = Some(rest[..matched_end_in_rest].trim());
        cursor = next_cursor;
    }

    last_match.unwrap_or("").to_string()
}

fn match_mc_option_letter_a_to_r(s: &str) -> Option<char> {
    let after_open = s.strip_prefix('(').unwrap_or(s);
    let mut chars = after_open.chars();
    let ch = chars.next()?;
    if !ch.is_ascii_uppercase() || ch > 'R' {
        return None;
    }
    let after_letter = &after_open[ch.len_utf8()..];
    let after_close = after_letter.strip_prefix(')').unwrap_or(after_letter);
    if after_close.is_empty() {
        return Some(ch);
    }
    let first_rem = after_close.chars().next()?;
    if first_rem.is_whitespace() && !after_close.contains('\n') {
        Some(ch)
    } else {
        None
    }
}

/// Verbatim port of `run27_integ.py:77-81` `norm(x, task)`:
/// 1. `x = x.strip().strip('.').strip()`
/// 2. `if re.fullmatch(r'\(?[A-R]\)?(\s.*)?', x) and task not in ('word_sorting', 'dyck_languages'): return '(' + letter + ')'`
/// 3. `if task in ('multistep_arithmetic_two', 'object_counting'): m = re.search(r'-?\d+', x); return m.group() if m else x`
/// 4. `return x.lower()`
fn norm_bbh27(raw: &str, task: &str) -> String {
    let x = raw.trim().trim_matches('.').trim();
    if !matches!(task, "word_sorting" | "dyck_languages") {
        if let Some(letter) = match_mc_option_letter_a_to_r(x) {
            return format!("({letter})");
        }
    }
    if matches!(task, "multistep_arithmetic_two" | "object_counting") {
        if let Some(num) = extract_first_integer_substr(x) {
            return num.to_string();
        }
        return x.to_string();
    }
    x.to_lowercase()
}

pub(super) fn score_bbh27_completion(out_txt: &str, gold_raw: &str, task: &str) -> bool {
    if gold_raw.trim().is_empty() {
        return false;
    }
    let no_eos = out_txt.replace("<|endoftext|>", "");
    let before_next_q = no_eos.split("\n\nQ:").next().unwrap_or("");
    let pred = extract_bbh_answer_before_next_q(before_next_q);
    if pred.is_empty() {
        return false;
    }
    norm_bbh27(&pred, task) == norm_bbh27(gold_raw, task)
}

fn extract_first_integer_substr(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let is_start = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if is_start {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            return Some(&s[start..i]);
        }
        i += 1;
    }
    None
}

fn extract_all_compose_numbers_f64(s: &str) -> Vec<f64> {
    let cleaned = s.replace([',', '$'], "");
    let bytes = cleaned.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let is_start = bytes[i].is_ascii_digit()
            || (bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit());
        if is_start {
            let start = i;
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if let Ok(v) = cleaned[start..i].parse::<f64>() {
                if v.is_finite() {
                    out.push(v);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn first_compose_bool_substring_mapped(lower_p: &str) -> Option<&'static str> {
    let bytes = lower_p.as_bytes();
    for i in 0..bytes.len() {
        let tail = &lower_p[i..];
        if tail.starts_with("true") || tail.starts_with("yes") {
            return Some("True");
        }
        if tail.starts_with("false") || tail.starts_with("no") {
            return Some("False");
        }
    }
    None
}

fn last_compose_bool_word_mapped(t: &str) -> Option<&'static str> {
    let is_word = |ch: char| ch.is_alphanumeric() || ch == '_';
    let mut last: Option<&'static str> = None;
    for (byte_idx, _) in t.char_indices() {
        let left_word = t[..byte_idx].chars().next_back().is_some_and(is_word);
        if left_word {
            continue;
        }
        let tail = &t[byte_idx..];
        for (kw, mapped) in [
            ("True", "True"),
            ("False", "False"),
            ("Yes", "True"),
            ("No", "False"),
        ] {
            if let Some(after) = tail.strip_prefix(kw) {
                let right_word = after.chars().next().is_some_and(is_word);
                if !right_word {
                    last = Some(mapped);
                    break;
                }
            }
        }
    }
    last
}

/// Match `eval_integ.py:74-90` `compose_ok(out, item, lenient)` (strict `< 1e-6` on `num`,
/// substring `re.findall(r'true|false|yes|no', p.lower())` on strict `bool`, and `\b(True|False|Yes|No)\b` on lenient `bool`).
pub(super) fn score_compose_completion(
    out_txt: &str,
    gold_raw: &str,
    atype: Option<&str>,
    lenient: bool,
) -> bool {
    let no_eos = out_txt.replace("<|endoftext|>", "");
    let t = no_eos.split("\n\nQ:").next().unwrap_or("");
    let p = extract_bbh_answer_before_next_q(t);
    let gold_trim = gold_raw.trim();

    if atype == Some("num") {
        let Some(&gn) = extract_all_compose_numbers_f64(gold_trim).first() else {
            return false;
        };
        if !p.is_empty() {
            return extract_all_compose_numbers_f64(&p)
                .first()
                .is_some_and(|&pn| (pn - gn).abs() < 1e-6);
        }
        if !lenient {
            return false;
        }
        return extract_all_compose_numbers_f64(t)
            .last()
            .is_some_and(|&pn| (pn - gn).abs() < 1e-6);
    }

    if atype == Some("bool") || (atype.is_none() && matches!(gold_trim, "True" | "False")) {
        if !p.is_empty() {
            let p_lower = p.to_ascii_lowercase();
            return first_compose_bool_substring_mapped(&p_lower) == Some(gold_trim);
        }
        if !lenient {
            return false;
        }
        return last_compose_bool_word_mapped(t) == Some(gold_trim);
    }

    // Legacy synthetic fallback when `atype` is omitted and answer is multiple-choice (`"(B)"`).
    score_bbh27_completion(out_txt, gold_trim, "compose")
}

pub(super) fn extract_called_tool_names_before_next_q(out_txt: &str) -> BTreeSet<String> {
    let no_eos = out_txt.replace("<|endoftext|>", "");
    let t = no_eos.split("\n\nQ:").next().unwrap_or("");
    let mut names = BTreeSet::new();
    let mut rest = t;
    while let Some(pos) = rest.find("<tool_call>") {
        let after = &rest[pos + "<tool_call>".len()..];
        let Some(end_pos) = after.find("</tool_call>") else {
            break;
        };
        let inner = &after[..end_pos];
        let name: String = inner
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            names.insert(name);
        }
        rest = &after[end_pos + "</tool_call>".len()..];
    }
    names
}
