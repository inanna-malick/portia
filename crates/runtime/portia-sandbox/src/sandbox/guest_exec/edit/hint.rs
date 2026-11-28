use std::collections::VecDeque;

const MAX_LINE_OPS: usize = 200_000;
const MAX_SNIPPET_CHARS: usize = 400;

/// Sorted character bigrams give near-miss lines partial credit without a quadratic diff.
fn fingerprint(line: &str) -> Vec<(char, char)> {
    let chars = line.split_whitespace().flat_map(str::chars).take(400);
    let mut pairs: Vec<_> = std::iter::once('\0')
        .chain(chars.clone())
        .zip(chars.chain(['\0']))
        .collect();
    pairs.sort_unstable();
    pairs
}

fn similarity(left: &[(char, char)], right: &[(char, char)]) -> usize {
    use std::cmp::Ordering;
    let (mut lhs, mut rhs, mut overlap) = (0, 0, 0);
    while lhs < left.len() && rhs < right.len() {
        match left[lhs].cmp(&right[rhs]) {
            Ordering::Less => lhs += 1,
            Ordering::Greater => rhs += 1,
            Ordering::Equal => {
                overlap += 1;
                lhs += 1;
                rhs += 1;
            }
        }
    }
    2000 * overlap / (left.len() + right.len())
}

pub(super) fn not_found(file: &[u8], old: &str) -> String {
    let mut detail = "`old` text not found in file".to_owned();
    let Ok(source) = std::str::from_utf8(file) else {
        return detail;
    };
    let lines: Vec<_> = source
        .split_inclusive('\n')
        .take(MAX_LINE_OPS / 2 + 1)
        .collect();
    if lines.is_empty() || lines.len() > MAX_LINE_OPS / 2 {
        return detail;
    }
    let hunk: Vec<_> = old.split_inclusive('\n').take(lines.len() + 1).collect();
    if hunk.len() > lines.len() {
        return detail;
    }
    let windows = lines.len() + 1 - hunk.len();
    let setup_ops = 2 * lines.len() + 3 * hunk.len();
    if hunk.is_empty() || hunk.len() > MAX_LINE_OPS.saturating_sub(setup_ops) / windows {
        return detail;
    }
    let search: Vec<_> = hunk.iter().map(|line| fingerprint(line)).collect();
    let mut window = VecDeque::with_capacity(search.len());
    let mut best = None;
    for (idx, line) in lines.iter().enumerate() {
        window.push_back(fingerprint(line));
        if window.len() == search.len() {
            let score: usize = search
                .iter()
                .zip(&window)
                .map(|(left, right)| similarity(left, right))
                .sum();
            if best.is_none_or(|(prev, _)| score > prev) {
                best = Some((score, idx + 1 - window.len()));
            }
            window.pop_front();
        }
    }
    if let Some((_, anchor)) = best {
        let mismatch = hunk
            .iter()
            .zip(&lines[anchor..])
            .position(|(wanted, actual)| wanted != actual)
            .unwrap_or(0);
        let width = search.len().clamp(3, 8).min(lines.len());
        let start = if search.len() > width {
            anchor + mismatch.saturating_sub(width / 2).min(search.len() - width)
        } else {
            anchor.saturating_sub((width - search.len()) / 2).min(lines.len() - width)
        };
        let snippet = centered_snippet(
            &lines[start..start + width],
            anchor + mismatch - start,
            hunk[mismatch],
        );
        detail.push_str(&format!(
            "; closest span lines {}-{}\n{snippet}",
            start + 1,
            start + width
        ));
    }
    detail
}

fn line_parts(line: &str) -> (&str, &'static str) {
    if let Some(body) = line.strip_suffix("\r\n") {
        (body, "CRLF")
    } else if let Some(body) = line.strip_suffix('\n') {
        (body, "LF")
    } else {
        (line, "EOF")
    }
}

fn centered_snippet(lines: &[&str], key: usize, wanted: &str) -> String {
    let actual = lines[key];
    let common: usize = actual
        .chars()
        .zip(wanted.chars())
        .take_while(|(left, right)| left == right)
        .map(|(ch, _)| ch.len_utf8())
        .sum();
    let (actual_body, actual_end) = line_parts(actual);
    let (wanted_body, wanted_end) = line_parts(wanted);
    let ending = if actual_body == wanted_body && actual_end != wanted_end {
        if actual_end == "EOF" {
            format!("\n[no newline at EOF] [expected {wanted_end}]")
        } else {
            format!("[found {actual_end}; expected {wanted_end}]\n")
        }
    } else {
        String::new()
    };
    let before: Vec<_> = lines[..key]
        .iter()
        .copied()
        .chain([&actual[..common]])
        .rev()
        .flat_map(|line| line.chars().rev())
        .take(MAX_SNIPPET_CHARS + 1)
        .collect();
    let after: Vec<_> = [&actual[common..], &ending]
        .into_iter()
        .chain(lines[key + 1..].iter().copied())
        .flat_map(str::chars)
        .take(MAX_SNIPPET_CHARS + 1)
        .collect();
    let left = before
        .len()
        .min(MAX_SNIPPET_CHARS - after.len().min(MAX_SNIPPET_CHARS / 2));
    let right = MAX_SNIPPET_CHARS - left;
    let mut result = String::new();
    if before.len() > left {
        result.push('…');
    }
    result.extend(
        before[..left - usize::from(before.len() > left)]
            .iter()
            .rev(),
    );
    result.extend(
        &after[..after
            .len()
            .min(right.saturating_sub(usize::from(after.len() > right)))],
    );
    if after.len() > right {
        result.push('…');
    }
    result
}
