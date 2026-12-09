//! Opt-in `TmlNativeTools` Smart Field Notebook operators:
//! - Lever `1A`: deterministic crash traceback boilerplate trimmer (`trim_crash_traceback_observation`),
//! - Lever `1B`: `1`-moving-watermark batch scroll-to-skeleton decay (`build_read_structural_skeleton`,
//!   `tree_has_unfolded_eligible_read`, and `try_plan_aged_read_batch_decay`).

use super::*;
use crate::automaton::TmlNotebookConfig;
use crate::dom::{Collar4SplicePlan, ContextTree, TurnRecordNode};

const CRASH_TRIM_MIN_TOTAL_LINES: usize = 24;
const CRASH_TRIM_HEAD_LINES: usize = 3;
const CRASH_TRIM_TAIL_LINES: usize = 10;
const CRASH_TRIM_KEEP_TOP_REPO_FRAMES: usize = 3;
const CRASH_TRIM_KEEP_BOTTOM_REPO_FRAMES: usize = 5;
const CRASH_TRIM_FRAME_THRESHOLD: usize = 10;
const SKELETON_LINE_MAX_CHARS: usize = 100;
const AGED_READ_SKELETON_MARKER: &str = "[aged read skeleton:";

const INTERNAL_FRAMEWORK_MARKERS: &[&str] = &[
    "/site-packages/",
    "/dist-packages/",
    "/usr/lib/python",
    "_pytest/",
    "pluggy/",
    "importlib._bootstrap",
    "unittest/case.py",
    "cargo/registry/",
    "/rustc/",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MiddleUnitKind {
    FrameworkFrame,
    WorkspaceFrame,
    Separator,
    OtherLine,
}

#[derive(Debug)]
struct MiddleUnit<'a> {
    kind: MiddleUnitKind,
    lines: Vec<&'a str>,
}

fn is_framework_line(line: &str) -> bool {
    INTERNAL_FRAMEWORK_MARKERS
        .iter()
        .any(|marker| line.contains(marker))
}

fn is_pytest_separator(trimmed: &str) -> bool {
    trimmed.len() >= 5
        && trimmed.contains('_')
        && trimmed.chars().all(|c| c == '_' || c == ' ')
}

fn is_caret_underline(trimmed: &str) -> bool {
    !trimmed.is_empty()
        && trimmed.contains('^')
        && trimmed.chars().all(|c| matches!(c, '^' | '~' | ' '))
}

fn is_python_or_pytest_frame_header(trimmed: &str) -> bool {
    if trimmed.starts_with("File \"") && trimmed.contains(", line ") {
        return true;
    }
    // `pytest` short/long traceback header: `path/to/file.py:42: in func_name`
    if !trimmed.starts_with('>')
        && !trimmed.starts_with("E ")
        && trimmed.contains(": in ")
    {
        if let Some((before_in, _)) = trimmed.split_once(": in ") {
            if let Some((_, line_str)) = before_in.rsplit_once(':') {
                return !line_str.is_empty() && line_str.chars().all(|c| c.is_ascii_digit());
            }
        }
    }
    false
}

fn is_numbered_symbol_line(trimmed: &str) -> bool {
    if let Some((num_part, rest)) = trimmed.split_once(':') {
        !num_part.is_empty()
            && num_part.chars().all(|c| c.is_ascii_digit())
            && rest.starts_with(' ')
    } else {
        false
    }
}

fn is_indented_frame_body_line(raw_line: &str) -> bool {
    let trimmed = raw_line.trim_start();
    (raw_line.starts_with("    ") || raw_line.starts_with('\t'))
        && !trimmed.is_empty()
        && !is_python_or_pytest_frame_header(trimmed)
        && !trimmed.starts_with("at ")
        && !is_pytest_separator(trimmed)
}

fn parse_middle_units<'a>(middle: &[&'a str]) -> Vec<MiddleUnit<'a>> {
    let mut units = Vec::with_capacity(middle.len());
    let mut idx = 0usize;
    while idx < middle.len() {
        let line = middle[idx];
        let trimmed = line.trim_start();

        if is_pytest_separator(trimmed) {
            units.push(MiddleUnit {
                kind: MiddleUnitKind::Separator,
                lines: vec![line],
            });
            idx += 1;
            continue;
        }

        if is_python_or_pytest_frame_header(trimmed) {
            let mut unit_lines = vec![line];
            let mut next_idx = idx + 1;
            if next_idx < middle.len() && is_indented_frame_body_line(middle[next_idx]) {
                unit_lines.push(middle[next_idx]);
                next_idx += 1;
                if next_idx < middle.len() && is_caret_underline(middle[next_idx].trim()) {
                    unit_lines.push(middle[next_idx]);
                    next_idx += 1;
                }
            }
            let kind = if is_framework_line(line) {
                MiddleUnitKind::FrameworkFrame
            } else {
                MiddleUnitKind::WorkspaceFrame
            };
            units.push(MiddleUnit {
                kind,
                lines: unit_lines,
            });
            idx = next_idx;
            continue;
        }

        // Rust backtrace `N: symbol` followed by `at path:line:col`
        if is_numbered_symbol_line(trimmed)
            && idx + 1 < middle.len()
            && middle[idx + 1].trim_start().starts_with("at ")
        {
            let at_line = middle[idx + 1];
            let kind = if is_framework_line(line) || is_framework_line(at_line) {
                MiddleUnitKind::FrameworkFrame
            } else {
                MiddleUnitKind::WorkspaceFrame
            };
            units.push(MiddleUnit {
                kind,
                lines: vec![line, at_line],
            });
            idx += 2;
            continue;
        }

        if trimmed.starts_with("at ") {
            let kind = if is_framework_line(line) {
                MiddleUnitKind::FrameworkFrame
            } else {
                MiddleUnitKind::WorkspaceFrame
            };
            units.push(MiddleUnit {
                kind,
                lines: vec![line],
            });
            idx += 1;
            continue;
        }

        if is_framework_line(line) {
            units.push(MiddleUnit {
                kind: MiddleUnitKind::FrameworkFrame,
                lines: vec![line],
            });
        } else {
            units.push(MiddleUnit {
                kind: MiddleUnitKind::OtherLine,
                lines: vec![line],
            });
        }
        idx += 1;
    }
    units
}

/// Deterministically trim test-runner / internal framework traceback boilerplate from a non-zero
/// `bash` observation while keeping the leading `3` header lines, up to the first `3` and last `5`
/// workspace frame pairs, and the trailing `10` exception/summary lines verbatim.
#[must_use]
pub(crate) fn trim_crash_traceback_observation(raw: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    if lines.len() <= CRASH_TRIM_MIN_TOTAL_LINES
        || lines.len() <= CRASH_TRIM_HEAD_LINES + CRASH_TRIM_TAIL_LINES
    {
        return raw.to_string();
    }

    let head = &lines[..CRASH_TRIM_HEAD_LINES];
    let tail_start = lines.len() - CRASH_TRIM_TAIL_LINES;
    let middle = &lines[CRASH_TRIM_HEAD_LINES..tail_start];
    let tail = &lines[tail_start..];

    let units = parse_middle_units(middle);
    let has_framework = units
        .iter()
        .any(|u| u.kind == MiddleUnitKind::FrameworkFrame);
    let total_frames = units
        .iter()
        .filter(|u| {
            matches!(
                u.kind,
                MiddleUnitKind::FrameworkFrame | MiddleUnitKind::WorkspaceFrame
            )
        })
        .count();

    if !has_framework && total_frames <= CRASH_TRIM_FRAME_THRESHOLD {
        return raw.to_string();
    }

    let ws_indices: Vec<usize> = units
        .iter()
        .enumerate()
        .filter_map(|(i, u)| (u.kind == MiddleUnitKind::WorkspaceFrame).then_some(i))
        .collect();

    let mut keep_unit = vec![false; units.len()];
    for (i, u) in units.iter().enumerate() {
        match u.kind {
            MiddleUnitKind::OtherLine => keep_unit[i] = true,
            MiddleUnitKind::FrameworkFrame | MiddleUnitKind::Separator => keep_unit[i] = false,
            MiddleUnitKind::WorkspaceFrame => {}
        }
    }

    if ws_indices.len()
        <= CRASH_TRIM_KEEP_TOP_REPO_FRAMES + CRASH_TRIM_KEEP_BOTTOM_REPO_FRAMES
    {
        for &wi in &ws_indices {
            keep_unit[wi] = true;
        }
    } else {
        for &wi in &ws_indices[..CRASH_TRIM_KEEP_TOP_REPO_FRAMES] {
            keep_unit[wi] = true;
        }
        for &wi in &ws_indices[ws_indices.len() - CRASH_TRIM_KEEP_BOTTOM_REPO_FRAMES..] {
            keep_unit[wi] = true;
        }
    }

    let mut out_lines: Vec<String> = Vec::with_capacity(lines.len());
    for &hline in head {
        out_lines.push(hline.to_string());
    }

    let mut pending_omitted_lines: Vec<&str> = Vec::new();
    let flush_omitted = |omitted: &mut Vec<&str>, dst: &mut Vec<String>| {
        if omitted.len() >= 2 {
            dst.push(format!(
                "... [{} internal framework / middle lines omitted] ...",
                omitted.len()
            ));
        } else if let Some(&single) = omitted.first() {
            dst.push(single.to_string());
        }
        omitted.clear();
    };

    for (u, &keep) in units.iter().zip(keep_unit.iter()) {
        if keep {
            flush_omitted(&mut pending_omitted_lines, &mut out_lines);
            for &l in &u.lines {
                out_lines.push(l.to_string());
            }
        } else {
            pending_omitted_lines.extend_from_slice(&u.lines);
        }
    }
    flush_omitted(&mut pending_omitted_lines, &mut out_lines);

    for &tline in tail {
        out_lines.push(tline.to_string());
    }

    let mut rendered = out_lines.join("\n");
    if raw.ends_with('\n') {
        rendered.push('\n');
    }
    if rendered.len() < raw.len() && out_lines.len() < lines.len() {
        rendered
    } else {
        raw.to_string()
    }
}

fn parse_exec_read_header(line: &str) -> Option<usize> {
    if !line.starts_with("# ") {
        return None;
    }
    let of_pos = line.find(" (of ")?;
    let prefix = &line[..of_pos];
    let (_, range_part) = prefix.rsplit_once(':')?;
    let (lo_str, hi_str) = range_part.split_once('-')?;
    let lo = lo_str.parse::<usize>().ok()?;
    let _hi = hi_str.parse::<usize>().ok()?;
    Some(lo.max(1))
}

fn truncate_line_clean(s: &str, max_chars: usize) -> String {
    let mut iter = s.chars();
    let head: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_none() {
        return head;
    }
    if max_chars > 3 {
        let prefix: String = head.chars().take(max_chars - 3).collect();
        format!("{prefix}...")
    } else {
        head
    }
}

fn is_structural_landmark_line(trimmed: &str) -> bool {
    if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
        return false;
    }
    if trimmed.starts_with('@')
        || trimmed == "else:"
        || trimmed.starts_with("else:")
        || trimmed == "impl"
        || trimmed.starts_with("impl ")
        || trimmed.starts_with("impl<")
        || trimmed == "except"
        || trimmed.starts_with("except ")
        || trimmed.starts_with("except:")
    {
        return true;
    }

    let mut rest = trimmed;
    loop {
        if let Some(after_pub) = rest.strip_prefix("pub(") {
            if let Some((_, tail)) = after_pub.split_once(')') {
                rest = tail.trim_start();
                continue;
            }
        }
        let stripped = rest
            .strip_prefix("pub ")
            .or_else(|| rest.strip_prefix("export "))
            .or_else(|| rest.strip_prefix("default "))
            .or_else(|| rest.strip_prefix("async "))
            .or_else(|| rest.strip_prefix("const "))
            .or_else(|| rest.strip_prefix("unsafe "));
        match stripped {
            Some(s) => rest = s.trim_start(),
            None => break,
        }
    }

    const KEYWORD_PREFIXES: &[&str] = &[
        "class ",
        "def ",
        "fn ",
        "function ",
        "func ",
        "struct ",
        "enum ",
        "trait ",
        "interface ",
        "mod ",
        "if ",
        "elif ",
        "else if ",
        "match ",
        "case ",
    ];
    KEYWORD_PREFIXES.iter().any(|p| rest.starts_with(p))
}

fn sample_evenly<T: Clone>(items: &[T], max_items: usize) -> Vec<T> {
    if max_items == 0 || items.is_empty() {
        return Vec::new();
    }
    if items.len() <= max_items {
        return items.to_vec();
    }
    if max_items == 1 {
        return vec![items[0].clone()];
    }
    let n = items.len();
    (0..max_items)
        .map(|i| {
            let idx = i * (n - 1) / (max_items - 1);
            items[idx].clone()
        })
        .collect()
}

/// Convert a raw `exec_read` page (`>= min_lines` body lines) into a compact structural landmark
/// skeleton (`<= max_skeleton_lines` `L{line_no}: ...` entries), returning `None` if already
/// decayed or below `min_lines`.
#[must_use]
pub(crate) fn build_read_structural_skeleton(
    obs_wire_text: &str,
    min_lines: usize,
    max_skeleton_lines: usize,
) -> Option<String> {
    if max_skeleton_lines == 0 || obs_wire_text.contains(AGED_READ_SKELETON_MARKER) {
        return None;
    }

    let lines: Vec<&str> = obs_wire_text.lines().collect();
    if lines.is_empty() {
        return None;
    }

    let mut body_start = 0usize;
    let mut start_line = 1usize;
    let mut header_line: Option<&str> = None;
    let mut extra_scope_line: Option<&str> = None;

    if let Some(lo) = parse_exec_read_header(lines[0]) {
        start_line = lo;
        header_line = Some(lines[0]);
        body_start = 1;
        if lines.get(1).is_some_and(|l| l.starts_with("# scope:")) {
            extra_scope_line = Some(lines[1]);
            body_start = 2;
        }
    }

    let mut body_end = lines.len();
    let mut continuation_footer: Option<&str> = None;
    if body_end > body_start
        && lines[body_end - 1].starts_with("[continuation: ")
        && lines[body_end - 1].ends_with(']')
    {
        continuation_footer = Some(lines[body_end - 1]);
        body_end -= 1;
    }
    if body_end > body_start && lines[body_end - 1] == "\\ No newline at end of file" {
        body_end -= 1;
    }

    let body_lines = &lines[body_start..body_end];
    if body_lines.len() < min_lines {
        return None;
    }

    let mut landmarks: Vec<(usize, &str)> = Vec::new();
    for (idx, &raw_line) in body_lines.iter().enumerate() {
        let trimmed = raw_line.trim();
        if is_structural_landmark_line(trimmed) {
            landmarks.push((start_line + idx, trimmed));
        }
    }

    let selected: Vec<(usize, &str)> = if !landmarks.is_empty() {
        sample_evenly(&landmarks, max_skeleton_lines)
    } else {
        let non_empty: Vec<(usize, &str)> = body_lines
            .iter()
            .enumerate()
            .filter_map(|(idx, &raw_line)| {
                let trimmed = raw_line.trim();
                (!trimmed.is_empty()).then_some((start_line + idx, trimmed))
            })
            .collect();
        if non_empty.len() <= 3 {
            sample_evenly(&non_empty, max_skeleton_lines)
        } else {
            let picks = [
                non_empty[0],
                non_empty[non_empty.len() / 2],
                non_empty[non_empty.len() - 1],
            ];
            sample_evenly(&picks, max_skeleton_lines)
        }
    };

    let k = selected.len();
    let mut out_lines = Vec::with_capacity(k + 3);
    match header_line {
        Some(hdr) => {
            out_lines.push(format!("{hdr} [aged read skeleton: {k} landmarks]"));
        }
        None => {
            let hi = start_line + body_lines.len().saturating_sub(1);
            out_lines.push(format!(
                "# read:{start_line}-{hi} (of {}) [aged read skeleton: {k} landmarks]",
                body_lines.len()
            ));
        }
    }
    if let Some(scope_l) = extra_scope_line {
        out_lines.push(scope_l.to_string());
    }
    for (line_no, trimmed) in selected {
        let clipped = truncate_line_clean(trimmed, SKELETON_LINE_MAX_CHARS);
        out_lines.push(format!("L{line_no}: {clipped}"));
    }
    if let Some(footer) = continuation_footer {
        out_lines.push(footer.to_string());
    }

    let mut out = out_lines.join("\n");
    if obs_wire_text.ends_with('\n') && continuation_footer.is_none() {
        out.push('\n');
    }
    if out.len() < obs_wire_text.len() {
        Some(out)
    } else {
        None
    }
}

/// True when `tree` currently contains at least one successful `Read` `TurnRecord` that has not yet
/// been decayed and qualifies for structural skeleton decay (`>= cfg.min_read_lines_for_skeleton`).
#[must_use]
pub(super) fn tree_has_unfolded_eligible_read(
    tree: &ContextTree,
    cfg: &TmlNotebookConfig,
) -> bool {
    if let ContextNode::TurnRecord(ref rec) = tree.label {
        if matches!(rec.call, Some(ExoToolCall::Read(_)))
            && matches!(rec.outcome, ExoToolOutcome::Ok { .. })
            && build_read_structural_skeleton(
                &rec.obs_wire_text,
                cfg.min_read_lines_for_skeleton,
                cfg.max_skeleton_lines,
            )
            .is_some()
        {
            return true;
        }
    }
    tree.children
        .iter()
        .any(|c| tree_has_unfolded_eligible_read(c, cfg))
}

pub(super) struct PlannedAgedReadDecay {
    pub(super) after_tree: ContextTree,
    pub(super) splice_plan: Collar4SplicePlan,
    pub(super) fold_snap: SnapshotId,
}

fn direct_child_token_len(child: &ContextTree) -> usize {
    if !child.children.is_empty() {
        return flatten_token_tape(child).total_tokens;
    }
    match &child.label {
        ContextNode::RootSession => 0,
        ContextNode::Byte0System { tokens, .. }
        | ContextNode::UserGoal { tokens, .. }
        | ContextNode::FoldedSection { tokens, .. }
        | ContextNode::PinnedFileExcerpt { tokens, .. } => tokens.as_slice().len(),
        ContextNode::TurnRecord(rec) => {
            rec.action_tokens.as_slice().len() + rec.obs_tokens.as_slice().len()
        }
    }
}

/// Inspect `before_tree` for `Read` `TurnRecord`s strictly older than `cfg.swa_protect_tokens`;
/// when their raw `obs_tokens` sum `>= cfg.batch_hysteresis_tokens`, rewrite them to `L{line}:`
/// skeletons, append `current_rec` (stamped with `{kv_slot}_watermark_fold_t{turn_id}`), and
/// return the single-pass `Collar4SplicePlan`.
pub(super) fn try_plan_aged_read_batch_decay(
    before_tree: &ContextTree,
    current_rec: &TurnRecordNode,
    kv_slot: &KvSlotId,
    turn_id: TurnId,
    cfg: &TmlNotebookConfig,
    bpe_encoder: &dyn PlainBpeEncoder,
) -> Result<Option<PlannedAgedReadDecay>, HarnessInternalError> {
    let mut trailing_tokens = 0usize;
    let mut candidates: Vec<(usize, String, usize)> = Vec::new();

    for (idx, child) in before_tree.children.iter().enumerate().rev() {
        let child_toks = direct_child_token_len(child);
        if trailing_tokens >= cfg.swa_protect_tokens {
            if let ContextNode::TurnRecord(ref old_rec) = child.label {
                if matches!(old_rec.call, Some(ExoToolCall::Read(_)))
                    && matches!(old_rec.outcome, ExoToolOutcome::Ok { .. })
                {
                    if let Some(skel_text) = build_read_structural_skeleton(
                        &old_rec.obs_wire_text,
                        cfg.min_read_lines_for_skeleton,
                        cfg.max_skeleton_lines,
                    ) {
                        candidates.push((idx, skel_text, old_rec.obs_tokens.as_slice().len()));
                    }
                }
            }
        }
        trailing_tokens = trailing_tokens.saturating_add(child_toks);
    }

    let eligible_obs_tokens: usize = candidates.iter().map(|(_, _, len)| *len).sum();
    if candidates.is_empty() || eligible_obs_tokens < cfg.batch_hysteresis_tokens {
        return Ok(None);
    }

    candidates.reverse();
    let read_name_bpe = encode_plain_internal(bpe_encoder, ExoChannel::Read.as_str())?;
    let mut after_tree = before_tree.clone();
    let mut first_mod_idx: Option<usize> = None;

    for (idx, skel_text, old_obs_len) in candidates {
        let skel_bpe = encode_plain_internal(bpe_encoder, &skel_text)?;
        let skel_obs_tokens = FramedWireTokens::frame_named_tool_obs(&read_name_bpe, &skel_bpe);
        if skel_obs_tokens.as_slice().len() < old_obs_len {
            if let Some(RoseTree {
                label: ContextNode::TurnRecord(ref mut target_rec),
                ..
            }) = after_tree.children.get_mut(idx)
            {
                target_rec.obs_wire_text = skel_text;
                target_rec.obs_tokens = skel_obs_tokens;
                first_mod_idx = Some(first_mod_idx.map_or(idx, |f| f.min(idx)));
            }
        }
    }

    let Some(first_mod) = first_mod_idx else {
        return Ok(None);
    };

    for (idx, child) in after_tree.children.iter_mut().enumerate().skip(first_mod) {
        let preserve_pre_turn = idx == first_mod;
        crate::dom::snapshot_cursor::invalidate_node_snapshots(&mut child.label, preserve_pre_turn);
    }

    let fold_snap = SnapshotId::new(format!("{kv_slot}_watermark_fold_t{}", turn_id.0));
    let mut before_with_rec = before_tree.clone();
    before_with_rec.children.push(RoseTree {
        label: ContextNode::TurnRecord(Box::new(current_rec.clone())),
        children: Vec::new(),
    });

    let mut tail_rec = current_rec.clone();
    tail_rec.pre_turn_snapshot = None;
    tail_rec.post_turn_snapshot = Some(fold_snap.clone());
    after_tree.children.push(RoseTree {
        label: ContextNode::TurnRecord(Box::new(tail_rec)),
        children: Vec::new(),
    });

    let Ok(splice_plan) = super::super::cold_replay::plan_fold_splice(&before_with_rec, &after_tree)
    else {
        return Ok(None);
    };

    Ok(Some(PlannedAgedReadDecay {
        after_tree,
        splice_plan,
        fold_snap,
    }))
}
