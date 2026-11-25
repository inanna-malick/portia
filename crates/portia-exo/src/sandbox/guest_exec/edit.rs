//! CRLF-preserving byte-exact staged `Edit` handler returning `±15` fresh numbered post-edit
//! context lines around every applied hunk with atomic same-directory temp-file write+rename
//! (`Spec 01 §1`, `ADR-09`).

use super::{
    format_numbered_slice, resolve_write_target_in_workspace, split_display_lines,
    user_fs_io_error_reply,
};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::GuestOpReply;
use crate::types::{EditRequest, NonEmptyVec, WorkspaceRelPath};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Post-edit numbered context radius returned around every applied hunk (`Spec 01 §1`).
pub const EDIT_CONTEXT_RADIUS_LINES: usize = 15;

struct ReplaceOutcome {
    replaced_bytes: Vec<u8>,
    /// `(start_line, end_line)` (1-based inclusive) of each replacement in `replaced_bytes`.
    new_hunks: Vec<(usize, usize)>,
    /// `(orig_end_line, line_delta)` in the pre-edit buffer for shifting earlier staged hunks.
    shifts: Vec<(usize, isize)>,
}

fn replacement_line_span(start_line: usize, replacement: &[u8]) -> usize {
    if replacement.is_empty() {
        return start_line;
    }
    let trimmed = replacement
        .strip_suffix(b"\r\n")
        .or_else(|| replacement.strip_suffix(b"\n"))
        .unwrap_or(replacement);
    let inner_newlines = trimmed.iter().filter(|&&b| b == b'\n').count();
    start_line.saturating_add(inner_newlines)
}

fn count_and_replace_bytes(
    haystack: &[u8],
    needle: &[u8],
    replacement: &[u8],
    replace_all: bool,
) -> Result<Option<ReplaceOutcome>, usize> {
    if needle.is_empty() {
        return Ok(None);
    }
    let positions: Vec<usize> = match (std::str::from_utf8(haystack), std::str::from_utf8(needle)) {
        (Ok(hay_str), Ok(needle_str)) => hay_str
            .match_indices(needle_str)
            .map(|(idx, _)| idx)
            .collect(),
        _ => haystack
            .windows(needle.len())
            .enumerate()
            .scan(0usize, |next_allowed, (idx, win)| {
                if idx >= *next_allowed && win == needle {
                    *next_allowed = idx + needle.len();
                    Some(Some(idx))
                } else {
                    Some(None)
                }
            })
            .flatten()
            .collect(),
    };
    if positions.is_empty() {
        return Ok(None);
    }
    if positions.len() > 1 && !replace_all {
        return Err(positions.len());
    }

    let old_newlines = needle.iter().filter(|&&b| b == b'\n').count() as isize;
    let new_newlines = replacement.iter().filter(|&&b| b == b'\n').count() as isize;
    let delta_per_hit = new_newlines - old_newlines;

    let mut out = Vec::with_capacity(
        haystack
            .len()
            .saturating_add(positions.len().saturating_mul(replacement.len()))
            .saturating_sub(positions.len().saturating_mul(needle.len())),
    );
    let mut new_hunks = Vec::with_capacity(positions.len());
    let mut shifts = Vec::with_capacity(positions.len());
    let mut cursor = 0usize;
    let mut out_newlines_so_far = 0usize;

    for pos in positions {
        let between = &haystack[cursor..pos];
        out_newlines_so_far += between.iter().filter(|&&b| b == b'\n').count();
        out.extend_from_slice(between);

        let start_line = out_newlines_so_far + 1;
        let end_line = replacement_line_span(start_line, replacement);
        new_hunks.push((start_line, end_line));

        let orig_end_line = haystack[..pos + needle.len()]
            .iter()
            .filter(|&&b| b == b'\n')
            .count()
            + 1;
        shifts.push((orig_end_line, delta_per_hit));

        out_newlines_so_far += replacement.iter().filter(|&&b| b == b'\n').count();
        out.extend_from_slice(replacement);
        cursor = pos + needle.len();
    }
    out.extend_from_slice(&haystack[cursor..]);

    Ok(Some(ReplaceOutcome {
        replaced_bytes: out,
        new_hunks,
        shifts,
    }))
}

fn shift_existing_hunks(existing: &mut [(usize, usize)], shifts: &[(usize, isize)]) {
    for (h_lo, h_hi) in existing.iter_mut() {
        let mut total_delta: isize = 0;
        for &(orig_end_line, delta) in shifts {
            if *h_lo >= orig_end_line {
                total_delta += delta;
            }
        }
        *h_lo = (*h_lo as isize + total_delta).max(1) as usize;
        *h_hi = (*h_hi as isize + total_delta).max(*h_lo as isize) as usize;
    }
}

fn merge_context_windows(
    hunks: &[(usize, usize)],
    total_lines: usize,
    radius: usize,
) -> Vec<(usize, usize)> {
    if total_lines == 0 {
        return Vec::new();
    }
    let mut windows: Vec<(usize, usize)> = if hunks.is_empty() {
        vec![(1, (1 + radius).min(total_lines))]
    } else {
        hunks
            .iter()
            .map(|&(lo, hi)| {
                let eff_lo = lo.saturating_sub(radius).max(1).min(total_lines);
                let eff_hi = hi.max(lo).saturating_add(radius).min(total_lines);
                (eff_lo, eff_hi)
            })
            .collect()
    };
    windows.sort_by_key(|&(lo, hi)| (lo, hi));

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(windows.len());
    for (lo, hi) in windows {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1.saturating_add(1) {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
}

fn convert_lf_to_crlf(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let mut prev_cr = false;
    for ch in input.chars() {
        if ch == '\n' && !prev_cr {
            out.push_str("\r\n");
        } else {
            out.push(ch);
        }
        prev_cr = ch == '\r';
    }
    out
}

pub(super) fn exec_edit_op(ws_canon: &Path, req: EditRequest) -> GuestOpReply {
    struct StagedFile {
        target_path: PathBuf,
        original_bytes: Option<Vec<u8>>,
        current_bytes: Vec<u8>,
        existing_perms: Option<std::fs::Permissions>,
        hunks: Vec<(usize, usize)>,
    }

    let mut staged: BTreeMap<WorkspaceRelPath, StagedFile> = BTreeMap::new();
    let mut touched_order: Vec<WorkspaceRelPath> = Vec::new();

    for edit in req.edits.as_slice() {
        if edit.old == edit.new {
            return GuestOpReply::ModelError(ModelVisibleToolError::NoOpEdit {
                path: edit.path.to_string(),
            });
        }

        if !staged.contains_key(&edit.path) {
            let target_path = match resolve_write_target_in_workspace(ws_canon, &edit.path) {
                Ok(p) => p,
                Err(model_err) => return GuestOpReply::ModelError(model_err),
            };
            match std::fs::metadata(&target_path) {
                Ok(meta) => {
                    if meta.is_dir() {
                        return GuestOpReply::ModelError(ModelVisibleToolError::EditMatchFailed {
                            path: edit.path.to_string(),
                            detail: "target path is a directory, not a regular file".to_string(),
                        });
                    }
                    let bytes = match std::fs::read(&target_path) {
                        Ok(b) => b,
                        Err(err) => {
                            return user_fs_io_error_reply(
                                "edit_read",
                                Some(edit.path.to_string()),
                                &err,
                            );
                        }
                    };
                    staged.insert(
                        edit.path.clone(),
                        StagedFile {
                            target_path,
                            original_bytes: Some(bytes.clone()),
                            current_bytes: bytes,
                            existing_perms: Some(meta.permissions()),
                            hunks: Vec::new(),
                        },
                    );
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    if !edit.old.is_empty() {
                        return GuestOpReply::ModelError(ModelVisibleToolError::PathNotFound {
                            path: edit.path.to_string(),
                        });
                    }
                    staged.insert(
                        edit.path.clone(),
                        StagedFile {
                            target_path,
                            original_bytes: None,
                            current_bytes: Vec::new(),
                            existing_perms: None,
                            hunks: Vec::new(),
                        },
                    );
                }
                Err(err) => {
                    return user_fs_io_error_reply("edit_stat", Some(edit.path.to_string()), &err);
                }
            }
            touched_order.push(edit.path.clone());
        }

        let Some(entry) = staged.get_mut(&edit.path) else {
            return GuestOpReply::OsError {
                op: Cow::Borrowed("edit_stage_lookup"),
                errno: None,
                path: Some(edit.path.to_string()),
                message: "internal staged edit entry missing".to_string(),
            };
        };

        if edit.old.is_empty() {
            if !entry.current_bytes.is_empty() {
                return GuestOpReply::ModelError(ModelVisibleToolError::EditMatchFailed {
                    path: edit.path.to_string(),
                    detail: "empty `old` string is only valid when creating a new or 0-byte file"
                        .to_string(),
                });
            }
            let new_bytes = edit.new.as_bytes().to_vec();
            let end_line = replacement_line_span(1, &new_bytes);
            entry.current_bytes = new_bytes;
            entry.hunks.push((1, end_line));
            continue;
        }

        let exact_attempt = count_and_replace_bytes(
            &entry.current_bytes,
            edit.old.as_bytes(),
            edit.new.as_bytes(),
            edit.replace_all,
        );
        match exact_attempt {
            Ok(Some(outcome)) => {
                shift_existing_hunks(&mut entry.hunks, &outcome.shifts);
                entry.hunks.extend(outcome.new_hunks);
                entry.current_bytes = outcome.replaced_bytes;
            }
            Err(ambiguous_count) => {
                return GuestOpReply::ModelError(ModelVisibleToolError::EditMatchFailed {
                    path: edit.path.to_string(),
                    detail: format!(
                        "ambiguous match: `old` appears {ambiguous_count} times (set replace_all=true to replace all)"
                    ),
                });
            }
            Ok(None) => {
                let file_has_crlf = entry.current_bytes.windows(2).any(|w| w == b"\r\n");
                if file_has_crlf && !edit.old.contains("\r\n") && edit.old.contains('\n') {
                    let crlf_old = convert_lf_to_crlf(&edit.old);
                    let crlf_new = convert_lf_to_crlf(&edit.new);
                    match count_and_replace_bytes(
                        &entry.current_bytes,
                        crlf_old.as_bytes(),
                        crlf_new.as_bytes(),
                        edit.replace_all,
                    ) {
                        Ok(Some(outcome)) => {
                            shift_existing_hunks(&mut entry.hunks, &outcome.shifts);
                            entry.hunks.extend(outcome.new_hunks);
                            entry.current_bytes = outcome.replaced_bytes;
                        }
                        Err(ambiguous_count) => {
                            return GuestOpReply::ModelError(
                                ModelVisibleToolError::EditMatchFailed {
                                    path: edit.path.to_string(),
                                    detail: format!(
                                        "ambiguous CRLF match: `old` appears {ambiguous_count} times (set replace_all=true to replace all)"
                                    ),
                                },
                            );
                        }
                        Ok(None) => {
                            return GuestOpReply::ModelError(
                                ModelVisibleToolError::EditMatchFailed {
                                    path: edit.path.to_string(),
                                    detail: "`old` text not found in file".to_string(),
                                },
                            );
                        }
                    }
                } else {
                    return GuestOpReply::ModelError(ModelVisibleToolError::EditMatchFailed {
                        path: edit.path.to_string(),
                        detail: "`old` text not found in file".to_string(),
                    });
                }
            }
        }
    }

    for (rel_path, entry) in &staged {
        if entry
            .original_bytes
            .as_ref()
            .is_some_and(|orig| orig == &entry.current_bytes)
        {
            return GuestOpReply::ModelError(ModelVisibleToolError::NoOpEdit {
                path: rel_path.to_string(),
            });
        }
    }

    let mut previews = Vec::with_capacity(touched_order.len());
    for rel_path in &touched_order {
        let Some(entry) = staged.get(rel_path) else {
            continue;
        };
        let parent_dir = entry.target_path.parent().unwrap_or(ws_canon);
        if let Err(err) = std::fs::create_dir_all(parent_dir) {
            return user_fs_io_error_reply("edit_mkdir_parent", Some(rel_path.to_string()), &err);
        }
        let mut tmp = match tempfile::NamedTempFile::new_in(parent_dir) {
            Ok(t) => t,
            Err(err) => {
                return user_fs_io_error_reply("edit_mktemp", Some(rel_path.to_string()), &err)
            }
        };
        if let Some(perms) = &entry.existing_perms {
            if let Err(err) = tmp.as_file().set_permissions(perms.clone()) {
                return user_fs_io_error_reply("edit_chmod", Some(rel_path.to_string()), &err);
            }
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let default_perms = std::fs::Permissions::from_mode(0o644);
                if let Err(err) = tmp.as_file().set_permissions(default_perms) {
                    return user_fs_io_error_reply("edit_chmod", Some(rel_path.to_string()), &err);
                }
            }
        }
        if let Err(err) = tmp.write_all(&entry.current_bytes) {
            return user_fs_io_error_reply("edit_write", Some(rel_path.to_string()), &err);
        }
        if let Err(err) = tmp.flush() {
            return user_fs_io_error_reply("edit_flush", Some(rel_path.to_string()), &err);
        }
        if let Err(persist_err) = tmp.persist(&entry.target_path) {
            return user_fs_io_error_reply(
                "edit_rename",
                Some(rel_path.to_string()),
                &persist_err.error,
            );
        }

        let lines = split_display_lines(&entry.current_bytes);
        let windows = merge_context_windows(&entry.hunks, lines.len(), EDIT_CONTEXT_RADIUS_LINES);
        if windows.is_empty() {
            previews.push(format!("=== {rel_path} ===\n(empty file)"));
        } else {
            let formatted_windows: Vec<String> = windows
                .into_iter()
                .map(|(lo, hi)| format_numbered_slice(&lines, lo, hi))
                .collect();
            previews.push(format!(
                "=== {rel_path} ===\n{}",
                formatted_windows.join("\n...\n")
            ));
        }
    }

    let Some((first, rest)) = touched_order.split_first() else {
        return GuestOpReply::OsError {
            op: Cow::Borrowed("edit_empty"),
            errno: None,
            path: None,
            message: "EditRequest contained zero touched paths".to_string(),
        };
    };
    let touched_paths = NonEmptyVec::from_head_tail(first.clone(), rest.iter().cloned());
    let raw_preview = previews.join("\n");
    let context_preview = super::ObservationBudgeter::budget_inline_text(
        &raw_preview,
        super::MAX_OBSERVATION_BYTES.saturating_sub(128),
        super::MAX_SINGLE_READ_LINE_BYTES,
    );
    GuestOpReply::EditDone {
        touched_paths,
        context_preview,
    }
}
