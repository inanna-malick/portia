//! CRLF-preserving byte-exact staged `Edit` handler with atomic same-directory temp-file
//! write+rename (`ADR-09`).

use super::{
    format_numbered_slice, os_error_reply, resolve_write_target_in_workspace, split_display_lines,
};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::GuestOpReply;
use crate::types::{EditRequest, NonEmptyVec, WorkspaceRelPath};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

fn count_and_replace_bytes(
    haystack: &[u8],
    needle: &[u8],
    replacement: &[u8],
    replace_all: bool,
) -> Result<Option<Vec<u8>>, usize> {
    if needle.is_empty() {
        return Ok(None);
    }
    let mut positions = Vec::new();
    let mut idx = 0usize;
    while idx + needle.len() <= haystack.len() {
        if &haystack[idx..idx + needle.len()] == needle {
            positions.push(idx);
            idx += needle.len();
        } else {
            idx += 1;
        }
    }
    if positions.is_empty() {
        return Ok(None);
    }
    if positions.len() > 1 && !replace_all {
        return Err(positions.len());
    }
    let mut out = Vec::with_capacity(
        haystack
            .len()
            .saturating_add(positions.len().saturating_mul(replacement.len()))
            .saturating_sub(positions.len().saturating_mul(needle.len())),
    );
    let mut cursor = 0usize;
    for pos in positions {
        out.extend_from_slice(&haystack[cursor..pos]);
        out.extend_from_slice(replacement);
        cursor = pos + needle.len();
    }
    out.extend_from_slice(&haystack[cursor..]);
    Ok(Some(out))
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
        first_focus_line: usize,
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
                            return os_error_reply("edit_read", Some(edit.path.to_string()), &err);
                        }
                    };
                    staged.insert(
                        edit.path.clone(),
                        StagedFile {
                            target_path,
                            original_bytes: Some(bytes.clone()),
                            current_bytes: bytes,
                            existing_perms: Some(meta.permissions()),
                            first_focus_line: 1,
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
                            first_focus_line: 1,
                        },
                    );
                }
                Err(err) => {
                    return os_error_reply("edit_stat", Some(edit.path.to_string()), &err);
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
            entry.current_bytes = edit.new.as_bytes().to_vec();
            entry.first_focus_line = 1;
            continue;
        }

        let exact_attempt = count_and_replace_bytes(
            &entry.current_bytes,
            edit.old.as_bytes(),
            edit.new.as_bytes(),
            edit.replace_all,
        );
        match exact_attempt {
            Ok(Some(replaced)) => {
                if let Some(pos) = entry
                    .current_bytes
                    .windows(edit.old.len())
                    .position(|w| w == edit.old.as_bytes())
                {
                    let line_idx = entry.current_bytes[..pos]
                        .iter()
                        .filter(|&&b| b == b'\n')
                        .count()
                        + 1;
                    entry.first_focus_line = line_idx;
                }
                entry.current_bytes = replaced;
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
                        Ok(Some(replaced)) => {
                            if let Some(pos) = entry
                                .current_bytes
                                .windows(crlf_old.len())
                                .position(|w| w == crlf_old.as_bytes())
                            {
                                let line_idx = entry.current_bytes[..pos]
                                    .iter()
                                    .filter(|&&b| b == b'\n')
                                    .count()
                                    + 1;
                                entry.first_focus_line = line_idx;
                            }
                            entry.current_bytes = replaced;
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
            return os_error_reply("edit_mkdir_parent", Some(rel_path.to_string()), &err);
        }
        let mut tmp = match tempfile::NamedTempFile::new_in(parent_dir) {
            Ok(t) => t,
            Err(err) => return os_error_reply("edit_mktemp", Some(rel_path.to_string()), &err),
        };
        if let Some(perms) = &entry.existing_perms {
            if let Err(err) = tmp.as_file().set_permissions(perms.clone()) {
                return os_error_reply("edit_chmod", Some(rel_path.to_string()), &err);
            }
        }
        if let Err(err) = tmp.write_all(&entry.current_bytes) {
            return os_error_reply("edit_write", Some(rel_path.to_string()), &err);
        }
        if let Err(err) = tmp.flush() {
            return os_error_reply("edit_flush", Some(rel_path.to_string()), &err);
        }
        if let Err(persist_err) = tmp.persist(&entry.target_path) {
            return os_error_reply(
                "edit_rename",
                Some(rel_path.to_string()),
                &persist_err.error,
            );
        }

        let lines = split_display_lines(&entry.current_bytes);
        let lo = entry.first_focus_line.saturating_sub(3).max(1);
        let hi = (entry.first_focus_line + 8).min(lines.len().max(1));
        let excerpt = format_numbered_slice(&lines, lo, hi);
        previews.push(format!("=== {rel_path} ===\n{excerpt}"));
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
    GuestOpReply::EditDone {
        touched_paths,
        context_preview: previews.join("\n"),
    }
}
