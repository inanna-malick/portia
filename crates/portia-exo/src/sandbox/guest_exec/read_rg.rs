//! Pure-Rust workspace `Read` (1-based line ranges, directory listings, continuation cursors)
//! and `Rg` (`ripgrep --json` excluding `.git`/`.jj`/caches) guest handlers (`ADR-09`).

use super::{
    build_augmented_path, format_numbered_slice, os_error_reply, resolve_existing_in_workspace,
    resolve_tool_binary, split_display_lines,
};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::GuestOpReply;
use crate::types::{FileSpanExcerpt, ReadContinuation, ReadRequest, RgRequest};
use std::path::Path;
use std::process::{Command, Stdio};

const DEFAULT_READ_WINDOW_LINES: usize = 200;
const DEFAULT_RG_MAX_HITS: usize = 50;

pub(super) fn exec_read_op(ws_canon: &Path, req: ReadRequest) -> GuestOpReply {
    let mut excerpts = Vec::with_capacity(req.spans.as_slice().len());
    let mut continuation: Option<ReadContinuation> = None;

    for spec in req.spans.as_slice() {
        let target = match resolve_existing_in_workspace(ws_canon, &spec.path) {
            Ok(p) => p,
            Err(model_err) => return GuestOpReply::ModelError(model_err),
        };
        let meta = match std::fs::metadata(&target) {
            Ok(m) => m,
            Err(err) => {
                return os_error_reply("read_metadata", Some(spec.path.to_string()), &err);
            }
        };

        let lines: Vec<String> = if meta.is_dir() {
            let rd = match std::fs::read_dir(&target) {
                Ok(r) => r,
                Err(err) => return os_error_reply("read_dir", Some(spec.path.to_string()), &err),
            };
            let mut entries = Vec::new();
            for entry_res in rd {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        return os_error_reply("read_dir_entry", Some(spec.path.to_string()), &err);
                    }
                };
                let name = entry.file_name().to_string_lossy().into_owned();
                if matches!(name.as_str(), ".git" | ".jj") {
                    continue;
                }
                let is_dir = entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
                if is_dir {
                    entries.push(format!("{name}/"));
                } else {
                    entries.push(name);
                }
            }
            entries.sort();
            entries
        } else {
            let bytes = match std::fs::read(&target) {
                Ok(b) => b,
                Err(err) => return os_error_reply("read_file", Some(spec.path.to_string()), &err),
            };
            split_display_lines(&bytes)
        };

        let total_lines = lines.len();
        if total_lines == 0 {
            excerpts.push(FileSpanExcerpt {
                path: spec.path.clone(),
                lo: 0,
                hi: 0,
                total_lines: 0,
                numbered_text: String::new(),
            });
            continue;
        }

        let eff_lo = spec.lo.unwrap_or(1).max(1);
        if eff_lo > total_lines {
            excerpts.push(FileSpanExcerpt {
                path: spec.path.clone(),
                lo: eff_lo,
                hi: total_lines,
                total_lines,
                numbered_text: String::new(),
            });
            continue;
        }

        let requested_hi = spec
            .hi
            .unwrap_or_else(|| eff_lo.saturating_add(DEFAULT_READ_WINDOW_LINES - 1));
        let eff_hi = requested_hi.max(eff_lo).min(total_lines);
        let numbered_text = format_numbered_slice(&lines, eff_lo, eff_hi);
        if eff_hi < total_lines && continuation.is_none() {
            continuation = Some(ReadContinuation {
                path: spec.path.clone(),
                next_lo: eff_hi + 1,
                total_lines,
            });
        }
        excerpts.push(FileSpanExcerpt {
            path: spec.path.clone(),
            lo: eff_lo,
            hi: eff_hi,
            total_lines,
            numbered_text,
        });
    }

    GuestOpReply::ReadDone {
        excerpts,
        continuation,
    }
}

pub(super) fn exec_rg_op(ws_canon: &Path, bins_dir: Option<&Path>, req: RgRequest) -> GuestOpReply {
    if let Err(model_err) = resolve_existing_in_workspace(ws_canon, &req.path) {
        return GuestOpReply::ModelError(model_err);
    }

    let rg_bin = resolve_tool_binary("rg", bins_dir);
    let mut cmd = Command::new(&rg_bin);
    cmd.current_dir(ws_canon)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("PATH", build_augmented_path(bins_dir, None))
        .args([
            "--json",
            "--line-number",
            "--color=never",
            "--hidden",
            "--sort=path",
            "-g",
            "!.git/",
            "-g",
            "!.jj/",
            "-g",
            "!.pytest_cache/",
            "-g",
            "!__pycache__/",
            "-g",
            "!.mypy_cache/",
            "-g",
            "!.ruff_cache/",
            "-g",
            "!.exo_*",
            "-g",
            "!*.pyc",
        ]);

    if req.case_insensitive {
        cmd.arg("-i");
    }
    if req.context_lines > 0 {
        cmd.arg("-C").arg(req.context_lines.to_string());
    }
    if let Some(glob) = &req.glob {
        let trimmed = glob.trim();
        if !trimmed.is_empty() {
            cmd.arg("-g").arg(trimmed);
        }
    }
    cmd.arg("-e")
        .arg(&req.pat)
        .arg("--")
        .arg(req.path.as_str());

    let output = match cmd.output() {
        Ok(o) => o,
        Err(err) => return os_error_reply("rg_spawn", Some(rg_bin.display().to_string()), &err),
    };

    let code = output.status.code();
    if code != Some(0) && code != Some(1) {
        let stderr_txt = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return GuestOpReply::ModelError(ModelVisibleToolError::InvalidRegex {
            pattern: req.pat,
            detail: if stderr_txt.is_empty() {
                format!("ripgrep exited with status {code:?}")
            } else {
                stderr_txt
            },
        });
    }

    #[derive(Debug)]
    struct RgMatchRecord {
        formatted: String,
    }

    let stdout_txt = String::from_utf8_lossy(&output.stdout);
    let mut pending_ctx: Vec<String> = Vec::new();
    let mut matches: Vec<RgMatchRecord> = Vec::new();

    for raw_line in stdout_txt.lines() {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_line) else {
            continue;
        };
        let Some(kind) = val.get("type").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let data = &val["data"];
        match kind {
            "begin" => {
                pending_ctx.clear();
            }
            "context" => {
                let path = data["path"]["text"].as_str().unwrap_or("");
                let line_no = data["line_number"].as_u64().unwrap_or(0);
                let line_txt = data["lines"]["text"]
                    .as_str()
                    .unwrap_or("")
                    .trim_end_matches(['\r', '\n']);
                let formatted_ctx = format!("{path}-{line_no}-{line_txt}");
                if let Some(last) = matches.last_mut() {
                    if pending_ctx.is_empty() {
                        last.formatted.push('\n');
                        last.formatted.push_str(&formatted_ctx);
                        continue;
                    }
                }
                pending_ctx.push(formatted_ctx);
            }
            "match" => {
                let path = data["path"]["text"].as_str().unwrap_or("");
                let line_no = data["line_number"].as_u64().unwrap_or(0);
                let line_txt = data["lines"]["text"]
                    .as_str()
                    .unwrap_or("")
                    .trim_end_matches(['\r', '\n']);
                let mut block = String::new();
                for ctx_line in pending_ctx.drain(..) {
                    block.push_str(&ctx_line);
                    block.push('\n');
                }
                block.push_str(&format!("{path}:{line_no}:{line_txt}"));
                matches.push(RgMatchRecord { formatted: block });
            }
            _ => {}
        }
    }

    let total_matches = matches.len();
    let eff_max = if req.max_hits == 0 {
        DEFAULT_RG_MAX_HITS
    } else {
        req.max_hits
    };
    if req.offset >= total_matches {
        return GuestOpReply::RgDone {
            formatted_matches: String::new(),
            match_count: 0,
            next_offset: None,
        };
    }
    let end = req.offset.saturating_add(eff_max).min(total_matches);
    let slice = &matches[req.offset..end];
    let formatted_matches = slice
        .iter()
        .map(|m| m.formatted.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let next_offset = (end < total_matches).then_some(end);

    GuestOpReply::RgDone {
        formatted_matches,
        match_count: slice.len(),
        next_offset,
    }
}
