//! Pure-Rust workspace `Read` (1-based line ranges, directory listings, continuation cursors)
//! and `Rg` (`ripgrep --json` excluding `.git`/`.jj`/caches) guest handlers (`ADR-09`).

use super::run_cmd::{exec_run_command_op, ActiveRunRegistry};
use super::{resolve_existing_in_workspace_with_repo, user_fs_io_error_reply};
use crate::error::ModelVisibleToolError;
use crate::sandbox::guest_protocol::GuestOpReply;
use crate::types::{FileSpanExcerpt, ReadContinuation, ReadRequest, RgRequest};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::{Arc, Mutex};

const DEFAULT_READ_WINDOW_LINES: usize = 200;
/// Hard per-observation payload cap (`32 KiB`, `~8k` BPE tokens max per tool turn).
pub const MAX_READ_TOTAL_PAYLOAD_BYTES: usize = 32 * 1024;
/// Unified single-observation ceiling shared across `Read`, `Rg`, `Edit`, `Bash`, `Python`, and mailbox envelopes.
pub const MAX_OBSERVATION_BYTES: usize = MAX_READ_TOTAL_PAYLOAD_BYTES;
/// Hard per-line width cap (`4 KiB`, truncating minified single-line JS/JSON bundles cleanly).
pub const MAX_SINGLE_READ_LINE_BYTES: usize = 4 * 1024;
const READ_WRAPPER_RESERVE_BYTES: usize = 256;
const MIN_SPAN_BUDGET_BYTES: usize = 256;
const DEFAULT_RG_MAX_HITS: usize = 50;
const DEFAULT_RG_TIMEOUT_MS: u64 = 30_000;

pub(crate) fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn format_bounded_numbered_slice<S: AsRef<str>>(
    lines: &[S],
    eff_lo: usize,
    requested_hi: usize,
    byte_budget: usize,
) -> (usize, String) {
    let mut out = String::new();
    let mut actual_hi = eff_lo;
    for line_no in eff_lo..=requested_hi {
        let raw = lines[line_no - 1].as_ref();
        let prefix = format!("{line_no:>6}\t");
        let sep = if out.is_empty() { "" } else { "\n" };
        let needed_unclipped = sep.len() + prefix.len() + raw.len();
        if raw.len() <= MAX_SINGLE_READ_LINE_BYTES && out.len() + needed_unclipped <= byte_budget {
            out.push_str(sep);
            out.push_str(&prefix);
            out.push_str(raw);
            actual_hi = line_no;
        } else if out.is_empty() {
            let max_line = MAX_SINGLE_READ_LINE_BYTES
                .min(byte_budget.saturating_sub(prefix.len() + 64))
                .max(64);
            let clipped = truncate_utf8_prefix(raw, max_line);
            out.push_str(&prefix);
            out.push_str(clipped);
            out.push_str(&format!(
                "...[line truncated at {} of {} bytes]",
                clipped.len(),
                raw.len()
            ));
            actual_hi = line_no;
            break;
        } else {
            break;
        }
    }
    (actual_hi, out)
}

fn decode_base64_standard(encoded: &str) -> Option<Vec<u8>> {
    let mut vals = Vec::with_capacity(encoded.len());
    for b in encoded.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        vals.push(v);
    }
    let mut out = Vec::with_capacity((vals.len() * 3) / 4);
    let mut chunks = vals.chunks_exact(4);
    for c in &mut chunks {
        out.push((c[0] << 2) | (c[1] >> 4));
        out.push((c[1] << 4) | (c[2] >> 2));
        out.push((c[2] << 6) | c[3]);
    }
    let rem = chunks.remainder();
    match rem.len() {
        0 => {}
        2 => {
            out.push((rem[0] << 2) | (rem[1] >> 4));
        }
        3 => {
            out.push((rem[0] << 2) | (rem[1] >> 4));
            out.push((rem[1] << 4) | (rem[2] >> 2));
        }
        _ => return None,
    }
    Some(out)
}

fn extract_rg_arbitrary_text(field: &serde_json::Value) -> Cow<'_, str> {
    if let Some(s) = field.get("text").and_then(serde_json::Value::as_str) {
        return Cow::Borrowed(s);
    }
    if let Some(b64) = field.get("bytes").and_then(serde_json::Value::as_str) {
        if let Some(raw) = decode_base64_standard(b64) {
            return Cow::Owned(String::from_utf8_lossy(&raw).into_owned());
        }
    }
    Cow::Borrowed("")
}

/// Stream `[eff_lo..=requested_hi]` from `target` in `O(window_bytes)` RAM (`64 KiB` `BufReader`
/// + `8 KiB` per-line head cap), counting exact `total_lines` without slurping multi-GiB files.
fn stream_file_numbered_window(
    target: &Path,
    eff_lo: usize,
    requested_hi: usize,
    byte_budget: usize,
) -> std::io::Result<(usize, usize, String)> {
    let file = std::fs::File::open(target)?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);

    let first_peek = reader.fill_buf()?;
    if first_peek.is_empty() {
        return Ok((0, 0, String::new()));
    }

    let line_capture_cap = MAX_SINGLE_READ_LINE_BYTES.saturating_mul(2);
    let mut line_head: Vec<u8> = Vec::with_capacity(256);
    let mut out = String::new();
    let mut actual_hi = eff_lo;
    let mut window_closed = byte_budget < MIN_SPAN_BUDGET_BYTES;
    let mut line_no = 0usize;
    let mut last_line_ended_with_nl = false;

    while !window_closed || line_no < eff_lo {
        let peek = reader.fill_buf()?;
        if peek.is_empty() {
            break;
        }
        line_no += 1;
        let capture_this_line = line_no >= eff_lo && line_no <= requested_hi && !window_closed;
        line_head.clear();
        let mut raw_line_bytes = 0usize;
        let mut prev_byte: Option<u8> = None;
        let mut ended_with_nl = false;

        loop {
            let buf = reader.fill_buf()?;
            if buf.is_empty() {
                break;
            }
            if let Some(nl_pos) = buf.iter().position(|&b| b == b'\n') {
                let slice = &buf[..nl_pos];
                if capture_this_line && line_head.len() < line_capture_cap {
                    let room = line_capture_cap - line_head.len();
                    line_head.extend_from_slice(&slice[..slice.len().min(room)]);
                }
                if let Some(&last_b) = slice.last() {
                    prev_byte = Some(last_b);
                }
                raw_line_bytes = raw_line_bytes.saturating_add(slice.len());
                reader.consume(nl_pos + 1);
                ended_with_nl = true;
                break;
            }
            if capture_this_line && line_head.len() < line_capture_cap {
                let room = line_capture_cap - line_head.len();
                line_head.extend_from_slice(&buf[..buf.len().min(room)]);
            }
            prev_byte = buf.last().copied();
            raw_line_bytes = raw_line_bytes.saturating_add(buf.len());
            let len = buf.len();
            reader.consume(len);
        }

        last_line_ended_with_nl = ended_with_nl;
        if prev_byte == Some(b'\r') {
            raw_line_bytes = raw_line_bytes.saturating_sub(1);
            if line_head.len() > raw_line_bytes {
                line_head.truncate(raw_line_bytes);
            }
        }

        if capture_this_line {
            let prefix = format!("{line_no:>6}\t");
            let sep = if out.is_empty() { "" } else { "\n" };
            let head_lossy = String::from_utf8_lossy(&line_head);
            let is_untruncated = raw_line_bytes <= line_head.len()
                && head_lossy.len() <= MAX_SINGLE_READ_LINE_BYTES;
            let reported_total_len = if raw_line_bytes > line_head.len() {
                raw_line_bytes
            } else {
                head_lossy.len()
            };

            if is_untruncated && out.len() + sep.len() + prefix.len() + head_lossy.len() <= byte_budget
            {
                out.push_str(sep);
                out.push_str(&prefix);
                out.push_str(&head_lossy);
                actual_hi = line_no;
                if line_no >= requested_hi {
                    window_closed = true;
                }
            } else if out.is_empty() {
                let max_line = MAX_SINGLE_READ_LINE_BYTES
                    .min(byte_budget.saturating_sub(prefix.len() + 64))
                    .max(64);
                let clipped = truncate_utf8_prefix(&head_lossy, max_line);
                out.push_str(&prefix);
                out.push_str(clipped);
                out.push_str(&format!(
                    "...[line truncated at {} of {} bytes]",
                    clipped.len(),
                    reported_total_len
                ));
                actual_hi = line_no;
                window_closed = true;
            } else {
                window_closed = true;
            }
        } else if line_no >= requested_hi {
            window_closed = true;
        }

        if !ended_with_nl {
            break;
        }
    }

    // Zero-allocation tail scan to count remaining lines past `actual_hi` / `requested_hi`.
    if last_line_ended_with_nl {
        let mut saw_tail_bytes = false;
        let mut tail_newlines = 0usize;
        let mut tail_ended_with_nl = false;
        loop {
            let buf = reader.fill_buf()?;
            if buf.is_empty() {
                break;
            }
            saw_tail_bytes = true;
            tail_newlines = tail_newlines.saturating_add(buf.iter().filter(|&&b| b == b'\n').count());
            tail_ended_with_nl = buf.last() == Some(&b'\n');
            let len = buf.len();
            reader.consume(len);
        }
        if saw_tail_bytes {
            line_no = line_no
                .saturating_add(tail_newlines)
                .saturating_add(usize::from(!tail_ended_with_nl));
        }
    }

    Ok((line_no, actual_hi, out))
}

pub(super) fn exec_read_op(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    req: ReadRequest,
) -> GuestOpReply {
    let mut excerpts = Vec::with_capacity(req.spans.as_slice().len());
    let mut continuation: Option<ReadContinuation> = None;
    let effective_total_cap = MAX_READ_TOTAL_PAYLOAD_BYTES.saturating_sub(READ_WRAPPER_RESERVE_BYTES);
    let mut total_payload_bytes = 0usize;

    for spec in req.spans.as_slice() {
        let target =
            match resolve_existing_in_workspace_with_repo(ws_canon, primary_repo_canon, &spec.path)
            {
                Ok(p) => p,
                Err(model_err) => return GuestOpReply::ModelError(model_err),
            };
        let meta = match std::fs::metadata(&target) {
            Ok(m) => m,
            Err(err) => {
                return user_fs_io_error_reply("read_metadata", Some(spec.path.to_string()), &err);
            }
        };
        let header_cost = 64usize.saturating_add(spec.path.as_str().len());

        if meta.is_dir() {
            let rd = match std::fs::read_dir(&target) {
                Ok(r) => r,
                Err(err) => {
                    return user_fs_io_error_reply("read_dir", Some(spec.path.to_string()), &err)
                }
            };
            let mut entries = Vec::new();
            for entry_res in rd {
                let entry = match entry_res {
                    Ok(e) => e,
                    Err(err) => {
                        return user_fs_io_error_reply(
                            "read_dir_entry",
                            Some(spec.path.to_string()),
                            &err,
                        );
                    }
                };
                let name = entry.file_name().to_string_lossy().into_owned();
                if matches!(name.as_str(), ".git" | ".jj" | ".exo_workspaces") {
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
            let total_lines = entries.len();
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
            let target_hi = requested_hi.max(eff_lo).min(total_lines);
            let remaining_budget = effective_total_cap
                .saturating_sub(total_payload_bytes)
                .saturating_sub(header_cost);
            if remaining_budget < MIN_SPAN_BUDGET_BYTES {
                if continuation.is_none() {
                    continuation = Some(ReadContinuation {
                        path: spec.path.clone(),
                        next_lo: eff_lo,
                        total_lines,
                    });
                }
                break;
            }
            let (eff_hi, numbered_text) =
                format_bounded_numbered_slice(&entries, eff_lo, target_hi, remaining_budget);
            total_payload_bytes = total_payload_bytes
                .saturating_add(header_cost)
                .saturating_add(numbered_text.len());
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
        } else {
            let eff_lo = spec.lo.unwrap_or(1).max(1);
            let requested_hi = spec
                .hi
                .unwrap_or_else(|| eff_lo.saturating_add(DEFAULT_READ_WINDOW_LINES - 1))
                .max(eff_lo);
            let remaining_budget = effective_total_cap
                .saturating_sub(total_payload_bytes)
                .saturating_sub(header_cost);

            let (total_lines, eff_hi, numbered_text) = match stream_file_numbered_window(
                &target,
                eff_lo,
                requested_hi,
                remaining_budget,
            ) {
                Ok(triple) => triple,
                Err(err) => {
                    return user_fs_io_error_reply("read_file", Some(spec.path.to_string()), &err);
                }
            };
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
            if remaining_budget < MIN_SPAN_BUDGET_BYTES {
                if continuation.is_none() {
                    continuation = Some(ReadContinuation {
                        path: spec.path.clone(),
                        next_lo: eff_lo,
                        total_lines,
                    });
                }
                break;
            }
            let clamped_hi = eff_hi.min(total_lines);
            total_payload_bytes = total_payload_bytes
                .saturating_add(header_cost)
                .saturating_add(numbered_text.len());
            if clamped_hi < total_lines && continuation.is_none() {
                continuation = Some(ReadContinuation {
                    path: spec.path.clone(),
                    next_lo: clamped_hi + 1,
                    total_lines,
                });
            }
            excerpts.push(FileSpanExcerpt {
                path: spec.path.clone(),
                lo: eff_lo,
                hi: clamped_hi,
                total_lines,
                numbered_text,
            });
        }
    }

    GuestOpReply::ReadDone {
        excerpts,
        continuation,
    }
}

pub(super) fn exec_rg_op(
    ws_canon: &Path,
    primary_repo_canon: Option<&Path>,
    bins_dir: Option<&Path>,
    seq: Option<u64>,
    registry: Option<&Arc<Mutex<ActiveRunRegistry>>>,
    req: RgRequest,
) -> GuestOpReply {
    let resolved_target =
        match resolve_existing_in_workspace_with_repo(ws_canon, primary_repo_canon, &req.path) {
            Ok(p) => p,
            Err(model_err) => return GuestOpReply::ModelError(model_err),
        };

    let mut rg_args: Vec<String> = [
        "--json",
        "--line-number",
        "--color=never",
        "--hidden",
        "-M",
        "2048",
        "--max-columns-preview",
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
        "!.hypothesis/",
        "-g",
        "!*.egg-info/",
        "-g",
        "!.tox/",
        "-g",
        "!.nox/",
        "-g",
        "!htmlcov/",
        "-g",
        "!.gocache/",
        "-g",
        "!.vulture-cache/",
        "-g",
        "!.vitest/",
        "-g",
        "!.turbo/",
        "-g",
        "!.next/",
        "-g",
        "!.nuxt/",
        "-g",
        "!.cache/",
        "-g",
        "!*.pyc",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    let scope_str = req.path.as_str();
    let targets_heavy_dir = [
        "node_modules",
        "target",
        "dist",
        "build",
        ".venv",
        "venv",
        "vendor",
        "Cargo.lock",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "poetry.lock",
        "uv.lock",
        "go.sum",
    ]
    .iter()
    .any(|pfx| scope_str == *pfx || scope_str.starts_with(&format!("{pfx}/")));

    if !targets_heavy_dir {
        for excl in [
            "!node_modules/",
            "!**/node_modules/",
            "!/target/",
            "!/dist/",
            "!/build/",
            "!.venv/",
            "!venv/",
            "!vendor/",
            "!package-lock.json",
            "!pnpm-lock.yaml",
            "!yarn.lock",
            "!Cargo.lock",
            "!poetry.lock",
            "!uv.lock",
            "!go.sum",
        ] {
            rg_args.push("-g".to_string());
            rg_args.push(excl.to_string());
        }
    }

    if !scope_str.starts_with(".exo_spill") {
        rg_args.push("-g".to_string());
        rg_args.push("!.exo_*".to_string());
    }

    if req.case_insensitive {
        rg_args.push("-i".to_string());
    }
    if req.context_lines > 0 {
        rg_args.push("-C".to_string());
        rg_args.push(req.context_lines.to_string());
    }
    if let Some(glob) = &req.glob {
        let trimmed = glob.trim();
        if !trimmed.is_empty() {
            rg_args.push("-g".to_string());
            rg_args.push(trimmed.to_string());
        }
    }
    rg_args.push("-e".to_string());
    rg_args.push(req.pat.clone());
    rg_args.push("--".to_string());
    let search_arg = if resolved_target.starts_with(ws_canon) {
        req.path.as_str().to_string()
    } else {
        resolved_target.display().to_string()
    };
    rg_args.push(search_arg);

    let run_reply = exec_run_command_op(
        ws_canon,
        primary_repo_canon,
        bins_dir,
        seq,
        registry,
        "rg".to_string(),
        rg_args,
        ".".to_string(),
        BTreeMap::new(),
        DEFAULT_RG_TIMEOUT_MS,
        0,
    );

    let exec_out = match run_reply {
        GuestOpReply::CommandDone(o) => o,
        GuestOpReply::OsError {
            errno,
            path,
            message,
            ..
        } => {
            return GuestOpReply::OsError {
                op: Cow::Borrowed("rg_spawn"),
                errno,
                path,
                message,
            };
        }
        other @ (GuestOpReply::Handshaken { .. }
        | GuestOpReply::EchoFrame { .. }
        | GuestOpReply::ReadDone { .. }
        | GuestOpReply::RgDone { .. }
        | GuestOpReply::EditDone { .. }
        | GuestOpReply::PythonDone(_)
        | GuestOpReply::DirModesCaptured { .. }
        | GuestOpReply::DirModesRestored
        | GuestOpReply::Cancelled { .. }
        | GuestOpReply::ShuttingDown
        | GuestOpReply::ModelError(_)) => return other,
    };

    if exec_out.timed_out {
        return GuestOpReply::ModelError(ModelVisibleToolError::CommandTimedOut {
            timeout_ms: DEFAULT_RG_TIMEOUT_MS,
        });
    }

    let code = exec_out.exit_code;
    if code != Some(0) && code != Some(1) {
        let stderr_txt = exec_out.stderr.trim().to_string();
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

    let clip_rg_line = |raw: &str| -> String {
        if raw.len() <= MAX_SINGLE_READ_LINE_BYTES {
            raw.to_string()
        } else {
            let clipped = truncate_utf8_prefix(raw, MAX_SINGLE_READ_LINE_BYTES);
            format!(
                "{clipped}...[line truncated at {} of {} bytes]",
                clipped.len(),
                raw.len()
            )
        }
    };

    let stdout_txt = exec_out.stdout.as_str();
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
                let path = extract_rg_arbitrary_text(&data["path"]);
                let line_no = data["line_number"].as_u64().unwrap_or(0);
                let line_raw = extract_rg_arbitrary_text(&data["lines"]);
                let line_txt = clip_rg_line(line_raw.trim_end_matches(['\r', '\n']));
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
                let path = extract_rg_arbitrary_text(&data["path"]);
                let line_no = data["line_number"].as_u64().unwrap_or(0);
                let line_raw = extract_rg_arbitrary_text(&data["lines"]);
                let line_txt = clip_rg_line(line_raw.trim_end_matches(['\r', '\n']));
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
    let max_end = req.offset.saturating_add(eff_max).min(total_matches);
    let rg_byte_budget = MAX_READ_TOTAL_PAYLOAD_BYTES.saturating_sub(READ_WRAPPER_RESERVE_BYTES);
    let mut formatted_matches = String::new();
    let mut actual_end = req.offset;
    for m in &matches[req.offset..max_end] {
        let sep = if formatted_matches.is_empty() { "" } else { "\n" };
        if formatted_matches.len() + sep.len() + m.formatted.len() <= rg_byte_budget {
            formatted_matches.push_str(sep);
            formatted_matches.push_str(&m.formatted);
            actual_end += 1;
        } else if formatted_matches.is_empty() {
            let clipped = truncate_utf8_prefix(&m.formatted, rg_byte_budget.saturating_sub(64));
            formatted_matches.push_str(clipped);
            formatted_matches.push_str("\n...[rg match context truncated at 32 KiB]");
            actual_end += 1;
            break;
        } else {
            break;
        }
    }
    let next_offset = (actual_end < total_matches).then_some(actual_end);

    GuestOpReply::RgDone {
        formatted_matches,
        match_count: actual_end.saturating_sub(req.offset),
        next_offset,
    }
}
