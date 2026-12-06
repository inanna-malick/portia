use super::{MAX_OBSERVATION_BYTES, READ_SCOPE_HEADER_PREFIX};
use crate::error::GuestToolError;
use crate::types::{FileSpanExcerpt, ReadContinuation, ReadRequest};

pub(super) fn escape_name(name: &str) -> String {
    let mut escaped = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_control() || ch == '\\' {
            escaped.extend(ch.escape_debug());
        } else {
            escaped.push(ch);
        }
    }
    escaped
}

fn header(path: &str, excerpt: &FileSpanExcerpt, hi: usize) -> String {
    let encoding = if excerpt.first_lossy_line.is_some_and(|line| line <= hi) {
        " [lossy UTF-8: invalid bytes replaced]"
    } else {
        ""
    };
    format!(
        "# {path}:{}-{hi} (of {}){encoding}",
        excerpt.lo, excerpt.total_lines
    )
}

fn footer(path: &str, next: usize, total: usize) -> String {
    format!("[continuation: path={path} next_lo={next} total_lines={total}]")
}

fn finish(mut body: String, cursor: &str) -> String {
    if !cursor.is_empty() {
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str(cursor);
    }
    body
}

pub(crate) fn render_read_page(
    request: &ReadRequest,
    excerpts: &[FileSpanExcerpt],
    continuation: Option<&ReadContinuation>,
) -> Result<String, GuestToolError> {
    let cursor = continuation.map_or_else(String::new, |cont| {
        footer(
            &escape_name(cont.path.as_str()),
            cont.next_lo,
            cont.total_lines,
        )
    });
    let mut body = String::new();
    let mut starts = Vec::with_capacity(excerpts.len());
    let mut scopes = Vec::new();
    for ex in excerpts {
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        starts.push(body.len());
        body.push_str(&header(&escape_name(ex.path.as_str()), ex, ex.hi));
        if let Some(scope) = &ex.scope_breadcrumb {
            scopes.push((body.len(), scope));
        }
        body.push('\n');
        body.push_str(&ex.raw_text());
        if ex.no_final_newline {
            body.push_str("\n\\ No newline at end of file");
        }
    }
    let base_len = body.len()
        + cursor.len()
        + usize::from(!body.is_empty() && !body.ends_with('\n') && !cursor.is_empty());
    if base_len <= MAX_OBSERVATION_BYTES {
        let scope_cost: usize = scopes
            .iter()
            .map(|(_, scope)| READ_SCOPE_HEADER_PREFIX.len() + scope.len())
            .sum();
        if scope_cost <= MAX_OBSERVATION_BYTES - base_len {
            for (offset, scope) in scopes.into_iter().rev() {
                body.insert_str(offset, &format!("{READ_SCOPE_HEADER_PREFIX}{scope}"));
            }
        }
        return Ok(finish(body, &cursor));
    }

    let first_pending = excerpts
        .iter()
        .zip(request.spans.as_slice())
        .position(|(ex, spec)| ex.hi < super::requested_hi(spec).min(ex.total_lines));
    for (index, (ex, start)) in excerpts.iter().zip(starts).enumerate().rev() {
        body.truncate(start);
        if first_pending.is_some_and(|prior| prior < index) {
            if body.len() + cursor.len() <= MAX_OBSERVATION_BYTES {
                return Ok(finish(body, &cursor));
            }
            continue;
        }
        if body.len() >= MAX_OBSERVATION_BYTES || ex.lo == 0 || ex.lo > ex.hi {
            continue;
        }
        let path = escape_name(ex.path.as_str());
        let raw = ex.raw_text();
        let mut end = 0;
        let mut fitting = None;
        for (offset, line) in raw.split_inclusive('\n').enumerate() {
            let hi = ex.lo + offset;
            end += line.len();
            if hi >= ex.hi {
                break;
            }
            let heading = header(&path, ex, hi);
            let next = footer(&path, hi + 1, ex.total_lines);
            let len =
                start + heading.len() + 1 + end + usize::from(!line.ends_with('\n')) + next.len();
            if len > MAX_OBSERVATION_BYTES {
                break;
            }
            fitting = Some((heading, end, next));
        }
        if let Some((heading, end, next)) = fitting {
            body.push_str(&heading);
            body.push('\n');
            body.push_str(&raw[..end]);
            return Ok(finish(body, &next));
        }
        let next = footer(&path, ex.lo, ex.total_lines);
        if !body.is_empty() && body.len() + next.len() <= MAX_OBSERVATION_BYTES {
            return Ok(finish(body, &next));
        }
    }
    Err(GuestToolError::ToolExecutionIo {
        op: "read".into(),
        path: None,
        errno: None,
        detail: "escaped Read metadata leaves insufficient space for one line in a 32 KiB page"
            .into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sandbox::guest_protocol::GuestOpReply;
    use crate::types::{LineSpanSpec, NonEmptyVec, ReadRequest, WorkspaceRelPath};

    #[test]
    fn multispan_boundaries_use_source_terminators_and_prioritize_requested_lines() {
        let ws = tempfile::tempdir().unwrap();
        let later = "\x1b".repeat(200) + ".txt";
        std::fs::write(ws.path().join(&later), ("x".repeat(3999) + "\n").repeat(9)).unwrap();
        let page = |source: &str, count| {
            std::fs::write(ws.path().join("first"), source).unwrap();
            let span = |name: &str, hi| LineSpanSpec {
                path: WorkspaceRelPath::new(name).unwrap(),
                lo: Some(1),
                hi: Some(hi),
            };
            let req = ReadRequest {
                spans: NonEmptyVec::from_head_tail(span("first", 1), [span(&later, count)]),
            };
            let GuestOpReply::ReadDone {
                excerpts,
                continuation,
            } = super::super::exec_read_op(ws.path(), None, req.clone())
            else {
                panic!("Read failed");
            };
            render_read_page(&req, &excerpts, continuation.as_ref()).unwrap()
        };
        for content in ["abc".to_owned(), "x".repeat(5000)] {
            assert!(page(&content, 1).contains("\n\\ No newline at end of file\n# "));
            assert!(!page(&(content + "\n"), 1).contains("\\ No newline"));
        }
        let rendered = page("one\ntwo\n", 9);
        assert!(rendered.len() <= MAX_OBSERVATION_BYTES);
        assert!(rendered.starts_with("# first:1-1 (of 2)\none\n"));
        assert!(rendered.ends_with(&footer(&escape_name(&later), 8, 9)));
        assert_eq!(rendered.matches(&"x".repeat(3999)).count(), 7);
        assert!(page("one\ntwo\n", 1).ends_with(&footer("first", 2, 2)));
    }

    #[test]
    fn header_distinguishes_lossy_bytes_from_a_literal_replacement_character() {
        let ws = tempfile::tempdir().unwrap();
        let name = "o'neil.rs";
        let req = ReadRequest {
            spans: NonEmptyVec::singleton(LineSpanSpec {
                path: WorkspaceRelPath::new(name).unwrap(),
                lo: None,
                hi: None,
            }),
        };
        for (bytes, suffix) in [
            ("�\n".as_bytes(), ""),
            (&b"\xff\n"[..], " [lossy UTF-8: invalid bytes replaced]"),
        ] {
            std::fs::write(ws.path().join(name), bytes).unwrap();
            let GuestOpReply::ReadDone {
                excerpts,
                continuation,
            } = super::super::exec_read_op(ws.path(), None, req.clone())
            else {
                panic!("Read failed");
            };
            assert_eq!(
                render_read_page(&req, &excerpts, continuation.as_ref()).unwrap(),
                format!("# {name}:1-1 (of 1){suffix}\n�\n")
            );
        }
        assert_eq!(escape_name("\"\\'\t\r\n"), "\"\\\\'\\t\\r\\n");
    }
}
