use super::*;

pub struct FileLocusCodec;
pub struct ConflictPatchCodec;

const MAX_SPANS: NonZeroUsize = NonZeroUsize::new(8).expect("nonzero span limit");
pub(super) const MIN_MARKER: NonZeroUsize = NonZeroUsize::new(7).expect("nonzero marker length");

impl WireFormatCodec<ReadRequest> for FileLocusCodec {
    native_surface!(
        ReadRequest,
        WireCodecAst::FileSpanLocus(FileLocusSpec {
            allow_line_range: true,
            max_spans: MAX_SPANS,
        }),
        "path[:lo[-hi]], …"
    );

    fn encode_wire(req: &ReadRequest) -> WireResult<String> {
        if req.spans.as_slice().len() > MAX_SPANS.get() {
            return Err(invalid(ExoChannel::Read, "too many spans"));
        }
        req.spans
            .as_slice()
            .iter()
            .map(|span| {
                check_range(span)?;
                let mut wire = quote_path(&span.path);
                if span.lo.is_some() || span.hi.is_some() {
                    wire.push(':');
                    if let Some(lo) = span.lo {
                        wire.push_str(&lo.to_string());
                    }
                    if let Some(hi) = span.hi {
                        wire.push('-');
                        wire.push_str(&hi.to_string());
                    }
                }
                Ok(wire)
            })
            .collect::<WireResult<Vec<_>>>()
            .map(|spans| spans.join(", "))
    }

    fn decode_wire(mut raw: &str) -> WireResult<ReadRequest> {
        const CH: ExoChannel = ExoChannel::Read;
        let mut spans = Vec::new();
        loop {
            if spans.len() == MAX_SPANS.get() {
                return Err(invalid(CH, "too many spans"));
            }
            let path = take_path(CH, &mut raw)?;
            let (lo, hi) = if let Some(tail) = raw.strip_prefix(':') {
                let (range, rest) = tail.split_at(tail.find([',', '\n']).unwrap_or(tail.len()));
                raw = rest;
                match range.split_once('-') {
                    None => (Some(number(CH, range)?), None),
                    Some((lo, hi)) => (
                        (!lo.is_empty()).then(|| number(CH, lo)).transpose()?,
                        Some(number(CH, hi)?),
                    ),
                }
            } else {
                (None, None)
            };
            let span = LineSpanSpec { path, lo, hi };
            check_range(&span)?;
            spans.push(span);
            if raw.is_empty() {
                break;
            }
            raw = raw
                .strip_prefix([',', '\n'])
                .ok_or_else(|| invalid(CH, "expected range or span separator"))?
                .trim_start_matches([' ', '\t']);
        }
        Ok(ReadRequest {
            spans: nonempty(CH, spans)?,
        })
    }
}

fn check_range(span: &LineSpanSpec) -> WireResult<()> {
    if span.lo == Some(0)
        || span.hi == Some(0)
        || span.lo.zip(span.hi).is_some_and(|(lo, hi)| lo > hi)
    {
        return Err(invalid(
            ExoChannel::Read,
            "expected 1-indexed inclusive line range",
        ));
    }
    Ok(())
}

pub(super) fn fence_width<'a>(
    min: usize,
    chars: &[u8],
    bodies: impl IntoIterator<Item = &'a str>,
) -> usize {
    let occupied: std::collections::BTreeSet<_> = bodies
        .into_iter()
        .flat_map(|body| body.split('\n'))
        .filter_map(|line| {
            let first = line.as_bytes().first()?;
            (chars.contains(first) && line.bytes().all(|byte| byte == *first)).then_some(line.len())
        })
        .collect();
    (min..)
        .find(|width| !occupied.contains(width))
        .expect("finite input cannot occupy all widths")
}

/// Scan whole lines; remove precisely one framing LF, never a source CR or trailing LF.
pub(super) fn fenced_body<'a>(
    channel: ExoChannel,
    raw: &mut &'a str,
    target: &str,
    forbidden: &[&str],
) -> WireResult<&'a str> {
    let start = *raw;
    let mut offset = 0;
    for line in start.split_inclusive('\n') {
        let content = line.strip_suffix('\n').unwrap_or(line);
        if content == target {
            let body = start[..offset]
                .strip_suffix('\n')
                .ok_or_else(|| invalid(channel, "missing body framing newline"))?;
            *raw = &start[offset + line.len()..];
            return Ok(body);
        }
        if forbidden.contains(&content) {
            return Err(invalid(channel, "misordered conflict marker"));
        }
        offset += line.len();
    }
    Err(invalid(channel, "missing closing fence"))
}

fn check_edit(edit: &SingleFileEdit) -> WireResult<()> {
    if edit.old == edit.new {
        return Err(ModelVisibleToolError::NoOpEdit {
            path: edit.path.to_string(),
        });
    }
    if edit.old.contains('\0') || edit.new.contains('\0') {
        return Err(invalid(ExoChannel::Edit, "NUL in patch"));
    }
    Ok(())
}

impl WireFormatCodec<EditRequest> for ConflictPatchCodec {
    native_surface!(
        EditRequest,
        WireCodecAst::ConflictMarkerPatch(ConflictPatchSpec {
            marker_len: MIN_MARKER,
            max_hunks: NonZeroUsize::MAX,
            allow_line_hint: false,
        }),
        "path ↵ <<<<<<< ↵ old ↵ ======= ↵ new ↵ >>>>>>>"
    );

    fn encode_wire(req: &EditRequest) -> WireResult<String> {
        req.edits
            .as_slice()
            .iter()
            .map(|edit| {
                check_edit(edit)?;
                let n = fence_width(MIN_MARKER.get(), b"<=>", [edit.old.as_str(), &edit.new]);
                Ok(format!(
                    "{}\n{}{}\n{}\n{}\n{}\n{}",
                    quote_path(&edit.path),
                    if edit.replace_all {
                        "# replace_all: true\n"
                    } else {
                        ""
                    },
                    "<".repeat(n),
                    edit.old,
                    "=".repeat(n),
                    edit.new,
                    ">".repeat(n)
                ))
            })
            .collect::<WireResult<Vec<_>>>()
            .map(|hunks| hunks.join("\n"))
    }

    fn decode_wire(mut raw: &str) -> WireResult<EditRequest> {
        const CH: ExoChannel = ExoChannel::Edit;
        let mut edits = Vec::new();
        while !raw.is_empty() {
            let hunk = edits.len() + 1;
            let path = path_field(CH, take_line(CH, &mut raw)?)?;
            let replace_all = raw.starts_with("# replace_all: true\n");
            if replace_all {
                take_line(CH, &mut raw)?;
            }
            let opening_error = || {
                invalid(
                    CH,
                    format!(
                        "hunk {hunk}: expected at least {MIN_MARKER} '<' chars on an opening line"
                    ),
                )
            };
            let open = take_line(CH, &mut raw).map_err(|_| opening_error())?;
            if open.len() < MIN_MARKER.get() || !open.bytes().all(|byte| byte == b'<') {
                return Err(opening_error());
            }
            let mid = "=".repeat(open.len());
            let end = ">".repeat(open.len());
            let marker_error = |marker, err| {
                invalid(
                    CH,
                    format!(
                        "hunk {hunk}: expected {} '{marker}' chars on a fence line: {err}",
                        open.len()
                    ),
                )
            };
            let old = fenced_body(CH, &mut raw, &mid, &[open, &end])
                .map_err(|err| marker_error('=', err))?
                .to_owned();
            let new = fenced_body(CH, &mut raw, &end, &[open, &mid])
                .map_err(|err| marker_error('>', err))?
                .to_owned();
            let edit = SingleFileEdit {
                path,
                replace_all,
                old,
                new,
            };
            check_edit(&edit)?;
            edits.push(edit);
        }
        Ok(EditRequest {
            edits: nonempty(CH, edits)?,
        })
    }
}
