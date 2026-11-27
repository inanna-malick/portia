use super::*;

impl ExoToolSpec for ReadRequest {
    const CHANNEL: ExoChannel = ExoChannel::Read;
    const DESCRIPTION: &'static str = "Read file line range or list directory entries.";

    fn args_schema() -> SchemaNode {
        let single = line_span_object_schema();
        let batch = SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![prop(
                "spans",
                true,
                SchemaNode::new(JsonSchemaFrame::Array {
                    items: line_span_object_schema(),
                    min_items: Some(1),
                    max_items: None,
                    description: Some("Batch of file/directory spans to read.".to_string()),
                }),
            )],
            min_properties: 1,
            additional_properties: false,
            description: Some("Batch read request.".to_string()),
        });
        SchemaNode::new(JsonSchemaFrame::AnyOf {
            variants: vec![single, batch],
            description: Some("Single read span XOR non-empty batch of spans.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        if let Some(spans_val) = args.get("spans") {
            ensure_only_allowed_keys(args, Self::CHANNEL, &["spans"])?;
            let arr = spans_val
                .as_array()
                .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                    detail: "read \"spans\" must be a JSON array".to_string(),
                })?;
            let mut decoded = Vec::with_capacity(arr.len());
            for item in arr {
                let obj = item
                    .as_object()
                    .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                        detail: "each item in read \"spans\" must be a JSON object".to_string(),
                    })?;
                decoded.push(decode_line_span_strict(obj)?);
            }
            let spans =
                NonEmptyVec::try_new(decoded).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                    detail: "read \"spans\" must contain at least one span".to_string(),
                })?;
            Ok(Self { spans })
        } else {
            let single = decode_line_span_strict(args)?;
            Ok(Self {
                spans: NonEmptyVec::singleton(single),
            })
        }
    }
}

impl ExoToolSpec for RgRequest {
    const CHANNEL: ExoChannel = ExoChannel::Rg;
    const DESCRIPTION: &'static str = "Regex search across workspace files.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop("pat", true, nonempty_string_schema("Regex pattern.")),
                prop(
                    "path",
                    false,
                    rel_path_schema("Directory or file scope relative to /app."),
                ),
                prop("max_hits", false, pos_int_schema("Maximum hit count.")),
                prop("offset", false, nonneg_int_schema("Match pagination offset.")),
                prop("glob", false, nonempty_string_schema("File glob filter.")),
                prop(
                    "case_insensitive",
                    false,
                    bool_schema("Enable case-insensitive regex matching."),
                ),
                prop(
                    "context_lines",
                    false,
                    nonneg_int_schema("Context lines around each match."),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Ripgrep workspace search.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(
            args,
            Self::CHANNEL,
            &[
                "pat",
                "path",
                "max_hits",
                "offset",
                "glob",
                "case_insensitive",
                "context_lines",
            ],
        )?;
        let pat = decode_required_string(args, "pat", true)?;
        let path = match args.get("path") {
            None | Some(Value::Null) => WorkspaceRelPath::root_dot(),
            Some(val) => decode_rel_path_value(val, "path")?,
        };
        let max_hits = decode_optional_usize(args, "max_hits", 1)?.unwrap_or(DEFAULT_RG_MAX_HITS);
        let offset = decode_optional_usize(args, "offset", 0)?.unwrap_or(0);
        let glob = decode_optional_string(args, "glob", true)?;
        let case_insensitive = decode_optional_bool(args, "case_insensitive")?.unwrap_or(false);
        let context_lines = decode_optional_usize(args, "context_lines", 0)?.unwrap_or(0);
        Ok(Self {
            pat,
            path,
            max_hits,
            offset,
            glob,
            case_insensitive,
            context_lines,
        })
    }
}

impl ExoToolSpec for EditRequest {
    const CHANNEL: ExoChannel = ExoChannel::Edit;
    const DESCRIPTION: &'static str = "Apply exact old->new text edit or file write.";

    fn args_schema() -> SchemaNode {
        let single = single_edit_object_schema();
        let batch = SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![prop(
                "edits",
                true,
                SchemaNode::new(JsonSchemaFrame::Array {
                    items: single_edit_object_schema(),
                    min_items: Some(1),
                    max_items: None,
                    description: Some("Non-empty batch of file edits.".to_string()),
                }),
            )],
            min_properties: 1,
            additional_properties: false,
            description: Some("Batch edit request.".to_string()),
        });
        SchemaNode::new(JsonSchemaFrame::AnyOf {
            variants: vec![single, batch],
            description: Some("Single file edit XOR non-empty batch of edits.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        if let Some(edits_val) = args.get("edits") {
            ensure_only_allowed_keys(args, Self::CHANNEL, &["edits"])?;
            let arr = edits_val
                .as_array()
                .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                    detail: "edit \"edits\" must be a JSON array".to_string(),
                })?;
            let mut decoded = Vec::with_capacity(arr.len());
            for item in arr {
                let obj = item
                    .as_object()
                    .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                        detail: "each item in edit \"edits\" must be a JSON object".to_string(),
                    })?;
                decoded.push(decode_single_edit_strict(obj)?);
            }
            let edits =
                NonEmptyVec::try_new(decoded).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                    detail: "edit \"edits\" must contain at least one edit".to_string(),
                })?;
            Ok(Self { edits })
        } else {
            let single = decode_single_edit_strict(args)?;
            Ok(Self {
                edits: NonEmptyVec::singleton(single),
            })
        }
    }
}

impl ExoToolSpec for BashRequest {
    const CHANNEL: ExoChannel = ExoChannel::Bash;
    const DESCRIPTION: &'static str = "Execute shell command (e.g. pytest -q) in workspace.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop("cmd", true, nonempty_string_schema("Shell command string.")),
                prop(
                    "timeout_ms",
                    false,
                    pos_int_schema("Optional command timeout in milliseconds."),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Workspace shell command.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["cmd", "timeout_ms"])?;
        let cmd = decode_required_string(args, "cmd", true)?;
        let timeout_ms = decode_optional_u64(args, "timeout_ms", 1)?;
        Ok(Self { cmd, timeout_ms })
    }
}

impl ExoToolSpec for PythonRequest {
    const CHANNEL: ExoChannel = ExoChannel::Python;
    const DESCRIPTION: &'static str = "Execute stateful Python REPL cell.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop("source", true, nonempty_string_schema("Python source cell.")),
                prop(
                    "timeout_ms",
                    false,
                    pos_int_schema("Optional cell timeout in milliseconds."),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Stateful Python REPL cell.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["source", "timeout_ms"])?;
        let source = decode_required_string(args, "source", true)?;
        let timeout_ms = decode_optional_u64(args, "timeout_ms", 1)?;
        Ok(Self { source, timeout_ms })
    }
}

impl ExoToolSpec for FoldRequest {
    const CHANNEL: ExoChannel = ExoChannel::Fold;
    const DESCRIPTION: &'static str =
        "Prune stale context spans via plain-text fold retention syntax (ctx.keep_goal()...build() or del ctx.t0..=t2).";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![prop(
                "script",
                true,
                nonempty_string_schema("Pure-Rust fold retention script."),
            )],
            min_properties: 1,
            additional_properties: false,
            description: Some("Context fold retention script.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["script"])?;
        let script = decode_required_string(args, "script", true)?;
        Ok(Self { script })
    }
}

/// Return `true` when `argv` is a trivial no-op command (`true`, `:`, `echo`, `printf`, or
/// `sh -c true` / `python -c pass`) that performs zero verification.
#[must_use]
pub fn is_trivial_verify_cmd(argv: &[String]) -> bool {
    fn strip_env_assignments<'a>(mut tokens: &'a [&'a str]) -> &'a [&'a str] {
        while let Some(&first) = tokens.first() {
            if first == "env" {
                tokens = &tokens[1..];
                continue;
            }
            if let Some((lhs, _)) = first.split_once('=') {
                if !lhs.is_empty() && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    tokens = &tokens[1..];
                    continue;
                }
            }
            break;
        }
        tokens
    }

    fn prog_basename(raw: &str) -> &str {
        raw.rsplit('/').next().unwrap_or(raw)
    }

    fn is_trivial_shell_snippet(snippet: &str) -> bool {
        let cleaned = snippet.trim().trim_end_matches(';').trim();
        if cleaned.is_empty() {
            return true;
        }
        if matches!(
            cleaned,
            ":" | "true" | "/bin/true" | "/usr/bin/true" | "exit 0" | "return 0"
        ) {
            return true;
        }
        // Reject bare single-command `echo ...` / `printf ...` with no compound `&&` / `;` / `|` pipeline.
        if !cleaned.contains("&&")
            && !cleaned.contains("||")
            && !cleaned.contains(';')
            && !cleaned.contains('|')
        {
            let first = cleaned.split_whitespace().next().unwrap_or("");
            let base = prog_basename(first);
            if matches!(base, "true" | ":" | "echo" | "printf") {
                return true;
            }
        }
        false
    }

    fn is_trivial_python_snippet(snippet: &str) -> bool {
        let cleaned = snippet.trim().trim_end_matches(';').trim();
        matches!(
            cleaned,
            "" | "pass" | "True" | "0" | "None" | "..." | "exit(0)" | "sys.exit(0)" | "quit(0)"
        )
    }

    let raw_refs: Vec<&str> = argv.iter().map(|s| s.trim()).collect();
    let tokens = strip_env_assignments(&raw_refs);
    let Some(&head) = tokens.first() else {
        return true;
    };
    if head.is_empty() {
        return true;
    }
    if tokens.len() == 1 && head.chars().any(char::is_whitespace) {
        return is_trivial_shell_snippet(head);
    }
    let base = prog_basename(head);
    if matches!(base, "true" | ":" | "echo" | "printf") {
        return true;
    }
    if matches!(base, "sh" | "bash" | "dash" | "zsh") {
        if let Some(pos) = tokens[1..].iter().position(|&t| t == "-c" || t == "-lc") {
            if let Some(&script) = tokens.get(1 + pos + 1) {
                return is_trivial_shell_snippet(script);
            }
            return true;
        }
    }
    if matches!(base, "python" | "python3") || base.starts_with("python3.") {
        if let Some(pos) = tokens[1..].iter().position(|&t| t == "-c") {
            if let Some(&script) = tokens.get(1 + pos + 1) {
                return is_trivial_python_snippet(script);
            }
            return true;
        }
    }
    false
}

impl ExoToolSpec for CommitRequest {
    const CHANNEL: ExoChannel = ExoChannel::Commit;
    const DESCRIPTION: &'static str = "Run verify_cmd and seal jj checkpoint.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "verify_cmd",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: nonempty_string_schema("Argv element of verification command."),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Non-empty verification command argv.".to_string()),
                    }),
                ),
                prop("message", true, nonempty_string_schema("Checkpoint message.")),
            ],
            min_properties: 2,
            additional_properties: false,
            description: Some("Verified jj checkpoint commit.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["verify_cmd", "message"])?;
        let verify_val = args
            .get("verify_cmd")
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "missing required field \"verify_cmd\" in commit".to_string(),
            })?;
        let arr = verify_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "commit \"verify_cmd\" must be a JSON array of strings".to_string(),
            })?;
        let mut argv = Vec::with_capacity(arr.len());
        for item in arr {
            argv.push(decode_string_value(item, "verify_cmd[]", true)?);
        }
        let verify_cmd = NonEmptyVec::try_new(argv).map_err(|_| ModelVisibleToolError::InvalidToolJson {
            detail: "commit \"verify_cmd\" must contain at least one argv string".to_string(),
        })?;
        if is_trivial_verify_cmd(verify_cmd.as_slice()) {
            return Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: None,
                output_preview: "trivial no-op verify_cmd (`true`, `:`, `echo`, `pass`) is forbidden in `commit`; pass an executable test, typecheck, or build command".to_string(),
            });
        }
        let message = decode_required_string(args, "message", true)?;
        Ok(Self { message, verify_cmd })
    }
}

impl ExoToolSpec for RewindRequest {
    const CHANNEL: ExoChannel = ExoChannel::Rewind;
    const DESCRIPTION: &'static str = "Restore jj workspace to prior checkpoint and crop dead-end turns.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "to_turn",
                    true,
                    SchemaNode::new(JsonSchemaFrame::String {
                        min_length: Some(2),
                        max_length: None,
                        pattern: Some(TURN_ID_SLUG_PATTERN.to_string()),
                        enum_values: None,
                        description: Some("Target checkpoint turn slug (e.g. \"t2\").".to_string()),
                    }),
                ),
                prop(
                    "lesson",
                    true,
                    nonempty_string_schema("Distilled lesson from cropped branch."),
                ),
            ],
            min_properties: 2,
            additional_properties: false,
            description: Some("Workspace & context rewind to sealed checkpoint.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["to_turn", "lesson"])?;
        let raw_turn = decode_required_string(args, "to_turn", true)?;
        if raw_turn != raw_turn.trim() {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: format!("rewind \"to_turn\" ({raw_turn:?}) must not contain whitespace"),
            });
        }
        let to_turn =
            TurnId::parse_slug(&raw_turn).ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: format!("invalid rewind turn slug {raw_turn:?}; expected t0, t1, ..."),
            })?;
        let lesson = decode_required_string(args, "lesson", true)?;
        Ok(Self { to_turn, lesson })
    }
}
