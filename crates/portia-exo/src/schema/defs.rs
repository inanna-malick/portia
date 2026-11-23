//! Single-source [`ExoToolSpec`] implementations and [`ToolSchemaDef`] dispatch for all 8 Wave-1
//! `ExoTool`s (`ADR-02`, `ADR-06`, `ADR-13`).

use super::{ExoToolSpec, JsonSchemaFrame, ObjectProperty, SchemaNode, ToolSchemaDef};
use crate::error::ModelVisibleToolError;
use crate::types::{
    BashRequest, CommitRequest, EditRequest, ExoTool, FoldRequest, LineSpanSpec, NonEmptyVec,
    ReadRequest, RespondRequest, RewindRequest, RgRequest, SingleFileEdit, TurnId,
    WorkspaceRelPath,
};
use serde_json::{Map, Value};

/// Schema pattern tag identifying validated [`WorkspaceRelPath`] string fields across `.lark` and `proptest` algebras.
pub const WORKSPACE_REL_PATH_PATTERN: &str = r"^(?:\.|[^\x00/]+(?:/[^\x00/]+)*)$";

/// Schema pattern tag identifying canonical [`TurnId`] slugs (`"t0"`, `"t1"`, ...).
pub const TURN_ID_SLUG_PATTERN: &str = r"^t(?:0|[1-9][0-9]*)$";

/// Default `max_hits` when omitted in [`RgRequest`].
pub const DEFAULT_RG_MAX_HITS: usize = 50;

fn any_string_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::String {
        min_length: None,
        max_length: None,
        pattern: None,
        enum_values: None,
        description: Some(desc.to_string()),
    })
}

fn nonempty_string_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::String {
        min_length: Some(1),
        max_length: None,
        pattern: None,
        enum_values: None,
        description: Some(desc.to_string()),
    })
}

fn rel_path_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::String {
        min_length: Some(1),
        max_length: None,
        pattern: Some(WORKSPACE_REL_PATH_PATTERN.to_string()),
        enum_values: None,
        description: Some(desc.to_string()),
    })
}

fn bool_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::Boolean {
        description: Some(desc.to_string()),
    })
}

fn pos_int_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::Integer {
        minimum: Some(1),
        maximum: None,
        description: Some(desc.to_string()),
    })
}

fn nonneg_int_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::Integer {
        minimum: Some(0),
        maximum: None,
        description: Some(desc.to_string()),
    })
}

fn prop(name: &'static str, required: bool, schema: SchemaNode) -> ObjectProperty<SchemaNode> {
    ObjectProperty {
        name: name.to_string(),
        description: None,
        required,
        schema,
    }
}

fn line_span_object_schema() -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![
            prop("path", true, rel_path_schema("Workspace-relative path.")),
            prop("lo", false, pos_int_schema("1-indexed inclusive start line.")),
            prop("hi", false, pos_int_schema("1-indexed inclusive end line.")),
        ],
        min_properties: 1,
        additional_properties: false,
        description: Some("Single file or directory span.".to_string()),
    })
}

fn single_edit_object_schema() -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![
            prop("path", true, rel_path_schema("Target file path.")),
            prop("old", true, any_string_schema("Exact text to replace.")),
            prop("new", true, any_string_schema("Replacement text.")),
            prop(
                "replace_all",
                false,
                bool_schema("Replace every occurrence of old."),
            ),
        ],
        min_properties: 3,
        additional_properties: false,
        description: Some("Single file replacement.".to_string()),
    })
}

fn ensure_only_allowed_keys(
    args: &Map<String, Value>,
    tool: ExoTool,
    allowed: &[&str],
) -> Result<(), ModelVisibleToolError> {
    for key in args.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: format!("unknown field {key:?} in `{tool}` args"),
            });
        }
    }
    Ok(())
}

fn decode_required_string(
    args: &Map<String, Value>,
    field: &str,
    require_nonempty: bool,
) -> Result<String, ModelVisibleToolError> {
    let val = args
        .get(field)
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("missing required string field {field:?}"),
        })?;
    decode_string_value(val, field, require_nonempty)
}

fn decode_optional_string(
    args: &Map<String, Value>,
    field: &str,
    require_nonempty: bool,
) -> Result<Option<String>, ModelVisibleToolError> {
    match args.get(field) {
        None => Ok(None),
        Some(val) => decode_string_value(val, field, require_nonempty).map(Some),
    }
}

fn decode_string_value(
    val: &Value,
    field: &str,
    require_nonempty: bool,
) -> Result<String, ModelVisibleToolError> {
    let s = val
        .as_str()
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be a JSON string"),
        })?;
    if s.contains('\0') {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must not contain NUL bytes"),
        });
    }
    if require_nonempty && s.is_empty() {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be non-empty"),
        });
    }
    Ok(s.to_owned())
}

fn decode_rel_path_value(val: &Value, field: &str) -> Result<WorkspaceRelPath, ModelVisibleToolError> {
    let raw = decode_string_value(val, field, true)?;
    if raw != raw.trim() {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("workspace path field {field:?} must not have leading/trailing whitespace"),
        });
    }
    WorkspaceRelPath::new(raw).map_err(ModelVisibleToolError::from)
}

fn decode_optional_u64(
    args: &Map<String, Value>,
    field: &str,
    min_val: u64,
) -> Result<Option<u64>, ModelVisibleToolError> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    let n = val
        .as_u64()
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be an integer >= {min_val}"),
        })?;
    if n < min_val {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} ({n}) must be >= {min_val}"),
        });
    }
    Ok(Some(n))
}

fn decode_optional_usize(
    args: &Map<String, Value>,
    field: &str,
    min_val: u64,
) -> Result<Option<usize>, ModelVisibleToolError> {
    match decode_optional_u64(args, field, min_val)? {
        None => Ok(None),
        Some(n) => usize::try_from(n).map(Some).map_err(|_| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} ({n}) overflows usize"),
        }),
    }
}

fn decode_optional_bool(
    args: &Map<String, Value>,
    field: &str,
) -> Result<Option<bool>, ModelVisibleToolError> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    val.as_bool()
        .map(Some)
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be a JSON boolean"),
        })
}

fn decode_line_span_strict(args: &Map<String, Value>) -> Result<LineSpanSpec, ModelVisibleToolError> {
    ensure_only_allowed_keys(args, ExoTool::Read, &["path", "lo", "hi"])?;
    let path_val = args
        .get("path")
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "missing required field \"path\" in read span".to_string(),
        })?;
    let path = decode_rel_path_value(path_val, "path")?;
    let lo = decode_optional_usize(args, "lo", 1)?;
    let hi = decode_optional_usize(args, "hi", 1)?;
    if let (Some(l), Some(h)) = (lo, hi) {
        if l > h {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: format!("read span lo ({l}) must be <= hi ({h})"),
            });
        }
    }
    Ok(LineSpanSpec { path, lo, hi })
}

fn decode_single_edit_strict(
    args: &Map<String, Value>,
) -> Result<SingleFileEdit, ModelVisibleToolError> {
    ensure_only_allowed_keys(args, ExoTool::Edit, &["path", "old", "new", "replace_all"])?;
    let path_val = args
        .get("path")
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "missing required field \"path\" in edit".to_string(),
        })?;
    let path = decode_rel_path_value(path_val, "path")?;
    let old = decode_required_string(args, "old", false)?;
    let new = decode_required_string(args, "new", false)?;
    if old == new {
        return Err(ModelVisibleToolError::NoOpEdit {
            path: path.as_str().to_string(),
        });
    }
    let replace_all = decode_optional_bool(args, "replace_all")?.unwrap_or(false);
    Ok(SingleFileEdit {
        path,
        old,
        new,
        replace_all,
    })
}

impl ExoToolSpec for ReadRequest {
    const TOOL: ExoTool = ExoTool::Read;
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
            ensure_only_allowed_keys(args, Self::TOOL, &["spans"])?;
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
            let spans = NonEmptyVec::try_new(decoded).map_err(|_| {
                ModelVisibleToolError::InvalidToolJson {
                    detail: "read \"spans\" must contain at least one span".to_string(),
                }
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
    const TOOL: ExoTool = ExoTool::Rg;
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
            Self::TOOL,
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
            None => WorkspaceRelPath::root_dot(),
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
    const TOOL: ExoTool = ExoTool::Edit;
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
            ensure_only_allowed_keys(args, Self::TOOL, &["edits"])?;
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
            let edits = NonEmptyVec::try_new(decoded).map_err(|_| {
                ModelVisibleToolError::InvalidToolJson {
                    detail: "edit \"edits\" must contain at least one edit".to_string(),
                }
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
    const TOOL: ExoTool = ExoTool::Bash;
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
        ensure_only_allowed_keys(args, Self::TOOL, &["cmd", "timeout_ms"])?;
        let cmd = decode_required_string(args, "cmd", true)?;
        let timeout_ms = decode_optional_u64(args, "timeout_ms", 1)?;
        Ok(Self { cmd, timeout_ms })
    }
}

impl ExoToolSpec for FoldRequest {
    const TOOL: ExoTool = ExoTool::Fold;
    const DESCRIPTION: &'static str = "Prune stale context spans via fold retention lenses.";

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
        ensure_only_allowed_keys(args, Self::TOOL, &["script"])?;
        let script = decode_required_string(args, "script", true)?;
        Ok(Self { script })
    }
}

impl ExoToolSpec for CommitRequest {
    const TOOL: ExoTool = ExoTool::Commit;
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
        ensure_only_allowed_keys(args, Self::TOOL, &["verify_cmd", "message"])?;
        let verify_val =
            args.get("verify_cmd")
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
        let verify_cmd =
            NonEmptyVec::try_new(argv).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                detail: "commit \"verify_cmd\" must contain at least one argv string".to_string(),
            })?;
        let message = decode_required_string(args, "message", true)?;
        Ok(Self {
            message,
            verify_cmd,
        })
    }
}

impl ExoToolSpec for RewindRequest {
    const TOOL: ExoTool = ExoTool::Rewind;
    const DESCRIPTION: &'static str =
        "Restore jj workspace to prior checkpoint and crop dead-end turns.";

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
        ensure_only_allowed_keys(args, Self::TOOL, &["to_turn", "lesson"])?;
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

impl ExoToolSpec for RespondRequest {
    const TOOL: ExoTool = ExoTool::Respond;
    const DESCRIPTION: &'static str =
        "Deliver final verified summary after green pytest or commit.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "summary",
                    true,
                    nonempty_string_schema("Final verified resolution summary."),
                ),
                prop(
                    "changed_paths",
                    false,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: rel_path_schema("Modified workspace file path."),
                        min_items: None,
                        max_items: None,
                        description: Some("Optional list of modified tracked paths.".to_string()),
                    }),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Final verified user response.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::TOOL, &["summary", "changed_paths"])?;
        let summary = decode_required_string(args, "summary", true)?;
        let changed_paths = match args.get("changed_paths") {
            None => Vec::new(),
            Some(val) => {
                let arr = val
                    .as_array()
                    .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                        detail: "respond \"changed_paths\" must be a JSON array".to_string(),
                    })?;
                let mut paths = Vec::with_capacity(arr.len());
                for item in arr {
                    paths.push(decode_rel_path_value(item, "changed_paths[]")?);
                }
                paths
            }
        };
        Ok(Self {
            summary,
            changed_paths,
        })
    }
}

/// Return the canonical [`ToolSchemaDef`] for `tool`.
#[must_use]
pub fn wave1_tool_schema(tool: ExoTool) -> ToolSchemaDef {
    match tool {
        ExoTool::Read => ReadRequest::schema_def(),
        ExoTool::Rg => RgRequest::schema_def(),
        ExoTool::Edit => EditRequest::schema_def(),
        ExoTool::Bash => BashRequest::schema_def(),
        ExoTool::Fold => FoldRequest::schema_def(),
        ExoTool::Commit => CommitRequest::schema_def(),
        ExoTool::Rewind => RewindRequest::schema_def(),
        ExoTool::Respond => RespondRequest::schema_def(),
    }
}

/// Return all 8 Wave-1 tool schema definitions in deterministic [`ExoTool::ALL`] order.
#[must_use]
pub fn all_wave1_tool_schemas() -> [ToolSchemaDef; 8] {
    ExoTool::ALL.map(wave1_tool_schema)
}
