//! Single-source [`ExoToolSpec`] implementations and [`ToolSchemaDef`] dispatch for all `13`
//! `ExoChannel` opcodes.

use super::{ExoToolSpec, JsonSchemaFrame, ObjectProperty, SchemaNode, ToolSchemaDef};
use crate::error::ModelVisibleToolError;
use crate::types::{
    ActorId, BashRequest, CommitRequest, EditRequest, EscalateRequest, FoldRequest, ForkBootMode,
    ForkRequest, LineSpanSpec, MsgParentRequest, MsgSubagentRequest, NonEmptyVec, OwnedPathSet,
    PythonRequest, ReadRequest, RespondRequest, RewindRequest, RgRequest, SingleFileEdit,
    SubtaskSpec, TurnId, WorkspaceRelPath,
};
use portia_core::exo::{ExoChannel, ExoForkKind};
use portia_core::ExoRoleStance;
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// Schema pattern tag identifying validated [`WorkspaceRelPath`] string fields across `.lark` and `proptest` algebras.
pub const WORKSPACE_REL_PATH_PATTERN: &str = r"^(?:\./)*(?:\./?|[^\x00/]+(?:/[^\x00/]+)*/?)$";

/// Schema pattern tag identifying canonical [`TurnId`] slugs (`"t0"`, `"t1"`, ...).
pub const TURN_ID_SLUG_PATTERN: &str = r"^t(?:0|[1-9][0-9]*)$";

/// Schema pattern tag identifying validated [`ActorId`] strings (`"root"` or `"impl/parser"`).
pub const ACTOR_ID_PATTERN: &str = r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$";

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

fn enum_string_schema(values: &[&str], desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::String {
        min_length: Some(1),
        max_length: None,
        pattern: None,
        enum_values: Some(values.iter().map(|&s| s.to_string()).collect()),
        description: Some(desc.to_string()),
    })
}

fn actor_id_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::String {
        min_length: Some(1),
        max_length: None,
        pattern: Some(ACTOR_ID_PATTERN.to_string()),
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

fn fork_boot_mode_schema() -> SchemaNode {
    let cached = SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![
            prop(
                "mode",
                true,
                SchemaNode::new(JsonSchemaFrame::ConstString {
                    value: "cached_clone".to_string(),
                }),
            ),
            prop(
                "boot_trim_script",
                false,
                nonempty_string_schema("Optional fold script applied after KV clone."),
            ),
        ],
        min_properties: 1,
        additional_properties: false,
        description: Some("Clone warm parent KV slot.".to_string()),
    });
    let fresh = SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![prop(
            "mode",
            true,
            SchemaNode::new(JsonSchemaFrame::ConstString {
                value: "doorway_fresh".to_string(),
            }),
        )],
        min_properties: 1,
        additional_properties: false,
        description: Some("Fresh doorway KV slot.".to_string()),
    });
    SchemaNode::new(JsonSchemaFrame::AnyOf {
        variants: vec![cached, fresh],
        description: Some("Child KV-cache boot discipline.".to_string()),
    })
}

fn owned_path_set_schema() -> SchemaNode {
    let plain_array = SchemaNode::new(JsonSchemaFrame::Array {
        items: rel_path_schema("Owned path prefix."),
        min_items: None,
        max_items: None,
        description: Some("Owned path prefix list (empty `[]` = read-only, `[\".\"]` = unrestricted).".to_string()),
    });
    let star_wildcard = SchemaNode::new(JsonSchemaFrame::ConstString {
        value: "*".to_string(),
    });
    let unrestricted = SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![prop(
            "kind",
            true,
            SchemaNode::new(JsonSchemaFrame::ConstString {
                value: "unrestricted".to_string(),
            }),
        )],
        min_properties: 1,
        additional_properties: false,
        description: Some("Unrestricted workspace write lease.".to_string()),
    });
    let prefixes = SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![
            prop(
                "kind",
                true,
                SchemaNode::new(JsonSchemaFrame::ConstString {
                    value: "prefixes".to_string(),
                }),
            ),
            prop(
                "paths",
                true,
                SchemaNode::new(JsonSchemaFrame::Array {
                    items: rel_path_schema("Owned path prefix."),
                    min_items: None,
                    max_items: None,
                    description: Some("Owned path prefixes.".to_string()),
                }),
            ),
        ],
        min_properties: 2,
        additional_properties: false,
        description: Some("Prefix-scoped workspace write lease.".to_string()),
    });
    SchemaNode::new(JsonSchemaFrame::AnyOf {
        variants: vec![plain_array, star_wildcard, unrestricted, prefixes],
        description: Some("Subagent write-lease path scope.".to_string()),
    })
}

fn subtask_object_schema() -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::Object {
        properties: vec![
            prop("name", true, actor_id_schema("Subagent actor identifier.")),
            prop(
                "role_stance",
                true,
                enum_string_schema(
                    &["coordinator", "spec_tester", "implementer", "reviewer"],
                    "Subagent cognitive stance.",
                ),
            ),
            prop("boot_mode", false, fork_boot_mode_schema()),
            prop("owned_paths", false, owned_path_set_schema()),
            prop(
                "contract",
                true,
                nonempty_string_schema("Narrow typed contract for the subagent."),
            ),
        ],
        min_properties: 3,
        additional_properties: false,
        description: Some("Isolated subagent specification.".to_string()),
    })
}

fn ensure_only_allowed_keys(
    args: &Map<String, Value>,
    channel: ExoChannel,
    allowed: &[&str],
) -> Result<(), ModelVisibleToolError> {
    for key in args.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ModelVisibleToolError::InvalidToolJson {
                detail: format!("unknown field {key:?} in `{channel}` args"),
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
        None | Some(Value::Null) => Ok(None),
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

fn decode_rel_path_value(
    val: &Value,
    field: &str,
) -> Result<WorkspaceRelPath, ModelVisibleToolError> {
    let raw = decode_string_value(val, field, true)?;
    if raw != raw.trim() {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!(
                "workspace path field {field:?} must not have leading/trailing whitespace"
            ),
        });
    }
    WorkspaceRelPath::new(raw).map_err(ModelVisibleToolError::from)
}

fn decode_actor_id_value(val: &Value, field: &str) -> Result<ActorId, ModelVisibleToolError> {
    let raw = decode_string_value(val, field, true)?;
    ActorId::new(raw).map_err(|e| ModelVisibleToolError::InvalidToolJson {
        detail: format!("invalid ActorId in {field:?}: {e}"),
    })
}

fn decode_optional_u64(
    args: &Map<String, Value>,
    field: &str,
    min_val: u64,
) -> Result<Option<u64>, ModelVisibleToolError> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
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
        Some(n) => usize::try_from(n).map(Some).map_err(|_| {
            ModelVisibleToolError::InvalidToolJson {
                detail: format!("field {field:?} ({n}) overflows usize"),
            }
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
    if val.is_null() {
        return Ok(None);
    }
    val.as_bool()
        .map(Some)
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("field {field:?} must be a JSON boolean"),
        })
}

fn decode_line_span_strict(args: &Map<String, Value>) -> Result<LineSpanSpec, ModelVisibleToolError> {
    ensure_only_allowed_keys(args, ExoChannel::Read, &["path", "lo", "hi"])?;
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
    ensure_only_allowed_keys(args, ExoChannel::Edit, &["path", "old", "new", "replace_all"])?;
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

fn decode_fork_boot_mode_strict(val: &Value) -> Result<ForkBootMode, ModelVisibleToolError> {
    let obj = val
        .as_object()
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "fork \"boot_mode\" must be a JSON object".to_string(),
        })?;
    let mode = decode_required_string(obj, "mode", true)?;
    match mode.as_str() {
        "cached_clone" => {
            ensure_only_allowed_keys(obj, ExoChannel::Fork, &["mode", "boot_trim_script"])?;
            let boot_trim_script = decode_optional_string(obj, "boot_trim_script", true)?;
            Ok(ForkBootMode::CachedClone { boot_trim_script })
        }
        "doorway_fresh" => {
            ensure_only_allowed_keys(obj, ExoChannel::Fork, &["mode"])?;
            Ok(ForkBootMode::DoorwayFresh)
        }
        other => Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("unknown fork boot_mode {other:?}; expected cached_clone or doorway_fresh"),
        }),
    }
}

fn decode_owned_path_array(
    arr: &[Value],
    field: &str,
) -> Result<OwnedPathSet, ModelVisibleToolError> {
    let mut set = BTreeSet::new();
    let mut has_wildcard = false;
    for item in arr {
        if item.as_str() == Some("*") {
            has_wildcard = true;
            continue;
        }
        let rel = decode_rel_path_value(item, field)?;
        if rel.as_str() == "." || rel.as_str() == "*" {
            has_wildcard = true;
        } else {
            set.insert(rel);
        }
    }
    if has_wildcard {
        Ok(OwnedPathSet::Unrestricted)
    } else {
        Ok(OwnedPathSet::Prefixes(set))
    }
}

fn decode_owned_paths_strict(val: &Value) -> Result<OwnedPathSet, ModelVisibleToolError> {
    match val {
        Value::String(s) if s == "*" => Ok(OwnedPathSet::Unrestricted),
        Value::Array(arr) => decode_owned_path_array(arr, "owned_paths[]"),
        Value::Object(obj) => {
            let kind = decode_required_string(obj, "kind", true)?;
            match kind.as_str() {
                "unrestricted" => {
                    ensure_only_allowed_keys(obj, ExoChannel::Fork, &["kind"])?;
                    Ok(OwnedPathSet::Unrestricted)
                }
                "prefixes" => {
                    ensure_only_allowed_keys(obj, ExoChannel::Fork, &["kind", "paths"])?;
                    let paths_val =
                        obj.get("paths")
                            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                                detail: "owned_paths kind=\"prefixes\" requires \"paths\" array"
                                    .to_string(),
                            })?;
                    let arr = paths_val.as_array().ok_or_else(|| {
                        ModelVisibleToolError::InvalidToolJson {
                            detail: "owned_paths \"paths\" must be a JSON array".to_string(),
                        }
                    })?;
                    decode_owned_path_array(arr, "owned_paths.paths[]")
                }
                other => Err(ModelVisibleToolError::InvalidToolJson {
                    detail: format!(
                        "unknown owned_paths kind {other:?}; expected unrestricted or prefixes"
                    ),
                }),
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {
            Err(ModelVisibleToolError::InvalidToolJson {
                detail:
                    "fork \"owned_paths\" must be a path array, \"*\", or {\"kind\":...} object"
                        .to_string(),
            })
        }
    }
}

fn decode_subtask_strict(args: &Map<String, Value>) -> Result<SubtaskSpec, ModelVisibleToolError> {
    ensure_only_allowed_keys(
        args,
        ExoChannel::Fork,
        &["name", "role_stance", "boot_mode", "owned_paths", "contract"],
    )?;
    let name_val = args
        .get("name")
        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: "missing required field \"name\" in fork subtask".to_string(),
        })?;
    let actor = decode_actor_id_value(name_val, "subtask.name")?;
    let raw_stance = decode_required_string(args, "role_stance", true)?;
    let role_stance =
        ExoRoleStance::parse_flexible(&raw_stance).ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
            detail: format!("invalid fork subtask role_stance {raw_stance:?}"),
        })?;
    let boot_mode = match args.get("boot_mode") {
        None | Some(Value::Null) => ForkBootMode::DoorwayFresh,
        Some(v) => decode_fork_boot_mode_strict(v)?,
    };
    let owned_paths = match args.get("owned_paths") {
        None | Some(Value::Null) => OwnedPathSet::Unrestricted,
        Some(v) => decode_owned_paths_strict(v)?,
    };
    let contract = decode_required_string(args, "contract", true)?;
    Ok(SubtaskSpec {
        name: actor.into(),
        role_stance,
        boot_mode,
        owned_paths,
        contract,
    })
}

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
                if !lhs.is_empty()
                    && lhs
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b == b'_')
                {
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
        if is_trivial_verify_cmd(verify_cmd.as_slice()) {
            return Err(ModelVisibleToolError::CommitVerificationFailed {
                exit_code: None,
                output_preview: "trivial no-op verify_cmd (`true`, `:`, `echo`, `pass`) is forbidden in `commit`; pass an executable test, typecheck, or build command".to_string(),
            });
        }
        let message = decode_required_string(args, "message", true)?;
        Ok(Self {
            message,
            verify_cmd,
        })
    }
}

impl ExoToolSpec for RewindRequest {
    const CHANNEL: ExoChannel = ExoChannel::Rewind;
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

impl ExoToolSpec for ForkRequest {
    const CHANNEL: ExoChannel = ExoChannel::Fork;
    const DESCRIPTION: &'static str = "Spawn parallel jj-isolated subagents on disjoint owned_paths.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "subtasks",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: subtask_object_schema(),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Non-empty batch of subagent subtasks.".to_string()),
                    }),
                ),
                prop(
                    "kind",
                    false,
                    enum_string_schema(
                        &["subtasks", "helper", "speculative"],
                        "Fork topology kind.",
                    ),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Recursive jj subagent fork.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["subtasks", "kind"])?;
        let kind = match decode_optional_string(args, "kind", true)? {
            None => ExoForkKind::Subtasks,
            Some(raw) => match raw.as_str() {
                "subtasks" => ExoForkKind::Subtasks,
                "helper" => ExoForkKind::Helper,
                "speculative" => ExoForkKind::Speculative,
                other => {
                    return Err(ModelVisibleToolError::InvalidToolJson {
                        detail: format!("unknown fork kind {other:?}"),
                    });
                }
            },
        };
        let sub_val =
            args.get("subtasks")
                .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                    detail: "missing required field \"subtasks\" in fork".to_string(),
                })?;
        let arr = sub_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "fork \"subtasks\" must be a JSON array".to_string(),
            })?;
        let mut subtasks_vec = Vec::with_capacity(arr.len());
        let mut seen_names = BTreeSet::new();
        for item in arr {
            let obj = item
                .as_object()
                .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                    detail: "each item in fork \"subtasks\" must be a JSON object".to_string(),
                })?;
            let sub = decode_subtask_strict(obj)?;
            if !seen_names.insert(sub.name.clone()) {
                return Err(ModelVisibleToolError::InvalidToolJson {
                    detail: format!("duplicate subtask name {:?} in fork", sub.name),
                });
            }
            subtasks_vec.push(sub);
        }
        let subtasks =
            NonEmptyVec::try_new(subtasks_vec).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                detail: "fork \"subtasks\" must contain at least one subtask".to_string(),
            })?;
        Ok(Self { kind, subtasks })
    }
}

impl ExoToolSpec for MsgSubagentRequest {
    const CHANNEL: ExoChannel = ExoChannel::MsgSubagent;
    const DESCRIPTION: &'static str =
        "Send directive and optional path grants to active subagents.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "to",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: actor_id_schema("Target subagent ActorId."),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Target subagents.".to_string()),
                    }),
                ),
                prop(
                    "directive",
                    true,
                    nonempty_string_schema("Supervisor directive."),
                ),
                prop(
                    "grant_paths",
                    false,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: rel_path_schema("Granted path prefix."),
                        min_items: None,
                        max_items: None,
                        description: Some("Optional additional path grants.".to_string()),
                    }),
                ),
            ],
            min_properties: 2,
            additional_properties: false,
            description: Some("Supervisor -> subagent mailbox message.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["to", "directive", "grant_paths"])?;
        let to_val = args
            .get("to")
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "missing required field \"to\" in msg_subagent".to_string(),
            })?;
        let arr = to_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "msg_subagent \"to\" must be a JSON array".to_string(),
            })?;
        let mut targets = Vec::with_capacity(arr.len());
        for item in arr {
            targets.push(decode_actor_id_value(item, "msg_subagent.to[]")?);
        }
        let to =
            NonEmptyVec::try_new(targets).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                detail: "msg_subagent \"to\" must contain at least one ActorId".to_string(),
            })?;
        let directive = decode_required_string(args, "directive", true)?;
        let grant_paths = match args.get("grant_paths") {
            None | Some(Value::Null) => Vec::new(),
            Some(val) => {
                let g_arr =
                    val.as_array()
                        .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                            detail: "msg_subagent \"grant_paths\" must be a JSON array".to_string(),
                        })?;
                let mut paths = Vec::with_capacity(g_arr.len());
                for item in g_arr {
                    paths.push(decode_rel_path_value(item, "grant_paths[]")?);
                }
                paths
            }
        };
        Ok(Self {
            to,
            directive,
            grant_paths,
        })
    }
}

impl ExoToolSpec for MsgParentRequest {
    const CHANNEL: ExoChannel = ExoChannel::MsgParent;
    const DESCRIPTION: &'static str =
        "Request shared component, contract clarification, or rebase from supervisor.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "intent",
                    true,
                    nonempty_string_schema("Message intent or request to supervisor."),
                ),
                prop("symbol", false, nonempty_string_schema("Target symbol name.")),
                prop("sig", false, nonempty_string_schema("Proposed type signature.")),
                prop(
                    "blocking",
                    false,
                    bool_schema("Suspend subagent until supervisor replies."),
                ),
            ],
            min_properties: 1,
            additional_properties: false,
            description: Some("Subagent -> supervisor mailbox message.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(
            args,
            Self::CHANNEL,
            &["intent", "symbol", "sig", "blocking"],
        )?;
        let intent = decode_required_string(args, "intent", true)?;
        let symbol = decode_optional_string(args, "symbol", true)?;
        let sig = decode_optional_string(args, "sig", true)?;
        let blocking = decode_optional_bool(args, "blocking")?.unwrap_or(false);
        Ok(Self {
            intent,
            symbol,
            sig,
            blocking,
        })
    }
}

impl ExoToolSpec for EscalateRequest {
    const CHANNEL: ExoChannel = ExoChannel::Escalate;
    const DESCRIPTION: &'static str =
        "Stop and report mutually contradictory specification constraints.";

    fn args_schema() -> SchemaNode {
        SchemaNode::new(JsonSchemaFrame::Object {
            properties: vec![
                prop(
                    "blocker",
                    true,
                    nonempty_string_schema("Contradiction or external blocker summary."),
                ),
                prop(
                    "options",
                    true,
                    SchemaNode::new(JsonSchemaFrame::Array {
                        items: nonempty_string_schema("Actionable resolution option."),
                        min_items: Some(1),
                        max_items: None,
                        description: Some("Non-empty resolution options.".to_string()),
                    }),
                ),
            ],
            min_properties: 2,
            additional_properties: false,
            description: Some("Escalation report.".to_string()),
        })
    }

    fn decode_strict(args: &Map<String, Value>) -> Result<Self, ModelVisibleToolError> {
        ensure_only_allowed_keys(args, Self::CHANNEL, &["blocker", "options"])?;
        let blocker = decode_required_string(args, "blocker", true)?;
        let opts_val =
            args.get("options")
                .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                    detail: "missing required field \"options\" in escalate".to_string(),
                })?;
        let arr = opts_val
            .as_array()
            .ok_or_else(|| ModelVisibleToolError::InvalidToolJson {
                detail: "escalate \"options\" must be a JSON array".to_string(),
            })?;
        let mut opts = Vec::with_capacity(arr.len());
        for item in arr {
            opts.push(decode_string_value(item, "options[]", true)?);
        }
        let options =
            NonEmptyVec::try_new(opts).map_err(|_| ModelVisibleToolError::InvalidToolJson {
                detail: "escalate \"options\" must contain at least one option".to_string(),
            })?;
        Ok(Self { blocker, options })
    }
}

impl ExoToolSpec for RespondRequest {
    const CHANNEL: ExoChannel = ExoChannel::Respond;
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
        ensure_only_allowed_keys(args, Self::CHANNEL, &["summary", "changed_paths"])?;
        let summary = decode_required_string(args, "summary", true)?;
        let changed_paths = match args.get("changed_paths") {
            None | Some(Value::Null) => Vec::new(),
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

/// Return the canonical [`ToolSchemaDef`] for `channel`.
#[must_use]
pub fn exo_tool_schema(channel: ExoChannel) -> ToolSchemaDef {
    match channel {
        ExoChannel::Read => ReadRequest::schema_def(),
        ExoChannel::Rg => RgRequest::schema_def(),
        ExoChannel::Edit => EditRequest::schema_def(),
        ExoChannel::Bash => BashRequest::schema_def(),
        ExoChannel::Python => PythonRequest::schema_def(),
        ExoChannel::Fold => FoldRequest::schema_def(),
        ExoChannel::Commit => CommitRequest::schema_def(),
        ExoChannel::Rewind => RewindRequest::schema_def(),
        ExoChannel::Fork => ForkRequest::schema_def(),
        ExoChannel::MsgSubagent => MsgSubagentRequest::schema_def(),
        ExoChannel::MsgParent => MsgParentRequest::schema_def(),
        ExoChannel::Escalate => EscalateRequest::schema_def(),
        ExoChannel::Respond => RespondRequest::schema_def(),
    }
}

/// Return all `13` `ExoChannel` tool schema definitions in deterministic [`ExoChannel::ALL`] order.
#[must_use]
pub fn all_exo_tool_schemas() -> [ToolSchemaDef; 13] {
    ExoChannel::ALL.map(exo_tool_schema)
}
