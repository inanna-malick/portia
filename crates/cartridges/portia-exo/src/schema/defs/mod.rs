//! Single-source [`ExoToolSpec`] implementations and [`ToolSchemaDef`] dispatch for all `13`
//! `ExoChannel` opcodes.

use super::{ExoToolSpec, JsonSchemaFrame, ObjectProperty, SchemaNode, ToolSchemaDef};
use crate::error::ModelVisibleToolError;
use crate::types::{
    ActorId, BashRequest, CommitRequest, EditRequest, EscalateRequest, FoldRequest, ForkBootMode,
    ForkRequest, LineSpanSpec, MsgParentRequest, MsgSubagentRequest, NonEmptyVec, OwnedPathSet,
    PythonRequest, ReadRequest, RespondRequest, RewindRequest, RgRequest, SingleFileEdit, SubtaskSpec,
    TurnId, WorkspaceRelPath,
};
use portia_core::exo::{ExoChannel, ExoForkKind, TmlReasoningEffort};
use portia_core::ExoRoleStance;
use serde_json::{Map, Value};
use std::collections::BTreeSet;

/// Schema pattern tag identifying validated [`WorkspaceRelPath`] string fields across `.lark` and `proptest` algebras.
pub const WORKSPACE_REL_PATH_PATTERN: &str = r"^(?:\./)*(?:\./?|[^\x00/]+(?:/[^\x00/]+)*/?)$";

/// Schema pattern tag identifying canonical [`TurnId`] slugs (`"t0"`, `"t1"`, ...).
pub const TURN_ID_SLUG_PATTERN: &str = r"^t(?:0|[1-9][0-9]*)$";

/// Schema pattern tag identifying validated [`ActorId`] strings (`"root"` or `"impl/parser"`).
pub const ACTOR_ID_PATTERN: &str = r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$";

/// Schema pattern tag identifying `tml_v0` reasoning-effort presets (`none..xhigh`) or `[0, 1)` decimals.
pub const REASONING_EFFORT_WIRE_PATTERN: &str =
    r"^(?:none|minimal|low|medium|high|xhigh|xhigh099|max|0(?:\.[0-9]{1,3})?)$";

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

/// `@scaffold` per-child [`TmlReasoningEffort`] wire field [`REASONING_EFFORT_WIRE_PATTERN`]
/// (`none|minimal|low|medium|high|xhigh` presets or `0[.ddd]` decimals in `[0, 1)`).
fn reasoning_effort_schema(desc: &'static str) -> SchemaNode {
    SchemaNode::new(JsonSchemaFrame::String {
        min_length: None,
        max_length: None,
        pattern: Some(REASONING_EFFORT_WIRE_PATTERN.to_string()),
        enum_values: None,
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
        description: Some(
            "Owned path prefix list (empty `[]` = read-only, `[\".\"]` = unrestricted).".to_string(),
        ),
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
                false,
                enum_string_schema(
                    &["coordinator", "spec_tester", "implementer", "reviewer"],
                    "Subagent cognitive stance (omitted = implementer).",
                ),
            ),
            prop("boot_mode", false, fork_boot_mode_schema()),
            prop("owned_paths", false, owned_path_set_schema()),
            prop(
                "contract",
                true,
                nonempty_string_schema("Narrow typed contract for the subagent."),
            ),
            prop(
                "effort",
                false,
                reasoning_effort_schema(
                    "Per-child thinking effort preset or [0, 1) decimal (doorway_fresh only).",
                ),
            ),
        ],
        min_properties: 2,
        additional_properties: false,
        description: Some("Isolated subagent specification.".to_string()),
    })
}

mod decode;
use decode::{
    decode_actor_id_value, decode_line_span_strict, decode_optional_bool, decode_optional_string,
    decode_optional_u64, decode_optional_usize, decode_rel_path_value, decode_required_string,
    decode_single_edit_strict, decode_string_value, decode_subtask_strict, ensure_only_allowed_keys,
};
mod workspace;
pub use workspace::is_trivial_verify_cmd;
mod actors;
pub use actors::{all_exo_tool_schemas, exo_tool_schema};
