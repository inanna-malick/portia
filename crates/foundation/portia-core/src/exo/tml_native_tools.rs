//! First-party `tml_v0` 4-tool coding toolbelt (`bash`, `read`, `edit`, `grep`) and natural-text
//! completion (`Respond`) contracts for [`super::ExoWireProfile::TmlNativeTools`].
//!
//! Operates directly on stock `Inkling-2-Mini` / `Inkling-2-Small` checkpoints (`0` `200_039..200_056`
//! `Exo` ISA opcode patches and unconstrained natural-BPE `<|content_thinking|>`), bijecting
//! `<|message_model|>{bash|read|edit|grep}<|content_invoke_tool_json|>{...}<|end_message|>` onto
//! [`super::ExoChannel`] (`Bash`, `Read`, `Edit`, `Rg`) and `<|message_model|><|content_text|>...<|end_message|>`
//! (`0` tool calls) onto [`super::ExoChannel::Respond`].

use super::{decode_strict_json_object, ExoChannel, TmlBashAssistantBlock};
use crate::relay::protocol::InklingExoIsaProtocol;
use crate::relay::{PenSpanRecord, RelayPhase};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt;
use std::str::FromStr;

/// Default consecutive format-error retry ceiling before scheduler escalation.
pub const TML_NATIVE_TOOLS_MAX_CONSECUTIVE_FORMAT_ERRORS: u32 = 3;

/// Legal [`ExoChannel`] subset inhabited by [`super::ExoWireProfile::TmlNativeTools`].
pub const LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS: [ExoChannel; 5] = [
    ExoChannel::Bash,
    ExoChannel::Read,
    ExoChannel::Edit,
    ExoChannel::Rg,
    ExoChannel::Respond,
];

/// Compact `tool_declare` JSON array for `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`
/// declaring `bash`, `read`, `edit`, and `grep`.
pub const TML_NATIVE_TOOLS_TOOL_DECLARE_JSON: &str = concat!(
    r#"[{"description":"Execute a shell command in /app.","name":"bash","parameters":{"properties":{"command":{"description":"Shell command to execute in /app.","type":"string"}},"required":["command"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Read file contents with line numbers.","name":"read","parameters":{"properties":{"end_line":{"description":"Optional 1-based inclusive end line.","type":"integer"},"path":{"description":"Path to the file to read.","type":"string"},"start_line":{"description":"Optional 1-based start line.","type":"integer"}},"required":["path"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Perform an exact string replacement in an existing file.","name":"edit","parameters":{"properties":{"new_string":{"description":"Replacement string.","type":"string"},"old_string":{"description":"Exact existing string to replace.","type":"string"},"path":{"description":"Path to the file to modify.","type":"string"},"replace_all":{"description":"Replace all occurrences of old_string when true.","type":"boolean"}},"required":["path","old_string","new_string"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Search workspace files using a ripgrep regular expression.","name":"grep","parameters":{"properties":{"case_insensitive":{"description":"Match case-insensitively when true.","type":"boolean"},"context_lines":{"description":"Number of surrounding context lines to include.","type":"integer"},"glob":{"description":"Optional file glob filter.","type":"string"},"max_hits":{"description":"Maximum number of matches to return.","type":"integer"},"path":{"description":"Optional file or directory path to search.","type":"string"},"pattern":{"description":"Regular expression pattern to search for.","type":"string"}},"required":["pattern"],"type":"object"},"type":"function"}]"#,
);

/// Concise, `tml_v0`-sympathetic coding-agent system prompt for [`super::ExoWireProfile::TmlNativeTools`].
pub const TML_NATIVE_TOOLS_SYSTEM_PROMPT: &str = concat!(
    "You are a coding assistant working in /app. ",
    "Use `read`, `grep`, `edit`, and `bash` to inspect code, search files, apply exact edits, and run commands or tests ",
    "(emit at most one tool call per turn). ",
    "Once the task is complete and verified, reply directly with a clear text summary."
);

/// Render the canonical 4-tool `tool_declare` JSON array (`bash`, `read`, `edit`, `grep`) for
/// `<|message_system|>tool_declare<|content_xml|>[...]<|end_message|>`.
#[must_use]
pub fn render_tml_native_tools_declarations_json() -> String {
    TML_NATIVE_TOOLS_TOOL_DECLARE_JSON.to_owned()
}

/// Return the concise `tml_v0`-sympathetic system prompt for [`super::ExoWireProfile::TmlNativeTools`].
#[inline]
#[must_use]
pub const fn render_tml_native_tools_system_prompt() -> &'static str {
    TML_NATIVE_TOOLS_SYSTEM_PROMPT
}

/// Render a model-visible `<|message_user|><|content_text|>` corrective retry message for a
/// recoverable [`ClassifiedTmlNativeToolsTurn::FormatError`].
#[must_use]
pub fn render_tml_native_tools_retry_prompt(detail: &str) -> String {
    format!(
        "Tool format error: {trimmed}\n\
Please respond with either:\n\
1. Exactly one tool call (`bash`, `read`, `edit`, or `grep`) with valid JSON arguments `{{\"name\":\"<tool>\",\"args\":{{...}}}}`, or\n\
2. A non-empty plain-text summary once your changes are complete and verified.",
        trimmed = detail.trim(),
    )
}

/// Canonical 4-tool `tml_v0` toolbelt under [`super::ExoWireProfile::TmlNativeTools`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TmlNativeToolKind {
    Bash,
    Read,
    Edit,
    Grep,
}

impl TmlNativeToolKind {
    pub const ALL: [Self; 4] = [Self::Bash, Self::Read, Self::Edit, Self::Grep];

    /// Wire tool header name emitted before `<|content_invoke_tool_json|>` and inside `"name"`.
    #[inline]
    #[must_use]
    pub const fn as_tool_name(self) -> &'static str {
        match self {
            Self::Bash => "bash",
            Self::Read => "read",
            Self::Edit => "edit",
            Self::Grep => "grep",
        }
    }

    /// Parse a wire tool header / JSON `"name"` (`"bash"`, `"read"`, `"edit"`, `"grep"`).
    #[inline]
    #[must_use]
    pub fn from_tool_name(raw: &str) -> Option<Self> {
        match raw {
            "bash" => Some(Self::Bash),
            "read" => Some(Self::Read),
            "edit" => Some(Self::Edit),
            "grep" => Some(Self::Grep),
            _ => None,
        }
    }

    /// Biject onto the corresponding [`ExoChannel`] (`Grep -> ExoChannel::Rg`).
    #[inline]
    #[must_use]
    pub const fn exo_channel(self) -> ExoChannel {
        match self {
            Self::Bash => ExoChannel::Bash,
            Self::Read => ExoChannel::Read,
            Self::Edit => ExoChannel::Edit,
            Self::Grep => ExoChannel::Rg,
        }
    }

    /// Inverse partial bijection from [`ExoChannel`] (`ExoChannel::Rg -> Some(Self::Grep)`).
    #[inline]
    #[must_use]
    pub const fn from_exo_channel(channel: ExoChannel) -> Option<Self> {
        match channel {
            ExoChannel::Bash => Some(Self::Bash),
            ExoChannel::Read => Some(Self::Read),
            ExoChannel::Edit => Some(Self::Edit),
            ExoChannel::Rg => Some(Self::Grep),
            ExoChannel::Fork
            | ExoChannel::Rewind
            | ExoChannel::MsgSubagent
            | ExoChannel::MsgParent
            | ExoChannel::Respond
            | ExoChannel::Commit
            | ExoChannel::Escalate
            | ExoChannel::Fold
            | ExoChannel::Python => None,
        }
    }
}

impl fmt::Display for TmlNativeToolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_tool_name())
    }
}

impl FromStr for TmlNativeToolKind {
    type Err = &'static str;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_tool_name(s).ok_or("expected bash, read, edit, or grep")
    }
}

/// Validated tool invocation decoded from `<|message_model|>{tool}<|content_invoke_tool_json|>{...}<|end_message|>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", rename_all = "snake_case")]
pub enum ParsedTmlNativeToolCall {
    Bash {
        command: String,
    },
    Read {
        path: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        start_line: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        end_line: Option<usize>,
    },
    Edit {
        path: String,
        old_string: String,
        new_string: String,
        #[serde(default)]
        replace_all: bool,
    },
    Grep {
        pattern: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        path: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        glob: Option<String>,
        #[serde(default)]
        case_insensitive: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_lines: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_hits: Option<usize>,
    },
}

impl ParsedTmlNativeToolCall {
    #[inline]
    #[must_use]
    pub const fn tool_kind(&self) -> TmlNativeToolKind {
        match self {
            Self::Bash { .. } => TmlNativeToolKind::Bash,
            Self::Read { .. } => TmlNativeToolKind::Read,
            Self::Edit { .. } => TmlNativeToolKind::Edit,
            Self::Grep { .. } => TmlNativeToolKind::Grep,
        }
    }

    #[inline]
    #[must_use]
    pub const fn exo_channel(&self) -> ExoChannel {
        self.tool_kind().exo_channel()
    }

    /// Encode into canonical `tml_v0` `{"name":"<tool>","args":{...}}` compact JSON.
    #[must_use]
    pub fn encode_invoke_json(&self) -> String {
        encode_tml_native_tool_invoke_payload(self)
    }
}

/// Closed classification of a complete [`super::ExoWireProfile::TmlNativeTools`] assistant turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ClassifiedTmlNativeToolsTurn {
    ToolCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking_md: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preamble_text: Option<String>,
        call: ParsedTmlNativeToolCall,
    },
    FinalTextResponse {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        thinking_md: Option<String>,
        response_text: String,
    },
    FormatError {
        detail: String,
    },
}

impl ClassifiedTmlNativeToolsTurn {
    /// Resolved [`ExoChannel`] for well-formed turns (`None` on [`Self::FormatError`]).
    #[inline]
    #[must_use]
    pub const fn exo_channel(&self) -> Option<ExoChannel> {
        match self {
            Self::ToolCall { call, .. } => Some(call.exo_channel()),
            Self::FinalTextResponse { .. } => Some(ExoChannel::Respond),
            Self::FormatError { .. } => None,
        }
    }

    /// Render a `<|message_user|><|content_text|>` corrective retry message when `self` is [`Self::FormatError`].
    #[must_use]
    pub fn render_user_retry_prompt(&self) -> Option<String> {
        match self {
            Self::FormatError { detail } => Some(render_tml_native_tools_retry_prompt(detail)),
            Self::ToolCall { .. } | Self::FinalTextResponse { .. } => None,
        }
    }
}

/// Serialize a [`ParsedTmlNativeToolCall`] into canonical `tml_v0` `{"name":"...","args":{...}}` JSON.
#[must_use]
pub fn encode_tml_native_tool_invoke_payload(call: &ParsedTmlNativeToolCall) -> String {
    let name = call.tool_kind().as_tool_name();
    let mut args = Map::new();
    match call {
        ParsedTmlNativeToolCall::Bash { command } => {
            args.insert("command".to_string(), Value::String(command.clone()));
        }
        ParsedTmlNativeToolCall::Read {
            path,
            start_line,
            end_line,
        } => {
            args.insert("path".to_string(), Value::String(path.clone()));
            if let Some(s) = start_line {
                args.insert("start_line".to_string(), Value::Number((*s as u64).into()));
            }
            if let Some(e) = end_line {
                args.insert("end_line".to_string(), Value::Number((*e as u64).into()));
            }
        }
        ParsedTmlNativeToolCall::Edit {
            path,
            old_string,
            new_string,
            replace_all,
        } => {
            args.insert("path".to_string(), Value::String(path.clone()));
            args.insert("old_string".to_string(), Value::String(old_string.clone()));
            args.insert("new_string".to_string(), Value::String(new_string.clone()));
            if *replace_all {
                args.insert("replace_all".to_string(), Value::Bool(true));
            }
        }
        ParsedTmlNativeToolCall::Grep {
            pattern,
            path,
            glob,
            case_insensitive,
            context_lines,
            max_hits,
        } => {
            args.insert("pattern".to_string(), Value::String(pattern.clone()));
            if let Some(p) = path {
                args.insert("path".to_string(), Value::String(p.clone()));
            }
            if let Some(g) = glob {
                args.insert("glob".to_string(), Value::String(g.clone()));
            }
            if *case_insensitive {
                args.insert("case_insensitive".to_string(), Value::Bool(true));
            }
            if let Some(c) = context_lines {
                args.insert("context_lines".to_string(), Value::Number((*c as u64).into()));
            }
            if let Some(m) = max_hits {
                args.insert("max_hits".to_string(), Value::Number((*m as u64).into()));
            }
        }
    }
    serde_json::json!({
        "name": name,
        "args": Value::Object(args),
    })
    .to_string()
}

fn take_aliased_value(
    args: &mut Map<String, Value>,
    aliases: &[&'static str],
    tool_name: &str,
) -> Result<Option<(&'static str, Value)>, String> {
    let mut found: Option<(&'static str, Value)> = None;
    for &key in aliases {
        if let Some(val) = args.remove(key) {
            if let Some((prev_key, _)) = found {
                return Err(format!(
                    "Conflicting duplicate alias keys '{prev_key}' and '{key}' in {tool_name} tool call."
                ));
            }
            found = Some((key, val));
        }
    }
    Ok(found)
}

fn take_required_string(
    args: &mut Map<String, Value>,
    aliases: &[&'static str],
    canonical: &str,
    tool_name: &str,
) -> Result<String, String> {
    match take_aliased_value(args, aliases, tool_name)? {
        Some((key, Value::String(s))) => {
            let _ = key;
            Ok(s)
        }
        Some((key, _)) => Err(format!(
            "Argument '{key}' in {tool_name} tool call must be a string."
        )),
        None => Err(format!(
            "Missing required string argument '{canonical}' in {tool_name} tool call."
        )),
    }
}

fn take_optional_string(
    args: &mut Map<String, Value>,
    aliases: &[&'static str],
    tool_name: &str,
) -> Result<Option<String>, String> {
    match take_aliased_value(args, aliases, tool_name)? {
        None | Some((_, Value::Null)) => Ok(None),
        Some((_, Value::String(s))) => Ok(Some(s)),
        Some((key, _)) => Err(format!(
            "Optional argument '{key}' in {tool_name} tool call must be a string."
        )),
    }
}

fn take_optional_bool(
    args: &mut Map<String, Value>,
    key: &'static str,
    tool_name: &str,
) -> Result<bool, String> {
    match args.remove(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(b),
        Some(_) => Err(format!(
            "Optional argument '{key}' in {tool_name} tool call must be a boolean."
        )),
    }
}

fn take_optional_usize(
    args: &mut Map<String, Value>,
    aliases: &[&'static str],
    min_value: usize,
    tool_name: &str,
) -> Result<Option<usize>, String> {
    match take_aliased_value(args, aliases, tool_name)? {
        None | Some((_, Value::Null)) => Ok(None),
        Some((key, Value::Number(num))) => {
            let Some(raw) = num.as_u64() else {
                return Err(format!(
                    "Argument '{key}' in {tool_name} tool call must be an integer >= {min_value}."
                ));
            };
            let parsed = usize::try_from(raw).map_err(|_| {
                format!("Argument '{key}' ({raw}) overflows usize in {tool_name} tool call.")
            })?;
            if parsed < min_value {
                return Err(format!(
                    "Argument '{key}' ({parsed}) in {tool_name} tool call must be >= {min_value}."
                ));
            }
            Ok(Some(parsed))
        }
        Some((key, _)) => Err(format!(
            "Argument '{key}' in {tool_name} tool call must be an integer >= {min_value}."
        )),
    }
}

fn check_no_extra_args(args: &Map<String, Value>, tool_name: &str) -> Result<(), String> {
    if args.is_empty() {
        return Ok(());
    }
    let extras: Vec<&str> = args.keys().map(String::as_str).collect();
    Err(format!(
        "Unexpected extra argument key(s) in {tool_name} tool call: {}.",
        extras.join(", ")
    ))
}

/// Parse and validate a `<|content_invoke_tool_json|>` payload paired with its wire tool header
/// (`"bash"`, `"read"`, `"edit"`, or `"grep"`).
///
/// Accepts both standard `{"name":"<tool>","args":{...}}` envelopes (including stringified JSON
/// `"args"`) and unwrapped `{...args...}` objects, along with sympathetic parameter aliases
/// (`start_line`/`lo`, `end_line`/`hi`, `old_string`/`old`/`old_str`, `new_string`/`new`/`new_str`,
/// `pattern`/`pat`, `command`/`cmd`).
pub fn parse_tml_native_tool_call_with_header(
    header_name: &str,
    raw_json: &str,
) -> Result<ParsedTmlNativeToolCall, String> {
    let mut top = decode_strict_json_object(raw_json)
        .map_err(|err| format!("Error parsing tool call JSON: {err}."))?;

    let header_trimmed = header_name.trim();
    let header_kind = if header_trimmed.is_empty() {
        None
    } else {
        Some(TmlNativeToolKind::from_tool_name(header_trimmed).ok_or_else(|| {
            format!(
                "Unknown tool '{header_trimmed}'; expected one of: bash, read, edit, grep."
            )
        })?)
    };

    if top.contains_key("args") && top.contains_key("arguments") {
        return Err(
            "Conflicting outer 'args' and 'arguments' keys in tool call JSON.".to_string(),
        );
    }
    let wrapper_key = if top.contains_key("args") {
        Some("args")
    } else if top.contains_key("arguments") {
        Some("arguments")
    } else {
        None
    };

    let (tool_kind, mut args) = if let Some(w_key) = wrapper_key {
        let raw_args_val = top.remove(w_key).expect("checked contains_key");
        let body_kind = match top.remove("name") {
            Some(Value::String(bn)) => {
                let bn_trim = bn.trim();
                Some(TmlNativeToolKind::from_tool_name(bn_trim).ok_or_else(|| {
                    format!("Unknown tool '{bn_trim}'; expected one of: bash, read, edit, grep.")
                })?)
            }
            Some(_) => {
                return Err("Outer \"name\" in tool call JSON must be a string.".to_string());
            }
            None => None,
        };
        if !top.is_empty() {
            let extras: Vec<&str> = top.keys().map(String::as_str).collect();
            return Err(format!(
                "Unexpected outer key(s) in tool call wrapper: {}.",
                extras.join(", ")
            ));
        }
        let kind = match (header_kind, body_kind) {
            (Some(hk), Some(bk)) if hk != bk => {
                return Err(format!(
                    "Tool header '{}' disagrees with JSON \"name\": '{}'.",
                    hk.as_tool_name(),
                    bk.as_tool_name()
                ));
            }
            (Some(hk), _) => hk,
            (None, Some(bk)) => bk,
            (None, None) => {
                return Err("Missing tool name in tool call.".to_string());
            }
        };
        let args_obj = match raw_args_val {
            Value::Object(m) => m,
            Value::String(s) => decode_strict_json_object(&s)
                .map_err(|err| format!("Error parsing stringified '{w_key}' JSON: {err}."))?,
            _ => {
                return Err(format!(
                    "Tool call '{w_key}' field must be a JSON object."
                ));
            }
        };
        (kind, args_obj)
    } else {
        let body_kind = match top.remove("name") {
            Some(Value::String(bn)) => {
                let bn_trim = bn.trim();
                Some(TmlNativeToolKind::from_tool_name(bn_trim).ok_or_else(|| {
                    format!("Unknown tool '{bn_trim}'; expected one of: bash, read, edit, grep.")
                })?)
            }
            Some(_) => {
                return Err("Outer \"name\" in tool call JSON must be a string.".to_string());
            }
            None => None,
        };
        let kind = match (header_kind, body_kind) {
            (Some(hk), Some(bk)) if hk != bk => {
                return Err(format!(
                    "Tool header '{}' disagrees with JSON \"name\": '{}'.",
                    hk.as_tool_name(),
                    bk.as_tool_name()
                ));
            }
            (Some(hk), _) => hk,
            (None, Some(bk)) => bk,
            (None, None) => {
                return Err("Missing tool name in unwrapped tool call JSON.".to_string());
            }
        };
        (kind, top)
    };

    let tool_name = tool_kind.as_tool_name();
    match tool_kind {
        TmlNativeToolKind::Bash => {
            let command =
                take_required_string(&mut args, &["command", "cmd"], "command", tool_name)?;
            check_no_extra_args(&args, tool_name)?;
            Ok(ParsedTmlNativeToolCall::Bash { command })
        }
        TmlNativeToolKind::Read => {
            let path = take_required_string(&mut args, &["path"], "path", tool_name)?;
            let start_line =
                take_optional_usize(&mut args, &["start_line", "lo"], 1, tool_name)?;
            let end_line = take_optional_usize(&mut args, &["end_line", "hi"], 1, tool_name)?;
            if let (Some(s), Some(e)) = (start_line, end_line) {
                if e < s {
                    return Err(format!(
                        "Invalid line range in read tool call: end_line ({e}) < start_line ({s})."
                    ));
                }
            }
            check_no_extra_args(&args, tool_name)?;
            Ok(ParsedTmlNativeToolCall::Read {
                path,
                start_line,
                end_line,
            })
        }
        TmlNativeToolKind::Edit => {
            let path = take_required_string(&mut args, &["path"], "path", tool_name)?;
            let old_string = take_required_string(
                &mut args,
                &["old_string", "old", "old_str"],
                "old_string",
                tool_name,
            )?;
            let new_string = take_required_string(
                &mut args,
                &["new_string", "new", "new_str"],
                "new_string",
                tool_name,
            )?;
            let replace_all = take_optional_bool(&mut args, "replace_all", tool_name)?;
            check_no_extra_args(&args, tool_name)?;
            Ok(ParsedTmlNativeToolCall::Edit {
                path,
                old_string,
                new_string,
                replace_all,
            })
        }
        TmlNativeToolKind::Grep => {
            let pattern =
                take_required_string(&mut args, &["pattern", "pat"], "pattern", tool_name)?;
            let path = take_optional_string(&mut args, &["path"], tool_name)?;
            let glob = take_optional_string(&mut args, &["glob"], tool_name)?;
            let case_insensitive =
                take_optional_bool(&mut args, "case_insensitive", tool_name)?;
            let context_lines =
                take_optional_usize(&mut args, &["context_lines"], 0, tool_name)?;
            let max_hits = take_optional_usize(&mut args, &["max_hits"], 1, tool_name)?;
            check_no_extra_args(&args, tool_name)?;
            Ok(ParsedTmlNativeToolCall::Grep {
                pattern,
                path,
                glob,
                case_insensitive,
                context_lines,
                max_hits,
            })
        }
    }
}

/// Classify the post-thinking blocks of a [`super::ExoWireProfile::TmlNativeTools`] turn into
/// [`ClassifiedTmlNativeToolsTurn::ToolCall`], [`ClassifiedTmlNativeToolsTurn::FinalTextResponse`],
/// or [`ClassifiedTmlNativeToolsTurn::FormatError`].
#[must_use]
pub fn classify_tml_native_tools_blocks(
    thinking_md: Option<String>,
    blocks: &[TmlBashAssistantBlock],
    payload_truncated: bool,
) -> ClassifiedTmlNativeToolsTurn {
    if payload_truncated {
        return ClassifiedTmlNativeToolsTurn::FormatError {
            detail: "Response reached the output token limit before completing the message."
                .to_string(),
        };
    }

    let mut preamble_parts: Vec<&str> = Vec::new();
    let mut text_parts: Vec<&str> = Vec::new();
    let mut tool_calls: Vec<(&str, &str)> = Vec::new();
    let mut trailing_nonempty_after_tool = false;

    for blk in blocks {
        match blk {
            TmlBashAssistantBlock::PlainText { text } => {
                text_parts.push(text.as_str());
                if tool_calls.is_empty() {
                    if !text.trim().is_empty() {
                        preamble_parts.push(text.as_str());
                    }
                } else if !text.trim().is_empty() {
                    trailing_nonempty_after_tool = true;
                }
            }
            TmlBashAssistantBlock::InvokeToolJson {
                header_name,
                raw_json,
            } => {
                tool_calls.push((header_name.as_str(), raw_json.as_str()));
            }
        }
    }

    match tool_calls.as_slice() {
        [] => {
            let combined = if text_parts.len() == 1 {
                text_parts[0].to_owned()
            } else {
                text_parts.join("\n")
            };
            if combined.trim().is_empty() {
                ClassifiedTmlNativeToolsTurn::FormatError {
                    detail: "Empty assistant response with 0 tool calls.".to_string(),
                }
            } else {
                ClassifiedTmlNativeToolsTurn::FinalTextResponse {
                    thinking_md,
                    response_text: combined,
                }
            }
        }
        [(header_name, raw_json)] => {
            if trailing_nonempty_after_tool {
                return ClassifiedTmlNativeToolsTurn::FormatError {
                    detail: "Unexpected trailing text block after tool call; wait for the tool observation before continuing."
                        .to_string(),
                };
            }
            match parse_tml_native_tool_call_with_header(header_name, raw_json) {
                Ok(call) => {
                    let preamble_text = if preamble_parts.is_empty() {
                        None
                    } else {
                        Some(preamble_parts.join("\n"))
                    };
                    ClassifiedTmlNativeToolsTurn::ToolCall {
                        thinking_md,
                        preamble_text,
                        call,
                    }
                }
                Err(detail) => ClassifiedTmlNativeToolsTurn::FormatError { detail },
            }
        }
        many => ClassifiedTmlNativeToolsTurn::FormatError {
            detail: format!(
                "Expected at most 1 tool call per turn, found {} tool calls.",
                many.len()
            ),
        },
    }
}

/// Extract optional `<|content_thinking|>` Markdown and post-thinking blocks from verified
/// [`PenSpanRecord`]s and classify the [`super::ExoWireProfile::TmlNativeTools`] turn.
#[must_use]
pub fn classify_tml_native_tools_spans(
    spans: &[PenSpanRecord],
    payload_truncated: bool,
) -> ClassifiedTmlNativeToolsTurn {
    let has_thinking = spans.iter().any(|s| {
        matches!(
            s.phase,
            RelayPhase::ThinkingBody
                | RelayPhase::PostModePrefill
                | RelayPhase::PlanBody
                | RelayPhase::PostThinkingPrefill
        )
    });
    let thinking_md = if has_thinking {
        Some(
            spans
                .iter()
                .filter(|s| {
                    matches!(
                        s.phase,
                        RelayPhase::ThinkingBody
                            | RelayPhase::PostModePrefill
                            | RelayPhase::PlanBody
                    )
                })
                .map(|s| s.text.strip_suffix("<|end_message|>").unwrap_or(&s.text))
                .collect::<String>(),
        )
    } else {
        None
    };
    let blocks = InklingExoIsaProtocol::extract_tml_native_bash_blocks(spans);
    classify_tml_native_tools_blocks(thinking_md, &blocks, payload_truncated)
}

/// Parse a raw `tml_v0` wire-formatted assistant turn string
/// (`<|message_model|><|content_thinking|>...<|end_message|>` followed by one or more
/// `<|message_model|>` content/tool blocks and optional `<|content_model_end_sampling|>`)
/// into [`ClassifiedTmlNativeToolsTurn`].
#[must_use]
pub fn classify_tml_native_tools_wire_turn(
    raw_wire: &str,
    payload_truncated: bool,
) -> ClassifiedTmlNativeToolsTurn {
    const MSG_MODEL: &str = "<|message_model|>";
    const THINK_OPEN: &str = "<|content_thinking|>";
    const TEXT_OPEN: &str = "<|content_text|>";
    const TOOL_JSON_OPEN: &str = "<|content_invoke_tool_json|>";
    const END_MSG: &str = "<|end_message|>";
    const END_SAMPLING: &str = "<|content_model_end_sampling|>";

    if payload_truncated {
        return ClassifiedTmlNativeToolsTurn::FormatError {
            detail: "Response reached the output token limit before completing the message."
                .to_string(),
        };
    }

    let mut rest = raw_wire.trim();
    if let Some(stripped) = rest.strip_suffix(END_SAMPLING) {
        rest = stripped;
    }
    if rest.is_empty() {
        return ClassifiedTmlNativeToolsTurn::FormatError {
            detail: "Empty assistant turn wire.".to_string(),
        };
    }

    let mut thinking_md: Option<String> = None;
    let mut blocks: Vec<TmlBashAssistantBlock> = Vec::new();
    let mut block_idx = 0usize;

    while !rest.is_empty() {
        let Some(after_model) = rest.strip_prefix(MSG_MODEL) else {
            return ClassifiedTmlNativeToolsTurn::FormatError {
                detail: "Malformed tml_v0 assistant wire: expected <|message_model|> opener."
                    .to_string(),
            };
        };
        let Some(end_pos) = after_model.find(END_MSG) else {
            return ClassifiedTmlNativeToolsTurn::FormatError {
                detail: "Malformed tml_v0 assistant wire: unclosed block missing <|end_message|>."
                    .to_string(),
            };
        };
        let segment = &after_model[..end_pos];
        rest = &after_model[end_pos + END_MSG.len()..];

        if let Some(cot) = segment.strip_prefix(THINK_OPEN) {
            if block_idx != 0 || thinking_md.is_some() {
                return ClassifiedTmlNativeToolsTurn::FormatError {
                    detail: "Unexpected <|content_thinking|> after first assistant block."
                        .to_string(),
                };
            }
            thinking_md = Some(cot.to_owned());
        } else if let Some(txt) = segment.strip_prefix(TEXT_OPEN) {
            blocks.push(TmlBashAssistantBlock::PlainText {
                text: txt.to_owned(),
            });
        } else if let Some(json_open_pos) = segment.find(TOOL_JSON_OPEN) {
            let header_name = &segment[..json_open_pos];
            let raw_json = &segment[json_open_pos + TOOL_JSON_OPEN.len()..];
            blocks.push(TmlBashAssistantBlock::InvokeToolJson {
                header_name: header_name.to_owned(),
                raw_json: raw_json.to_owned(),
            });
        } else {
            return ClassifiedTmlNativeToolsTurn::FormatError {
                detail: "Malformed tml_v0 assistant block: missing content or tool-invoke opener."
                    .to_string(),
            };
        }
        block_idx += 1;
    }

    classify_tml_native_tools_blocks(thinking_md, &blocks, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declarations_and_system_prompt_satisfy_native_tml_v0_contracts() {
        let decl_str = render_tml_native_tools_declarations_json();
        let parsed: Value = serde_json::from_str(&decl_str).expect("valid tool_declare JSON");
        let arr = parsed.as_array().expect("JSON array of 4 tools");
        assert_eq!(arr.len(), 4);
        let names: Vec<&str> = arr
            .iter()
            .map(|item| item["name"].as_str().expect("tool name"))
            .collect();
        assert_eq!(names, vec!["bash", "read", "edit", "grep"]);
        for item in arr {
            assert_eq!(item["type"].as_str(), Some("function"));
            assert_eq!(item["parameters"]["type"].as_str(), Some("object"));
        }

        let sys = render_tml_native_tools_system_prompt();
        assert!(!sys.contains("SHOULD include reasoning text"));
        assert!(!sys.contains("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"));
        for tool in ["bash", "read", "edit", "grep"] {
            assert!(sys.contains(tool), "system prompt must mention {tool}");
        }
    }

    #[test]
    fn tool_kind_bijects_cleanly_with_exo_channel() {
        assert_eq!(TmlNativeToolKind::Bash.exo_channel(), ExoChannel::Bash);
        assert_eq!(TmlNativeToolKind::Read.exo_channel(), ExoChannel::Read);
        assert_eq!(TmlNativeToolKind::Edit.exo_channel(), ExoChannel::Edit);
        assert_eq!(TmlNativeToolKind::Grep.exo_channel(), ExoChannel::Rg);

        for kind in TmlNativeToolKind::ALL {
            assert_eq!(
                TmlNativeToolKind::from_tool_name(kind.as_tool_name()),
                Some(kind)
            );
            assert_eq!(
                TmlNativeToolKind::from_exo_channel(kind.exo_channel()),
                Some(kind)
            );
        }
        assert_eq!(TmlNativeToolKind::from_exo_channel(ExoChannel::Respond), None);
        assert_eq!(TmlNativeToolKind::from_tool_name("rg"), None);
    }

    #[test]
    fn payload_parser_accepts_canonical_aliases_and_unwrapped_objects() {
        // 1. Canonical wrapped calls + roundtrip
        let calls = [
            ParsedTmlNativeToolCall::Bash {
                command: "pytest -q".to_string(),
            },
            ParsedTmlNativeToolCall::Read {
                path: "src/lib.rs".to_string(),
                start_line: Some(10),
                end_line: Some(40),
            },
            ParsedTmlNativeToolCall::Edit {
                path: "src/lib.rs".to_string(),
                old_string: "fn old()".to_string(),
                new_string: "fn new()".to_string(),
                replace_all: true,
            },
            ParsedTmlNativeToolCall::Grep {
                pattern: "ExoWireProfile".to_string(),
                path: Some("crates".to_string()),
                glob: Some("*.rs".to_string()),
                case_insensitive: true,
                context_lines: Some(2),
                max_hits: Some(25),
            },
        ];
        for call in calls {
            let encoded = call.encode_invoke_json();
            let decoded =
                parse_tml_native_tool_call_with_header(call.tool_kind().as_tool_name(), &encoded)
                    .expect("canonical roundtrip");
            assert_eq!(decoded, call);
        }

        // 2. Sympathetic aliases (`lo`/`hi`, `old`/`new`, `old_str`/`new_str`, `pat`, `cmd`) + unwrapped
        let read_alias =
            parse_tml_native_tool_call_with_header("read", r#"{"path":"a.py","lo":1,"hi":50}"#)
                .expect("unwrapped read with lo/hi");
        assert_eq!(
            read_alias,
            ParsedTmlNativeToolCall::Read {
                path: "a.py".to_string(),
                start_line: Some(1),
                end_line: Some(50),
            }
        );

        let edit_alias = parse_tml_native_tool_call_with_header(
            "edit",
            r#"{"name":"edit","args":{"path":"a.py","old":"x = 1","new":"x = 2"}}"#,
        )
        .expect("wrapped edit with old/new");
        assert_eq!(
            edit_alias,
            ParsedTmlNativeToolCall::Edit {
                path: "a.py".to_string(),
                old_string: "x = 1".to_string(),
                new_string: "x = 2".to_string(),
                replace_all: false,
            }
        );

        let edit_str_alias = parse_tml_native_tool_call_with_header(
            "edit",
            r#"{"path":"a.py","old_str":"a","new_str":"b","replace_all":true}"#,
        )
        .expect("unwrapped edit with old_str/new_str");
        assert_eq!(
            edit_str_alias,
            ParsedTmlNativeToolCall::Edit {
                path: "a.py".to_string(),
                old_string: "a".to_string(),
                new_string: "b".to_string(),
                replace_all: true,
            }
        );

        let grep_alias =
            parse_tml_native_tool_call_with_header("grep", r#"{"pat":"TODO","context_lines":0}"#)
                .expect("unwrapped grep with pat");
        assert_eq!(
            grep_alias,
            ParsedTmlNativeToolCall::Grep {
                pattern: "TODO".to_string(),
                path: None,
                glob: None,
                case_insensitive: false,
                context_lines: Some(0),
                max_hits: None,
            }
        );
    }

    #[test]
    fn turn_classifier_handles_preamble_final_text_and_format_errors() {
        // Single tool call with optional text preamble
        let wire_preamble_tool = concat!(
            "<|message_model|><|content_thinking|>Let me check main.py first.<|end_message|>",
            "<|message_model|><|content_text|>Reading main.py.<|end_message|>",
            r#"<|message_model|>read<|content_invoke_tool_json|>{"name":"read","args":{"path":"main.py","start_line":1,"end_line":20}}<|end_message|>"#,
            "<|content_model_end_sampling|>",
        );
        let classified = classify_tml_native_tools_wire_turn(wire_preamble_tool, false);
        assert_eq!(
            classified,
            ClassifiedTmlNativeToolsTurn::ToolCall {
                thinking_md: Some("Let me check main.py first.".to_string()),
                preamble_text: Some("Reading main.py.".to_string()),
                call: ParsedTmlNativeToolCall::Read {
                    path: "main.py".to_string(),
                    start_line: Some(1),
                    end_line: Some(20),
                },
            }
        );
        assert_eq!(classified.exo_channel(), Some(ExoChannel::Read));

        // Natural text completion (`0` tool calls) -> `FinalTextResponse` (`ExoChannel::Respond`)
        let wire_final = concat!(
            "<|message_model|><|content_thinking|>All tests pass.<|end_message|>",
            "<|message_model|><|content_text|>Fixed the parser bug and verified with pytest.<|end_message|>",
            "<|content_model_end_sampling|>",
        );
        let final_turn = classify_tml_native_tools_wire_turn(wire_final, false);
        assert_eq!(
            final_turn,
            ClassifiedTmlNativeToolsTurn::FinalTextResponse {
                thinking_md: Some("All tests pass.".to_string()),
                response_text: "Fixed the parser bug and verified with pytest.".to_string(),
            }
        );
        assert_eq!(final_turn.exo_channel(), Some(ExoChannel::Respond));

        // Empty text with `0` tool calls -> `FormatError`
        let wire_empty = "<|message_model|><|content_thinking|>hmm<|end_message|><|message_model|><|content_text|>   \n <|end_message|>";
        assert!(matches!(
            classify_tml_native_tools_wire_turn(wire_empty, false),
            ClassifiedTmlNativeToolsTurn::FormatError { .. }
        ));

        // > 1 tool calls -> `FormatError`
        let wire_two = concat!(
            "<|message_model|><|content_thinking|>do two<|end_message|>",
            r#"<|message_model|>read<|content_invoke_tool_json|>{"path":"a.py"}<|end_message|>"#,
            r#"<|message_model|>read<|content_invoke_tool_json|>{"path":"b.py"}<|end_message|>"#,
        );
        assert!(matches!(
            classify_tml_native_tools_wire_turn(wire_two, false),
            ClassifiedTmlNativeToolsTurn::FormatError { detail } if detail.contains("found 2 tool calls")
        ));

        // Unknown tool name -> `FormatError`
        let wire_unknown = concat!(
            "<|message_model|><|content_thinking|>try python<|end_message|>",
            r#"<|message_model|>python<|content_invoke_tool_json|>{"name":"python","args":{"source":"1+1"}}<|end_message|>"#,
        );
        assert!(matches!(
            classify_tml_native_tools_wire_turn(wire_unknown, false),
            ClassifiedTmlNativeToolsTurn::FormatError { detail } if detail.contains("Unknown tool 'python'")
        ));

        // Malformed / truncated JSON -> `FormatError`
        let wire_malformed = concat!(
            "<|message_model|><|content_thinking|>cut<|end_message|>",
            r#"<|message_model|>bash<|content_invoke_tool_json|>{"name":"bash","args":{"command":"ls"<|end_message|>"#,
        );
        let err_turn = classify_tml_native_tools_wire_turn(wire_malformed, false);
        assert!(err_turn.render_user_retry_prompt().is_some());

        // Reversed line bounds -> `FormatError`
        assert!(parse_tml_native_tool_call_with_header(
            "read",
            r#"{"path":"a.py","start_line":20,"end_line":10}"#
        )
        .is_err());
    }
}
