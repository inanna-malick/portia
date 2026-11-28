//! Explicit algebraic wire-format AST (`WireCodecAst`) and `frunk_core::hlist` (`HCons` / `HNil`)
//! typed toolbelt composition (`Declare == Lark == Encode == Decode == Proptest`, `0` raw grammar strings).

macro_rules! native_surface {
    ($req:ty, $ast:expr, $syntax:expr) => {
        fn wire_ast() -> WireCodecAst {
            $ast
        }
        fn compile_grammar() -> Result<GrammarCartridgeSpec, HarnessInternalError> {
            <Self as WireFormatCodec<$req>>::wire_ast().grammar(<$req>::CHANNEL)
        }
        fn render_synopsis(channel: ExoChannel, description: &'static str) -> String {
            format!("- `{channel}` — {}: {description}", $syntax)
        }
    };
}

mod body;
mod cli;
mod files;
mod grammar;
pub mod hlist_toolset;
mod sections;
mod toolbelts;

pub use body::{RawCommandCodec, UnescapedBodyCodec};
pub use cli::{GitTrailerCodec, PosixCliFlagsCodec};
pub use files::{ConflictPatchCodec, FileLocusCodec};
pub(super) use sections::validate_boot_trim;
pub use sections::{FluentFoldCodec, MarkdownSectionCodec};
pub use toolbelts::{LegacyJsonToolset, NativeCodingToolset, ReviewerReadOnlyToolset};

pub use hlist_toolset::{
    CompiledChannelWire, JsonObjectCodec, JsonTool, ToolsetHList, TypedChannelTool, WireFormatCodec,
};

use super::ExoToolSpec;
use super::SchemaNode;
use crate::error::{HarnessInternalError, ModelVisibleToolError};
use crate::types::*;
use portia_core::{exo::ExoChannel, GrammarCartridgeSpec};
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

type WireResult<T> = Result<T, ModelVisibleToolError>;

fn invalid(channel: ExoChannel, detail: impl ToString) -> ModelVisibleToolError {
    ModelVisibleToolError::IllegalToolCall {
        tool: channel.to_string(),
        detail: detail.to_string(),
    }
}

fn text(channel: ExoChannel, value: &str) -> WireResult<&str> {
    if value.contains('\0') || value.is_empty() {
        Err(invalid(channel, "expected non-empty, NUL-free text"))
    } else {
        Ok(value)
    }
}

fn number<T: std::str::FromStr>(channel: ExoChannel, raw: &str) -> WireResult<T> {
    if raw.bytes().all(|byte| byte.is_ascii_digit()) {
        if let Ok(value) = raw.parse() {
            return Ok(value);
        }
    }
    Err(invalid(
        channel,
        "expected an unsigned decimal integer in range",
    ))
}

fn nonempty<T>(channel: ExoChannel, items: Vec<T>) -> WireResult<NonEmptyVec<T>> {
    NonEmptyVec::try_new(items).map_err(|err| invalid(channel, err))
}

fn quote_path(path: &WorkspaceRelPath) -> String {
    let raw = path.as_str();
    if raw.starts_with('"') || raw.contains([',', ':', '\n', '\r']) || raw.trim() != raw {
        serde_json::Value::String(raw.to_owned()).to_string()
    } else {
        raw.to_owned()
    }
}

pub(crate) fn strict_rel_path(raw: &str, field: &str) -> WireResult<WorkspaceRelPath> {
    if raw.split('/').any(|segment| segment.trim() != segment) {
        return Err(ModelVisibleToolError::InvalidToolJson {
            detail: format!("workspace path {field:?} must not have whitespace at segment edges"),
        });
    }
    Ok(WorkspaceRelPath::new(raw)?)
}

fn literal_path(raw: &str) -> WireResult<WorkspaceRelPath> {
    let prefix = if raw.starts_with(char::is_whitespace) {
        "./"
    } else {
        ""
    };
    let suffix = if raw.ends_with(char::is_whitespace) {
        "/"
    } else {
        ""
    };
    Ok(WorkspaceRelPath::new(format!("{prefix}{raw}{suffix}"))?)
}

fn take_quoted(channel: ExoChannel, raw: &mut &str) -> WireResult<String> {
    let mut strings = serde_json::Deserializer::from_str(raw).into_iter::<String>();
    let value = strings
        .next()
        .ok_or_else(|| invalid(channel, "missing quoted value"))?
        .map_err(|err| invalid(channel, format!("invalid quoted value: {err}")))?;
    *raw = &raw[strings.byte_offset()..];
    Ok(value)
}

fn take_path(channel: ExoChannel, raw: &mut &str) -> WireResult<WorkspaceRelPath> {
    if raw.starts_with('"') {
        literal_path(&take_quoted(channel, raw)?)
    } else {
        let end = raw.find([',', ':', '\r', '\n']).unwrap_or(raw.len());
        let (value, rest) = raw.split_at(end);
        if value.trim() != value {
            return Err(invalid(
                channel,
                "quote paths with leading or trailing whitespace",
            ));
        }
        *raw = rest;
        literal_path(value)
    }
}

fn path_field(channel: ExoChannel, mut raw: &str) -> WireResult<WorkspaceRelPath> {
    let path = take_path(channel, &mut raw)?;
    if raw.is_empty() {
        Ok(path)
    } else {
        Err(invalid(channel, "quote paths containing delimiters"))
    }
}

/// Only single-line metadata is escaped; source, patches and contract bodies never are.
fn field(value: &str) -> String {
    if value.starts_with('"') || value.contains(['\r', '\n']) {
        serde_json::Value::String(value.to_owned()).to_string()
    } else {
        value.to_owned()
    }
}

fn unfield(channel: ExoChannel, mut value: &str) -> WireResult<String> {
    if value.contains(['\r', '\n']) {
        return Err(invalid(channel, "quote and escape line breaks in metadata"));
    }
    let decoded = if value.starts_with('"') {
        let decoded = take_quoted(channel, &mut value)?;
        if !value.is_empty() {
            return Err(invalid(
                channel,
                "expected end of field after closing quote",
            ));
        }
        decoded
    } else {
        value.to_owned()
    };
    text(channel, &decoded)?;
    Ok(decoded)
}

fn take_line<'a>(channel: ExoChannel, raw: &mut &'a str) -> WireResult<&'a str> {
    let (line, tail) = raw
        .split_once('\n')
        .ok_or_else(|| invalid(channel, "expected newline"))?;
    *raw = tail;
    Ok(line)
}

/// File-span locus wire parameters (`path[:lo[-hi]]`, optional comma-separated multi-span bound).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileLocusSpec {
    pub allow_line_range: bool,
    pub max_spans: NonZeroUsize,
}

/// Raw un-escaped command-line wire parameters (`<cmd>` up to `<|model_end_sampling|>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawCommandSpec {
    pub allow_multiline: bool,
    pub max_bytes: NonZeroUsize,
}

/// Arity of a single POSIX CLI flag inside [`CliFlagsSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CliFlagArity {
    Switch,
    UsizeArg,
    GlobArg,
}

/// Typed POSIX CLI flag descriptor (`0` shell execution, `shlex`-tokenized argv).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliFlagSpec {
    pub short: Option<char>,
    pub long: String,
    pub arity: CliFlagArity,
    pub help: String,
}

/// Typed POSIX CLI flag + positional argument grammar (`e.g. rg [-F] [-i] [-C N] [-g GLOB] <pat> [path]`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliFlagsSpec {
    pub flags: Vec<CliFlagSpec>,
    pub min_positionals: usize,
    pub max_positionals: usize,
}

/// Column-0-preserving Git conflict-marker patch parameters (`path[:lo-hi]\n<<<<<<<\n...\n=======\n...\n>>>>>>>`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConflictPatchSpec {
    pub marker_len: NonZeroUsize,
    pub max_hunks: NonZeroUsize,
    pub allow_line_hint: bool,
}

/// Git-style subject + typed `key: value` trailer block (`Commit` w/ `verify:` argv).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrailerBlockSpec {
    pub required_trailers: Vec<String>,
    pub optional_trailers: Vec<String>,
}

/// Markdown `## header | k: v` section grammar (`Fork` subagent commissions).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionHeaderSpec {
    pub required_attrs: Vec<String>,
    pub optional_attrs: Vec<String>,
    pub max_sections: NonZeroUsize,
}

/// Fluent builder-chain eDSL descriptor (`ctx.keep_goal().h2(...).pin_file(...).build()`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FluentChainSpec {
    pub receiver_ident: String,
    pub terminal_call: String,
}

/// Raw un-escaped prose / code body parameters (`Python`, `Respond`, `Msg*`, `Escalate`, `Rewind`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnescapedBodySpec {
    pub forbid_empty: bool,
    pub max_bytes: NonZeroUsize,
}

/// First-class algebraic wire-format sum type (`0` raw `&'static str` grammar bags).
///
/// Exhaustive matching (`#![deny(clippy::wildcard_enum_match_arm)]`) ensures every new wire
/// branch updates Byte-0 synopsis rendering, `.lark` lowering, and property testing in lockstep.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "spec", rename_all = "snake_case")]
pub enum WireCodecAst {
    /// Unconstrained generation, with payload validation on decode (legacy Python).
    Unconstrained,
    /// Held-Karp $2^N$ unordered JSON object (`JSON-Schema tools, Web APIs, structured DTOs`).
    JsonObject(SchemaNode),
    /// Compiler / traceback file-locus span (`path[:lo[-hi]]`).
    FileSpanLocus(FileLocusSpec),
    /// Raw un-escaped command line (`Bash`).
    RawCommandLine(RawCommandSpec),
    /// `shlex` POSIX flags + positional args (`Rg`).
    PosixCliFlags(CliFlagsSpec),
    /// Column-0-preserving conflict-marker multi-hunk patch (`Edit`).
    ConflictMarkerPatch(ConflictPatchSpec),
    /// Git commit subject + typed trailers (`Commit`).
    GitTrailerBlock(TrailerBlockSpec),
    /// Markdown `##` attributed section (`Fork`).
    MarkdownSection(SectionHeaderSpec),
    /// Fluent method-chain eDSL (`Fold`).
    FluentChain(FluentChainSpec),
    /// Raw un-escaped text or code body (`Python`, `Respond`, `Msg*`, `Escalate`, `Rewind`).
    UnescapedBody(UnescapedBodySpec),
}
