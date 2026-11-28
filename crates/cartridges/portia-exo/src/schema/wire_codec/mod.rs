//! Explicit algebraic wire-format AST (`WireCodecAst`) and `frunk_core::hlist` (`HCons` / `HNil`)
//! typed toolbelt composition (`Declare == Lark == Encode == Decode == Proptest`, `0` raw grammar strings).

pub mod hlist_toolset;

pub use hlist_toolset::{
    CompiledChannelWire, JsonObjectCodec, JsonTool, ToolsetHList, TypedChannelTool,
    WireFormatCodec,
};

use super::SchemaNode;
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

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
