//! `Inkling-2-Mini` / `Exo` `15`-token Parent-Hub Special-Token ISA (`13` outbound single-token
//! `ExoChannel` opcodes `< 200_058` + `2` cloned inbound `ExoRoleEnvelope` tokens `Child=200_042` &
//! `Parent=200_044`), Option C gear-shift wire couplers, `ExoForkKind`, and `4`-token collared SWA
//! splice descriptors (`200_054` reserved as `TOK_IMAGE_PLACEHOLDER`).

pub mod flight_types;
pub mod inject;
pub mod lab_bridge;
pub mod resource_profile;
pub mod tml_native_bash;
pub mod tml_native_tools;
pub mod tml_v0;

pub use tml_native_bash::{
    check_tml_native_bash_submission, classify_tml_native_bash_turn,
    encode_tml_native_bash_invoke_payload, format_tml_native_bash_observation_json,
    jinja2_tojson_string, parse_tml_native_bash_invoke_payload_with_header,
    render_tml_native_bash_instance_prompt, scan_tml_bash_command_loci, TmlBashAssistantBlock,
    TmlBashCommandAnchorScanner, TmlBashCommandLoci, TmlBashCommandTokenHit,
    TmlBashFormatErrorReason, TmlBashTurnOutcome, TmlBashTurnParse, TmlSystemUnameInfo,
    TML_NATIVE_BASH_DEFAULT_TIMEOUT_MS, TML_NATIVE_BASH_ENV_VARS,
    TML_NATIVE_BASH_MAX_CONSECUTIVE_FORMAT_ERRORS, TML_NATIVE_BASH_OBS_HEAD_TAIL_CHARS,
    TML_NATIVE_BASH_OBS_TRUNCATE_CHARS, TML_NATIVE_BASH_SUBMIT_SENTINEL,
    TML_NATIVE_BASH_SYSTEM_PROMPT, TML_NATIVE_BASH_TOOL_DECLARE_JSON, TOK_H200K_BASH_NAME,
};
pub use tml_native_tools::{
    classify_tml_native_tools_blocks, classify_tml_native_tools_spans,
    classify_tml_native_tools_wire_turn, encode_tml_native_tool_invoke_payload,
    parse_tml_native_tool_call_with_header, render_tml_native_tools_declarations_json,
    render_tml_native_tools_retry_prompt, render_tml_native_tools_system_prompt,
    ClassifiedTmlNativeToolsTurn, ParsedTmlNativeToolCall, TmlNativeToolKind,
    LEGAL_TML_NATIVE_TOOLS_EXO_CHANNELS, TML_NATIVE_TOOLS_MAX_CONSECUTIVE_FORMAT_ERRORS,
    TML_NATIVE_TOOLS_SYSTEM_PROMPT, TML_NATIVE_TOOLS_TOOL_DECLARE_JSON,
};

pub use flight_types::{
    CartridgeRequestSpec, DeflateSelector, DeflateTurnResolution, DeflationBasisSource,
    ExportedWorkspacePatch, FlightTurnSelector, PatchExportOrigin, PostExecYieldPolicy,
    SidecarExportTarget, WorkerEndpointSpec,
};
pub use inject::{
    ExoAssistantTurnSpec, ExoGuidedPayloadInput, ExoGuidedReplayWireSpec, ExoGuidedTurnMode,
    ExoSeededThinkWireSpec, ExoTurnActuationWire, ExoTurnOrigin, ThinkStem,
};
pub use lab_bridge::{
    AnchorExecVerdict, CaptureSpecItem, CaptureSpecManifest, D1AnchorKind, D1ExperimentArm,
    EpisodeH0Verdict, EpisodeLineageKey, ExoAnchorKind, HabitatKlResult,
    HippocraticPreflightReport, NamedTokenSpan, ParquetSafetensorsBundlePaths, PatchEvalArmSpec,
    PatchEvalArmWeights, PatchEvalPromptItem, PatchEvalSpecManifest, PatchEvalTargetSpec,
    ProcessExitState, RepoSlug, RouteScoreDomain, TrajectoryRole, WorkspaceMutationState,
    DEEPSWE_MULTI_SEGMENT_REPO_PREFIXES,
};
pub use resource_profile::{
    FlightBreakpointPolicy, HardwareProfilePreset, ResourceProfileError, RunResourceProfile,
    DEFAULT_HARD_FOLD_CONTEXT_TOKENS, DEFAULT_MAX_ORIENT_THINKING_TOKENS,
    DEFAULT_SOFT_FOLD_CONTEXT_TOKENS,
};
pub use tml_v0::{
    decode_strict_json_object, is_valid_lowercase_sha256_hex, validate_framed_wire,
    ExoDeflatedSiblingsReply, ExoDeflatedSiblingsRequest, ExoIsaBranchSpec, ExoPlanGearShiftSpec,
    ExoSamplingParams, FramedWireTokens, KvSlotId, MilliScalar, InklingPlainBpeTokens, ReplaySuffixSpan,
    SnapshotId, TmlReasoningEffort, TmlRouteTag, TokenFramingError, Visit41DeflationWireSpec,
    DEFAULT_DEFLATED_SIBLING_GAMMA, DEFAULT_DEFLATED_SIBLING_STEM_TOKENS,
    DEFAULT_EXO_MAX_TURN_TOKENS, DEFAULT_MAX_RUT_LAG, INKLING_2_MINI_HIDDEN_SIZE,
    INKLING_COLLAR_TOKENS, INKLING_NATURAL_VOCAB_LIMIT, INKLING_SWA_WINDOW_TOKENS,
    INKLING_UNPADDED_VOCAB_SIZE, INKLING_VOCAB_SIZE, MAX_DEFLATED_SIBLINGS,
    MAX_DEFLATED_SIBLING_STEM_TOKENS, TOK_CONTENT_IMAGE,
    TOK_CONTENT_TEXT, TOK_CONTENT_THINKING, TOK_CONTENT_TOOL_ERROR, TOK_CONTENT_XML,
    TOK_END_MESSAGE, TOK_IMAGE_PLACEHOLDER, TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT,
    TOK_MESSAGE_MODEL, TOK_MESSAGE_SYSTEM, TOK_MESSAGE_TOOL, TOK_MESSAGE_USER,
    TOK_MODEL_END_SAMPLING,
};

use crate::CartridgeBank;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Encoding selected for the Byte-0 tool declarations, branch grammars and strict decoders.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExoWireProfile {
    #[default]
    #[serde(alias = "legacy_json", alias = "legacy-json")]
    LegacyJson,
    #[serde(alias = "native_sympathetic", alias = "native-sympathetic")]
    NativeSympathetic,
    #[serde(alias = "tml_native_bash", alias = "tml-native-bash")]
    TmlNativeBash,
    #[serde(alias = "tml_native_tools", alias = "tml-native-tools")]
    TmlNativeTools,
}

impl ExoWireProfile {
    /// True for the `15`-token `ExoChannel` Special-Token ISA profiles (`LegacyJson` and `NativeSympathetic`);
    /// `false` for stock first-party `tml_v0` [`Self::TmlNativeBash`] and [`Self::TmlNativeTools`].
    #[inline]
    #[must_use]
    pub const fn uses_exo_15_opcode_isa(self) -> bool {
        match self {
            Self::LegacyJson | Self::NativeSympathetic => true,
            Self::TmlNativeBash | Self::TmlNativeTools => false,
        }
    }

    /// True when `<|content_thinking|>` applies `MarkdownDoc::GENERATION_LARK` masking;
    /// `false` on [`Self::TmlNativeBash`] and [`Self::TmlNativeTools`], which sample unconstrained natural BPE (`< 199_998`).
    #[inline]
    #[must_use]
    pub const fn constrains_thinking_markdown(self) -> bool {
        match self {
            Self::LegacyJson | Self::NativeSympathetic => true,
            Self::TmlNativeBash | Self::TmlNativeTools => false,
        }
    }

    /// Canonical CLI kebab-case identifier for this profile.
    #[inline]
    #[must_use]
    pub const fn as_cli_str(self) -> &'static str {
        match self {
            Self::LegacyJson => "legacy-json",
            Self::NativeSympathetic => "native-sympathetic",
            Self::TmlNativeBash => "tml-native-bash",
            Self::TmlNativeTools => "tml-native-tools",
        }
    }

    /// Profile-default sampling parameters (`temperature = 1.0, min_p = 0.0` on [`Self::TmlNativeBash`]
    /// and [`Self::TmlNativeTools`] matching `Inkling-2-Mini` `generation_config.json`; `min_p = 0.02` on `Exo` ISA profiles).
    #[inline]
    #[must_use]
    pub const fn default_sampling_params(self) -> ExoSamplingParams {
        ExoSamplingParams::default_for_profile(self)
    }

    /// Profile-default `D1` decision anchors captured on live turns when no explicit override is set.
    #[inline]
    #[must_use]
    pub const fn default_capture_anchor_kinds(self) -> &'static [ExoAnchorKind] {
        match self {
            Self::LegacyJson | Self::NativeSympathetic => &[ExoAnchorKind::CotEndHandoff],
            Self::TmlNativeBash | Self::TmlNativeTools => &[
                ExoAnchorKind::CotEndHandoff,
                ExoAnchorKind::CommandHead,
                ExoAnchorKind::SubcommandHead,
            ],
        }
    }
}

impl std::str::FromStr for ExoWireProfile {
    type Err = &'static str;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw {
            "legacy-json" | "legacy_json" => Ok(Self::LegacyJson),
            "native-sympathetic" | "native_sympathetic" => Ok(Self::NativeSympathetic),
            "tml-native-bash" | "tml_native_bash" => Ok(Self::TmlNativeBash),
            "tml-native-tools" | "tml_native_tools" => Ok(Self::TmlNativeTools),
            _ => Err(
                "expected legacy-json, native-sympathetic, tml-native-bash, or tml-native-tools",
            ),
        }
    }
}

/// Sampled phase at which the worker exhausted its thinking budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExoThinkingPhase {
    ThinkingBody,
    PlanBody,
}

/// Terminal decoding and parsing result for an Exo turn attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoTurnTerminationKind {
    Clean,
    ThinkingBudgetForced,
    ThinkingBudgetAborted,
    PayloadTruncated,
    MalformedPayload,
}

/// Static Byte-0 `<|message_system|>tool_declare<|content_xml|>...<|end_message|>` JSON declaration
/// covering all `13` `ExoChannel` opcodes once per session (`0` KV-cache churn across state transitions;
/// byte-identical to `portia_exo::schema::render_exo_tool_declare_json()`).
pub const EXO_TOOL_DECLARE_XML: &str = concat!(
    r#"[{"description":"Execute shell command (e.g. pytest -q) in workspace.","name":"bash","parameters":{"properties":{"cmd":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["cmd"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Run verify_cmd and seal jj checkpoint.","name":"commit","parameters":{"properties":{"message":{"type":"string"},"verify_cmd":{"items":{"type":"string"},"type":"array"}},"required":["verify_cmd","message"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Apply exact old->new text edit or file write.","name":"edit","parameters":{"properties":{"edits":{"items":{"properties":{"new":{"type":"string"},"old":{"type":"string"},"path":{"type":"string"},"replace_all":{"type":"boolean"}},"required":["path","old","new"],"type":"object"},"type":"array"},"new":{"type":"string"},"old":{"type":"string"},"path":{"type":"string"},"replace_all":{"type":"boolean"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Stop and report mutually contradictory specification constraints.","name":"escalate","parameters":{"properties":{"blocker":{"type":"string"},"options":{"items":{"type":"string"},"type":"array"}},"required":["blocker","options"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Prune stale context spans via plain-text fold retention syntax (ctx.keep_goal()...build() or del ctx.t0..=t2).","name":"fold","parameters":{"description":"Plain-text fold script (ctx.keep_goal()...build() or del ctx.t0..=t2); emit script directly without JSON wrapper.","type":"string"},"type":"function"},"#,
    r#"{"description":"Spawn parallel jj-isolated subagents on disjoint owned_paths.","name":"fork","parameters":{"properties":{"kind":{"enum":["subtasks","helper","speculative"],"type":"string"},"subtasks":{"items":{"properties":{"boot_mode":{"properties":{"boot_trim_script":{"type":"string"},"mode":{"enum":["cached_clone","doorway_fresh"],"type":"string"}},"required":["mode"],"type":"object"},"contract":{"type":"string"},"effort":{"type":"string"},"name":{"type":"string"},"owned_paths":{"anyOf":[{"items":{"type":"string"},"type":"array"},{"enum":["*"],"type":"string"},{"properties":{"kind":{"enum":["unrestricted","prefixes"],"type":"string"},"paths":{"items":{"type":"string"},"type":"array"}},"required":["kind"],"type":"object"}]},"role_stance":{"enum":["coordinator","spec_tester","implementer","reviewer"],"type":"string"}},"required":["name","contract"],"type":"object"},"type":"array"}},"required":["subtasks"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Request shared component, contract clarification, or rebase from supervisor.","name":"msg_parent","parameters":{"properties":{"blocking":{"type":"boolean"},"intent":{"type":"string"},"sig":{"type":"string"},"symbol":{"type":"string"}},"required":["intent"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Send directive and optional path grants to active subagents.","name":"msg_subagent","parameters":{"properties":{"directive":{"type":"string"},"grant_paths":{"items":{"type":"string"},"type":"array"},"to":{"items":{"type":"string"},"type":"array"}},"required":["to","directive"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Execute stateful Python REPL cell.","name":"python","parameters":{"properties":{"source":{"type":"string"},"timeout_ms":{"type":"integer"}},"required":["source"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Read file line range or list directory entries.","name":"read","parameters":{"properties":{"hi":{"type":"integer"},"lo":{"type":"integer"},"path":{"type":"string"},"spans":{"items":{"properties":{"hi":{"type":"integer"},"lo":{"type":"integer"},"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"array"}},"type":"object"},"type":"function"},"#,
    r#"{"description":"Deliver final verified summary after green pytest or commit.","name":"respond","parameters":{"properties":{"changed_paths":{"items":{"type":"string"},"type":"array"},"summary":{"type":"string"}},"required":["summary"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Restore jj workspace to prior checkpoint and crop dead-end turns.","name":"rewind","parameters":{"properties":{"lesson":{"type":"string"},"to_turn":{"type":"string"}},"required":["to_turn","lesson"],"type":"object"},"type":"function"},"#,
    r#"{"description":"Regex search across workspace files.","name":"rg","parameters":{"properties":{"case_insensitive":{"type":"boolean"},"context_lines":{"type":"integer"},"glob":{"type":"string"},"max_hits":{"type":"integer"},"offset":{"type":"integer"},"pat":{"type":"string"},"path":{"type":"string"}},"required":["pat"],"type":"object"},"type":"function"}]"#,
);

/// Compact Byte-0 kernel reference card paired with [`EXO_TOOL_DECLARE_XML`].
pub const DEFAULT_EXO_KERNEL_CARD: &str = concat!(
    "Exo Parent-Hub Actor-VM (`jj` colocated workspace, 1024-tok SWA + 8 Global hubs). All 13 opcodes above are live single-token channels.\n",
    "- `read`: `{\"path\":\"dir_or_file\",\"lo\":1,\"hi\":80}` or `{\"spans\":[...]}` | `rg`: `{\"pat\":\"...\",\"path\":\".\"}`\n",
    "- `bash`: `{\"cmd\":\"<test_or_build_cmd>\"}` | `python`: per-actor Python REPL statements | `edit`: `{\"path\":\"...\",\"old\":\"...\",\"new\":\"...\"}`\n",
    "- `fold`: plain-text retention script (`ctx.keep_goal().h2(\"Title\",\"...\").pin_file(\"src/lib.ext\",1,60).keep_last_turns(3).build()` or `del ctx.t0..=t2`; evict superseded same-path `read`s while sealed `edit`/`commit` receipts persist automatically)\n",
    "- `commit`: `{\"verify_cmd\":[\"pytest\",\"-q\"],\"message\":\"...\"}` (run repo test runner e.g. pytest / go test / cargo test / pnpm test to seal `jj` checkpoint) | `rewind`: `{\"to_turn\":\"t2\",\"lesson\":\"...\"}`\n",
    "- `fork`: `{\"subtasks\":[{\"name\":\"...\",\"role_stance\":\"implementer\",\"boot_mode\":{\"mode\":\"cached_clone\"},\"owned_paths\":[\"src/a\"],\"contract\":\"...\"}]}` | `msg_parent` / `msg_subagent`\n",
    "- `escalate`: `{\"blocker\":\"...\",\"options\":[...]}` | `respond`: `{\"summary\":\"...\",\"changed_paths\":[...]}`"
);

/// Canonical `13`-opcode single-token `<|content_invoke_tool_{op}|>` ISA (`< 200_058`,
/// `200_054` reserved as `TOK_IMAGE_PLACEHOLDER`, zero vocabulary resize).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoChannel {
    Fork = 200_039,
    Bash = 200_040,
    Rewind = 200_041,
    MsgSubagent = 200_046,
    MsgParent = 200_047,
    Respond = 200_048,
    Read = 200_050,
    Rg = 200_051,
    Edit = 200_052,
    Commit = 200_053,
    Escalate = 200_055,
    Fold = 200_056,
    Python = 200_057,
}

impl ExoChannel {
    pub const ALL: [Self; 13] = [
        Self::Fork,
        Self::Bash,
        Self::Rewind,
        Self::MsgSubagent,
        Self::MsgParent,
        Self::Respond,
        Self::Read,
        Self::Rg,
        Self::Edit,
        Self::Commit,
        Self::Escalate,
        Self::Fold,
        Self::Python,
    ];

    #[must_use]
    pub const fn const_eq(self, other: Self) -> bool {
        (self as u32) == (other as u32)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fork => "fork",
            Self::Bash => "bash",
            Self::Rewind => "rewind",
            Self::MsgSubagent => "msg_subagent",
            Self::MsgParent => "msg_parent",
            Self::Respond => "respond",
            Self::Read => "read",
            Self::Rg => "rg",
            Self::Edit => "edit",
            Self::Commit => "commit",
            Self::Escalate => "escalate",
            Self::Fold => "fold",
            Self::Python => "python",
        }
    }

    #[must_use]
    pub fn parse_flexible(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fork" => Some(Self::Fork),
            "bash" => Some(Self::Bash),
            "rewind" => Some(Self::Rewind),
            "msg_subagent" => Some(Self::MsgSubagent),
            "msg_parent" => Some(Self::MsgParent),
            "respond" => Some(Self::Respond),
            "read" => Some(Self::Read),
            "rg" => Some(Self::Rg),
            "edit" => Some(Self::Edit),
            "commit" => Some(Self::Commit),
            "escalate" => Some(Self::Escalate),
            "fold" => Some(Self::Fold),
            "python" => Some(Self::Python),
            _ => None,
        }
    }

    /// Physical `Inkling-2-Mini` token ID (`< 200_058`; `200_054` skipped for `image_token`).
    #[must_use]
    pub const fn token_id(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_token_id(tid: u32) -> Option<Self> {
        match tid {
            200_039 => Some(Self::Fork),
            200_040 => Some(Self::Bash),
            200_041 => Some(Self::Rewind),
            200_046 => Some(Self::MsgSubagent),
            200_047 => Some(Self::MsgParent),
            200_048 => Some(Self::Respond),
            200_050 => Some(Self::Read),
            200_051 => Some(Self::Rg),
            200_052 => Some(Self::Edit),
            200_053 => Some(Self::Commit),
            200_055 => Some(Self::Escalate),
            200_056 => Some(Self::Fold),
            TOK_INVOKE_TOOL_TEXT => Some(Self::Python),
            _ => None,
        }
    }

    #[must_use]
    pub const fn token_str(self) -> &'static str {
        match self {
            Self::Fork => "<|content_invoke_tool_fork|>",
            Self::Bash => "<|content_invoke_tool_bash|>",
            Self::Rewind => "<|content_invoke_tool_rewind|>",
            Self::MsgSubagent => "<|content_invoke_tool_msg_subagent|>",
            Self::MsgParent => "<|content_invoke_tool_msg_parent|>",
            Self::Respond => "<|content_invoke_tool_respond|>",
            Self::Read => "<|content_invoke_tool_read|>",
            Self::Rg => "<|content_invoke_tool_rg|>",
            Self::Edit => "<|content_invoke_tool_edit|>",
            Self::Commit => "<|content_invoke_tool_commit|>",
            Self::Escalate => "<|content_invoke_tool_escalate|>",
            Self::Fold => "<|content_invoke_tool_fold|>",
            Self::Python => "<|content_invoke_tool_text|>",
        }
    }

    /// Original `<|unused_2000XX|>` string rewritten in `tokenizer.json` (`None` on native `Python`).
    #[must_use]
    pub const fn original_unused_str(self) -> Option<&'static str> {
        match self {
            Self::Fork => Some("<|unused_200039|>"),
            Self::Bash => Some("<|unused_200040|>"),
            Self::Rewind => Some("<|unused_200041|>"),
            Self::MsgSubagent => Some("<|unused_200046|>"),
            Self::MsgParent => Some("<|unused_200047|>"),
            Self::Respond => Some("<|unused_200048|>"),
            Self::Read => Some("<|unused_200050|>"),
            Self::Rg => Some("<|unused_200051|>"),
            Self::Edit => Some("<|unused_200052|>"),
            Self::Commit => Some("<|unused_200053|>"),
            Self::Escalate => Some("<|unused_200055|>"),
            Self::Fold => Some("<|unused_200056|>"),
            Self::Python => None,
        }
    }

    /// Untied `unembed.weight` donor token ID (`200_049` JSON for the `11` JSON opcodes;
    /// `200_057` `TOK_INVOKE_TOOL_TEXT` for `Fold` and `Python`).
    #[must_use]
    pub const fn unembed_donor_token_id(self) -> u32 {
        match self {
            Self::Fold | Self::Python => TOK_INVOKE_TOOL_TEXT,
            Self::Fork
            | Self::Bash
            | Self::Rewind
            | Self::MsgSubagent
            | Self::MsgParent
            | Self::Respond
            | Self::Read
            | Self::Rg
            | Self::Edit
            | Self::Commit
            | Self::Escalate => TOK_INVOKE_TOOL_JSON,
        }
    }

    /// Input `embed.weight` donor token ID (`Fold` and `Python` share `<|content_invoke_tool_text|>`
    /// `200_057` so `W_0`'s next-token prior aligns with Python-AST `ctx.` builder syntax rather than
    /// `200_004` `'I'` conversational prose).
    #[must_use]
    pub const fn embed_donor_token_id(self) -> u32 {
        match self {
            Self::Fold | Self::Python => TOK_INVOKE_TOOL_TEXT,
            Self::Fork
            | Self::Bash
            | Self::Rewind
            | Self::MsgSubagent
            | Self::MsgParent
            | Self::Respond
            | Self::Read
            | Self::Rg
            | Self::Edit
            | Self::Commit
            | Self::Escalate => TOK_INVOKE_TOOL_JSON,
        }
    }

    /// Profile-aware input `embed.weight` donor token ID.
    ///
    /// `LegacyJson` reuses [`Self::embed_donor_token_id`] (`200_049` `TOK_INVOKE_TOOL_JSON` for the
    /// `11` JSON opcodes, `200_057` `TOK_INVOKE_TOOL_TEXT` for `Fold` and `Python`).
    /// `NativeSympathetic` selects `200_057` `TOK_INVOKE_TOOL_TEXT` for **all `13`** channels because
    /// the native coding toolset emits plain-text / CLI / patch / fold syntax instead of JSON objects.
    #[must_use]
    pub const fn embed_donor_token_id_for_profile(self, profile: ExoWireProfile) -> u32 {
        match profile {
            ExoWireProfile::LegacyJson
            | ExoWireProfile::TmlNativeBash
            | ExoWireProfile::TmlNativeTools => self.embed_donor_token_id(),
            ExoWireProfile::NativeSympathetic => TOK_INVOKE_TOOL_TEXT,
        }
    }

    #[must_use]
    pub const fn semantic_tint_word(self) -> &'static str {
        match self {
            Self::Fork => "fork",
            Self::Bash => "bash",
            Self::Rewind => "undo",
            Self::MsgSubagent => "dispatch",
            Self::MsgParent => "escalate",
            Self::Respond => "reply",
            Self::Read => "read",
            Self::Rg => "grep",
            Self::Edit => "edit",
            Self::Commit => "commit",
            Self::Escalate => "conflict",
            Self::Fold => "ctx",
            Self::Python => "python",
        }
    }

    /// True for the `11` JSON-object opcodes (`false` on text-mode `Fold` and `Python`).
    #[must_use]
    pub const fn uses_json_payload(self) -> bool {
        match self {
            Self::Fold | Self::Python => false,
            Self::Fork
            | Self::Bash
            | Self::Rewind
            | Self::MsgSubagent
            | Self::MsgParent
            | Self::Respond
            | Self::Read
            | Self::Rg
            | Self::Edit
            | Self::Commit
            | Self::Escalate => true,
        }
    }

    #[must_use]
    pub const fn plan_bank(self) -> CartridgeBank {
        CartridgeBank::ExoPlan(self)
    }

    #[must_use]
    pub const fn payload_bank(self) -> CartridgeBank {
        CartridgeBank::ExoPayload(self)
    }
}

impl fmt::Display for ExoChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parent-Hub message role envelopes (`200_000..200_003` native + `Child=200_042` & `Parent=200_044` cloned).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoRoleEnvelope {
    User = 200_000,
    Model = 200_001,
    System = 200_002,
    Tool = 200_003,
    Child = 200_042,
    Parent = 200_044,
}

impl ExoRoleEnvelope {
    pub const ALL: [Self; 6] = [
        Self::User,
        Self::Model,
        Self::System,
        Self::Tool,
        Self::Child,
        Self::Parent,
    ];

    pub const CLONED: [Self; 2] = [Self::Child, Self::Parent];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Model => "model",
            Self::System => "system",
            Self::Tool => "tool",
            Self::Child => "child",
            Self::Parent => "parent",
        }
    }

    #[must_use]
    pub const fn token_id(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_token_id(tid: u32) -> Option<Self> {
        match tid {
            TOK_MESSAGE_USER => Some(Self::User),
            TOK_MESSAGE_MODEL => Some(Self::Model),
            TOK_MESSAGE_SYSTEM => Some(Self::System),
            TOK_MESSAGE_TOOL => Some(Self::Tool),
            200_042 => Some(Self::Child),
            200_044 => Some(Self::Parent),
            _ => None,
        }
    }

    #[must_use]
    pub const fn token_str(self) -> &'static str {
        match self {
            Self::User => "<|message_user|>",
            Self::Model => "<|message_model|>",
            Self::System => "<|message_system|>",
            Self::Tool => "<|message_tool|>",
            Self::Child => "<|message_child|>",
            Self::Parent => "<|message_parent|>",
        }
    }

    #[must_use]
    pub const fn original_unused_str(self) -> Option<&'static str> {
        match self {
            Self::User | Self::Model | Self::System | Self::Tool => None,
            Self::Child => Some("<|unused_200042|>"),
            Self::Parent => Some("<|unused_200044|>"),
        }
    }

    #[must_use]
    pub const fn donor_token_id(self) -> u32 {
        match self {
            Self::User | Self::Parent => TOK_MESSAGE_USER,
            Self::Model => TOK_MESSAGE_MODEL,
            Self::System => TOK_MESSAGE_SYSTEM,
            Self::Tool | Self::Child => TOK_MESSAGE_TOOL,
        }
    }

    #[must_use]
    pub const fn semantic_tint_word(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Model => "assistant",
            Self::System => "system",
            Self::Tool => "tool",
            Self::Child => "subagent",
            Self::Parent => "supervisor",
        }
    }
}

/// `FORK` subagent spawn topology and KV-boot discipline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoForkKind {
    #[default]
    Subtasks,
    Helper,
    Speculative,
}

impl ExoForkKind {
    #[must_use]
    pub const fn uses_doorway_fresh_boot(self) -> bool {
        match self {
            Self::Subtasks | Self::Helper => true,
            Self::Speculative => false,
        }
    }
}

/// `48`-visit KV-cache splice regime for `FOLD` and `REWIND`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExoSpliceRegime {
    TipOfPhaseExact,
    InteriorCollaredSplice,
}

/// `4`-token `ShortConv`-collared KV splice coordinates passed across `WorkerRequest::SpliceKvSlot`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Collar4SpliceWireSpec {
    pub regime: ExoSpliceRegime,
    pub prefix_unchanged_tokens: usize,
    pub old_suffix_start_token: usize,
    pub new_suffix_start_token: usize,
    pub collar_tokens: usize,
}

/// Quantitative splice telemetry receipt returned by the `48`-visit worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ExoSpliceReceipt {
    pub regime: ExoSpliceRegime,
    pub prefix_unchanged_tokens: usize,
    pub old_suffix_start_token: usize,
    pub new_suffix_start_token: usize,
    pub collar_recompute_tokens: usize,
    pub tokens_saved: usize,
}
