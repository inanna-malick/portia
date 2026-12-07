//! Canonical `13`-opcode `ExoToolCall` sum types (`ExoChannel`), workspace capabilities
//! (`ActorId`, `WorkspaceLease`, `OwnedPathSet`), recursive `Fork` / supervision contracts
//! (`ForkBootMode`, `SubtaskSpec`), and typed tool request/outcome payloads.

use portia_core::exo::{ExoChannel, ExoForkKind, TmlReasoningEffort};
use portia_core::relay::protocol::InklingExoIsaProtocol;
use portia_core::{BoxedEnvError, EpisodeObservation, ExoRoleStance, ObservationWireChunk};
use serde::{Deserialize, Serialize};
use crate::error::ModelVisibleToolError;
pub use portia_sandbox::types::*;
pub use portia_sandbox::WorkspaceReportRequest as RespondRequest;

/// KV-cache boot discipline when spawning a child actor via `ExoChannel::Fork`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ForkBootMode {
    CachedClone {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        boot_trim_script: Option<String>,
    },
    #[default]
    DoorwayFresh,
}

/// Single isolated subagent commission inside [`ForkRequest`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubtaskSpec {
    pub name: String,
    #[serde(default)]
    pub role_stance: ExoRoleStance,
    #[serde(default)]
    pub boot_mode: ForkBootMode,
    pub owned_paths: OwnedPathSet,
    pub contract: String,
    #[serde(default, skip_serializing_if = "Option::is_none", with = "subtask_effort_serde")]
    pub effort: Option<TmlReasoningEffort>,
}

/// Bijective `SubtaskSpec.effort` wire codec: `None` -> omitted/`null`, `Some(eff)` -> the
/// `tml_v0` string leaf accepted by `REASONING_EFFORT_WIRE_PATTERN` (`"0"`, `"0.2"`, `"0.95"`),
/// instead of the bare `MilliScalar` integer (`200`) that no `.lark` rule or strict decoder admits.
mod subtask_effort_serde {
    use portia_core::exo::TmlReasoningEffort;
    use serde::{Deserialize, Deserializer, Serializer};

    /// Canonical wire spelling: presets keep their decimal scalar (`"0"` for [`TmlReasoningEffort::NONE`]).
    fn to_wire(effort: TmlReasoningEffort) -> String {
        if effort == TmlReasoningEffort::NONE {
            "0".to_string()
        } else {
            effort.to_string()
        }
    }

    /// Preset label / `[0, 1)` decimal string / JSON float in `[0.0, 1.0)` / legacy `MilliScalar` `u16`.
    fn from_wire<E: serde::de::Error>(raw: &serde_json::Value) -> Result<TmlReasoningEffort, E> {
        const EXPECTED: &str =
            "fork subtask effort must be a tml_v0 preset (none|minimal|low|medium|high|xhigh), a \
             decimal string in [0, 1), a JSON float in [0.0, 1.0), or a legacy milli scalar in 0..1000";
        match raw {
            serde_json::Value::String(text) => TmlReasoningEffort::parse_preset_or_decimal(text)
                .ok_or_else(|| {
                    E::custom(format!("invalid fork subtask effort {text:?}; {EXPECTED}"))
                }),
            serde_json::Value::Number(num) => {
                if let Some(milli) = num.as_u64() {
                    // Legacy `MilliScalar` integer (`Some(LOW)` used to serialize as `200`).
                    let milli = u16::try_from(milli)
                        .ok()
                        .and_then(TmlReasoningEffort::from_milli)
                        .ok_or_else(|| {
                            E::custom(format!("invalid fork subtask effort {milli}; {EXPECTED}"))
                        })?;
                    return Ok(milli);
                }
                let scalar = num
                    .as_f64()
                    .filter(|v| v.is_finite() && (0.0..1.0).contains(v))
                    .ok_or_else(|| {
                        E::custom(format!("invalid fork subtask effort {num}; {EXPECTED}"))
                    })?;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let rounded = (scalar * 1_000.0).round() as u16;
                TmlReasoningEffort::from_milli(rounded)
                    .ok_or_else(|| E::custom(format!("invalid fork subtask effort {num}; {EXPECTED}")))
            }
            other => Err(E::custom(format!(
                "invalid fork subtask effort {other:?}; {EXPECTED}"
            ))),
        }
    }

    pub(super) fn serialize<S: Serializer>(
        effort: &Option<TmlReasoningEffort>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match effort {
            None => serializer.serialize_none(),
            Some(eff) => serializer.serialize_str(&to_wire(*eff)),
        }
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<TmlReasoningEffort>, D::Error> {
        let raw = Option::<serde_json::Value>::deserialize(deserializer)?;
        match raw {
            None | Some(serde_json::Value::Null) => Ok(None),
            Some(value) => from_wire(&value).map(Some),
        }
    }
}

impl SubtaskSpec {
    /// Resolve the effective child [`TmlReasoningEffort`] for this subtask against `parent_effort`,
    /// defaulting to `parent_effort` when `self.effort` is `None` and rejecting an explicit
    /// `effort` override on [`ForkBootMode::CachedClone`] because `Thinking effort level:` is
    /// fixed near Byte-0 of the cloned KV slot.
    pub fn resolve_child_effort(
        &self,
        parent_effort: TmlReasoningEffort,
    ) -> Result<TmlReasoningEffort, ModelVisibleToolError> {
        match (&self.boot_mode, self.effort) {
            (ForkBootMode::DoorwayFresh, Some(explicit)) => Ok(explicit),
            (ForkBootMode::DoorwayFresh | ForkBootMode::CachedClone { .. }, None) => {
                Ok(parent_effort)
            }
            (ForkBootMode::CachedClone { .. }, Some(explicit)) => {
                Err(ModelVisibleToolError::CachedCloneEffortOverride {
                    subtask: self.name.clone(),
                    requested_effort: explicit,
                })
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkRequest {
    pub kind: ExoForkKind,
    pub subtasks: NonEmptyVec<SubtaskSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsgSubagentRequest {
    pub to: NonEmptyVec<ActorId>,
    pub directive: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub grant_paths: Vec<WorkspaceRelPath>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MsgParentRequest {
    pub intent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sig: Option<String>,
    #[serde(default)]
    pub blocking: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EscalateRequest {
    pub blocker: String,
    pub options: NonEmptyVec<String>,
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FoldRequest {
    pub script: String,
}


/// Canonical `13`-opcode validated tool call decoded from `InklingExoIsaProtocol`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "channel", content = "args", rename_all = "snake_case")]
pub enum ExoToolCall {
    Read(ReadRequest),
    Rg(RgRequest),
    Edit(EditRequest),
    Bash(BashRequest),
    Python(PythonRequest),
    Fold(FoldRequest),
    Commit(CommitRequest),
    Rewind(RewindRequest),
    Fork(ForkRequest),
    MsgSubagent(MsgSubagentRequest),
    MsgParent(MsgParentRequest),
    Escalate(EscalateRequest),
    Respond(RespondRequest),
}

impl ExoToolCall {
    #[must_use]
    pub const fn channel(&self) -> ExoChannel {
        match self {
            Self::Read(_) => ExoChannel::Read,
            Self::Rg(_) => ExoChannel::Rg,
            Self::Edit(_) => ExoChannel::Edit,
            Self::Bash(_) => ExoChannel::Bash,
            Self::Python(_) => ExoChannel::Python,
            Self::Fold(_) => ExoChannel::Fold,
            Self::Commit(_) => ExoChannel::Commit,
            Self::Rewind(_) => ExoChannel::Rewind,
            Self::Fork(_) => ExoChannel::Fork,
            Self::MsgSubagent(_) => ExoChannel::MsgSubagent,
            Self::MsgParent(_) => ExoChannel::MsgParent,
            Self::Escalate(_) => ExoChannel::Escalate,
            Self::Respond(_) => ExoChannel::Respond,
        }
    }
}

/// Structured execution outcome of an [`ExoToolCall`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum ExoToolOutcome {
    Ok {
        channel: ExoChannel,
        rendered_wire_body: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_code: Option<i32>,
        tracked_tree_mutated: bool,
        tracked_diff_nonempty_vs_base: bool,
        verification_passed: bool,
        touched_paths: Vec<WorkspaceRelPath>,
    },
    ModelError {
        channel: ExoChannel,
        error: ModelVisibleToolError,
    },
}

impl ExoToolOutcome {
    #[must_use]
    pub const fn channel(&self) -> ExoChannel {
        match self {
            Self::Ok { channel, .. } | Self::ModelError { channel, .. } => *channel,
        }
    }

    /// True when `self` is an `Ok` `Bash` or `Python` outcome whose process exited with status `0`,
    /// regardless of whether the process also mutated tracked files (`tracked_tree_mutated`).
    #[must_use]
    pub const fn command_succeeded(&self) -> bool {
        match self {
            Self::Ok {
                channel: ExoChannel::Bash | ExoChannel::Python,
                exit_code,
                verification_passed,
                ..
            } => matches!(exit_code, Some(0)) || *verification_passed,
            Self::Ok {
                channel:
                    ExoChannel::Fork
                    | ExoChannel::Rewind
                    | ExoChannel::MsgSubagent
                    | ExoChannel::MsgParent
                    | ExoChannel::Respond
                    | ExoChannel::Read
                    | ExoChannel::Rg
                    | ExoChannel::Edit
                    | ExoChannel::Commit
                    | ExoChannel::Escalate
                    | ExoChannel::Fold,
                ..
            }
            | Self::ModelError { .. } => false,
        }
    }

    /// Resolve the Rung-1.5 tool-observation prefill bank (`Prefill:ToolObsError` whenever
    /// `obs_tokens` carries `TOK_CONTENT_TOOL_ERROR (200_022)`, `self` is `ModelError`, or
    /// `exit_code` is `Some(rc)` with `rc != 0`; `Prefill:ToolObs` otherwise) without mutating a
    /// single wire token.
    #[must_use]
    pub fn observation_prefill_bank(&self, obs_tokens: Option<&portia_core::exo::FramedWireTokens>) -> portia_core::CartridgeBank {
        let has_tool_err_tok = obs_tokens.is_some_and(|toks| {
            toks.as_slice()
                .contains(&portia_core::exo::TOK_CONTENT_TOOL_ERROR)
        });
        let non_zero_rc = matches!(
            self,
            Self::Ok {
                exit_code: Some(rc),
                ..
            } if *rc != 0
        );
        let is_err = has_tool_err_tok || non_zero_rc || matches!(self, Self::ModelError { .. });
        portia_core::CartridgeBank::tool_observation(!is_err)
    }

    /// Format the `Plate 24B` inner body (`[t{turn} op={ch} kv={seq_len}]\n{body}`) shared across
    /// `Ok` (`<|content_text|>`) and `ModelError` (`<|content_tool_error|>`).
    #[must_use]
    pub fn format_plate24b_payload(&self, turn: TurnId, kv_seq_len: usize) -> String {
        let ch = self.channel().as_str();
        let raw_body = match self {
            Self::Ok {
                rendered_wire_body, ..
            } => normalize_exo_wire_body(rendered_wire_body),
            Self::ModelError { error, .. } => normalize_exo_wire_body(&error.to_string()),
        };
        if raw_body.is_empty() {
            format!("[{turn} op={ch} kv={kv_seq_len}]")
        } else {
            format!("[{turn} op={ch} kv={kv_seq_len}]\n{raw_body}")
        }
    }

    /// Format the complete `Plate 24B` wire envelope carrying the named tool channel:
    /// - `Ok`: `<|message_tool|>{ch}<|content_text|>[t{turn} op={ch} kv={seq_len}]\n{body}<|end_message|>`
    /// - `ModelError`: `<|message_tool|>{ch}<|content_tool_error|>[t{turn} op={ch} kv={seq_len}]\n{err}<|end_message|>`
    #[must_use]
    pub fn format_plate24b_wire_envelope(&self, turn: TurnId, kv_seq_len: usize) -> String {
        let payload = self.format_plate24b_payload(turn, kv_seq_len);
        let ch = self.channel().as_str();
        match self {
            Self::Ok { .. } => {
                format!("<|message_tool|>{ch}<|content_text|>{payload}<|end_message|>")
            }
            Self::ModelError { .. } => {
                format!("<|message_tool|>{ch}<|content_tool_error|>{payload}<|end_message|>")
            }
        }
    }
}

/// Canonical CRLF + `tml_v0` `"<|"` control-token normalizer shared across live wire observation
/// prefill (`ExoToolOutcome::format_wire_chunk`) and `ContextTree` token-tape framing.
#[must_use]
pub fn normalize_exo_wire_body(text: &str) -> String {
    let lf = if text.contains("\r\n") {
        std::borrow::Cow::Owned(text.replace("\r\n", "\n"))
    } else {
        std::borrow::Cow::Borrowed(text)
    };
    if lf.contains("<|") {
        lf.replace("<|", "<\u{200b}|")
    } else {
        lf.into_owned()
    }
}

impl EpisodeObservation<InklingExoIsaProtocol> for ExoToolOutcome {
    fn event_id(&self) -> &str {
        self.channel().as_str()
    }

    fn mode(&self) -> ExoChannel {
        self.channel()
    }

    fn is_ok(&self) -> bool {
        match self {
            Self::Ok { .. } => true,
            Self::ModelError { .. } => false,
        }
    }

    fn observation_prefill_bank(&self) -> portia_core::CartridgeBank {
        self.observation_prefill_bank(None)
    }

    fn error_message(&self) -> Option<&str> {
        match self {
            Self::Ok { .. } => None,
            Self::ModelError { .. } => Some("model_visible_tool_error"),
        }
    }

    fn rows_affected(&self) -> usize {
        match self {
            Self::Ok {
                tracked_tree_mutated,
                touched_paths,
                ..
            } => {
                if *tracked_tree_mutated {
                    touched_paths.len().max(1)
                } else {
                    0
                }
            }
            Self::ModelError { .. } => 0,
        }
    }

    fn has_ask_reply(&self) -> bool {
        false
    }

    fn is_chat_continuation(&self) -> bool {
        matches!(
            self,
            Self::Ok {
                channel: ExoChannel::Respond,
                ..
            }
        )
    }

    fn format_wire_chunk(&self) -> Result<ObservationWireChunk, BoxedEnvError> {
        Ok(ObservationWireChunk::from_verbatim_envelope(
            self.format_plate24b_wire_envelope(TurnId(0), 0),
        ))
    }
}

#[cfg(test)]
mod subtask_effort_wire_tests {
    use super::{ForkBootMode, OwnedPathSet, SubtaskSpec};
    use crate::schema::defs::REASONING_EFFORT_WIRE_PATTERN;
    use portia_core::exo::TmlReasoningEffort;
    use portia_core::ExoRoleStance;

    fn spec(effort: Option<TmlReasoningEffort>) -> SubtaskSpec {
        SubtaskSpec {
            name: "impl/effort".to_string(),
            role_stance: ExoRoleStance::Implementer,
            boot_mode: ForkBootMode::DoorwayFresh,
            owned_paths: OwnedPathSet::Unrestricted,
            contract: "round trip".to_string(),
            effort,
        }
    }

    /// `Serialize -> JSON -> Deserialize` stays bijective for every sampled effort and every wire
    /// leaf matches [`REASONING_EFFORT_WIRE_PATTERN`] (no bare `MilliScalar` integer `200`).
    #[test]
    fn subtask_effort_serializes_as_schema_pattern_string_and_round_trips() {
        let pattern = regex::Regex::new(REASONING_EFFORT_WIRE_PATTERN).expect("pattern");
        let mut sampled = vec![None];
        for milli in 0..1_000u16 {
            sampled.push(Some(TmlReasoningEffort::from_milli(milli).expect("milli")));
        }
        for effort in sampled {
            let original = spec(effort);
            let value = serde_json::to_value(&original).expect("serialize spec");
            match effort {
                None => assert!(value.get("effort").is_none(), "None must be omitted: {value}"),
                Some(_) => {
                    let leaf = value
                        .get("effort")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_else(|| panic!("effort must be a JSON string: {value}"));
                    assert!(pattern.is_match(leaf), "{leaf:?} must match the wire pattern");
                }
            }
            let decoded: SubtaskSpec = serde_json::from_value(value.clone()).expect("decode spec");
            assert_eq!(decoded, original, "round trip drifted for {value}");
        }
        assert_eq!(
            serde_json::to_value(spec(Some(TmlReasoningEffort::NONE))).expect("none wire")
                ["effort"],
            serde_json::json!("0"),
            "`NONE` must serialize as the wire string \"0\""
        );
    }

    /// Legacy `MilliScalar` integers and `[0, 1)` floats stay decodable alongside preset strings.
    #[test]
    fn subtask_effort_deserializes_legacy_int_float_and_preset_leaves() {
        let decode = |leaf: serde_json::Value| -> Option<TmlReasoningEffort> {
            let mut value = serde_json::to_value(spec(None)).expect("base spec");
            value["effort"] = leaf;
            serde_json::from_value::<SubtaskSpec>(value)
                .expect("decodable effort leaf")
                .effort
        };
        assert_eq!(decode(serde_json::json!(200)), Some(TmlReasoningEffort::LOW));
        assert_eq!(decode(serde_json::json!(0.95)), Some(TmlReasoningEffort::from_milli(950).expect("m")));
        assert_eq!(decode(serde_json::json!("0.95")), Some(TmlReasoningEffort::from_milli(950).expect("m")));
        assert_eq!(decode(serde_json::json!("xhigh")), Some(TmlReasoningEffort::XHigh099));
        assert_eq!(decode(serde_json::json!("0")), Some(TmlReasoningEffort::NONE));
        assert_eq!(decode(serde_json::Value::Null), None);
        let mut out_of_range = serde_json::to_value(spec(None)).expect("base spec");
        out_of_range["effort"] = serde_json::json!(1_000);
        assert!(serde_json::from_value::<SubtaskSpec>(out_of_range).is_err());
    }
}
